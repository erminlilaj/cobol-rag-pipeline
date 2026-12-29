"""Read-only evidence primitives for the opt-in investigation workflow."""
from __future__ import annotations

import difflib
import hashlib
import json
import time
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from cobol_rag import final_scripts_answers as artifacts
from cobol_rag.investigation_protocol import TABLE_INFO, validate_tool
from cobol_rag.call_targets import operand as call_operand, resolve_targets
from cobol_rag.conversation_memory import reference_context, query_subject, prompt_view
from cobol_rag.progress import emit as emit_progress, file_read


class ToolError(ValueError):
    """An actionable tool error, not permission to substitute other evidence."""


def source_semantics(records):
    """Preserve physical text, but do not treat trailing headings as paragraph behavior."""
    rows = deepcopy(records)
    for row in rows:
        text = str(row.get('normalized') or row.get('text') or '').strip()
        if row.get('is_comment'):
            row['source_role'] = 'comment_not_executable'
        elif re.match(r'^(?:SKIP[123]?|EJECT)\b', text, re.I):
            row['source_role'] = 'listing_directive_not_executable'
        elif re.match(r'^(?:COPY\b|EXEC\s+SQL\s+INCLUDE\b)', text, re.I):
            row['source_role'] = 'inclusion_directive_expand_for_runtime_behavior'
        else:
            row['source_role'] = 'source_statement'
    # Source maps commonly carry the previous paragraph across the heading of
    # the next one. Keep those physical lines available, without asserting ownership.
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if not row.get('paragraph') or not (row.get('is_comment') or row.get('is_blank')):
            continue
        following = rows[index + 1] if index + 1 < len(rows) else {}
        if (following.get('source_file'), following.get('paragraph')) != (row.get('source_file'), row.get('paragraph')):
            row['recorded_paragraph'] = row['paragraph']
            row['paragraph'] = None
            row['source_role'] = 'boundary_comment_or_blank_not_paragraph_behavior'
    return rows


def source_operations(rows):
    """Locate verb starts in recorded source. Keep member boundaries and quoted data intact."""
    starts = re.compile(r'^(EXEC\s+(?:SQL|CICS)|FILE\s+STATUS|OPEN|CLOSE|READ|WRITE|REWRITE|DELETE|START|RETURN|PERFORM)(?=\s|\.|$)', re.I)
    pending = {}
    embedded = set()
    for row in rows:
        if row.get('is_comment') or row.get('is_blank') or row.get('is_continuation'):
            continue
        member = row.get('source_file')
        text = str(row.get('normalized') or row.get('text') or '').strip()
        if not text:
            continue
        code = re.sub(r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|\*>.*""", ' ', text)
        ends_block = re.search(r'(?<![\w-])END-EXEC(?![\w-])', code, re.I)
        if member in embedded:
            if ends_block:
                embedded.remove(member)
            continue
        first = pending.pop(member, None)
        statement = text
        if first and re.match(r'^(SQL|CICS)(?=\s|$)', text, re.I):
            statement = 'EXEC ' + text
        else:
            first = row
        if text.upper() == 'EXEC':
            pending[member] = row
            continue
        match = starts.match(statement)
        if not match:
            continue
        verb = ' '.join(match[1].upper().split())
        if verb.startswith('EXEC ') and not ends_block:
            embedded.add(member)
        if verb == 'EXEC SQL' and re.match(r'^EXEC\s+SQL\s+INCLUDE\b', statement, re.I):
            verb = 'EXEC SQL INCLUDE'
        yield dict(first, operation=verb, statement=statement, line_end=row['line'])


class EntityTypeMismatch(ToolError):
    def __init__(self, message, programs, matches):
        super().__init__(message)
        self.programs, self.matches = programs, matches


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:20]


# --- Field names as the model writes them (14 Dec: "source_lines desc" on metrics was
# refused four times; the field is physical_source_lines) --------------------------------
ORDER_WITH_DIRECTION = re.compile(r'(-?)\s*([A-Za-z_][\w.]*)\s+(asc|ascending|desc|descending)', re.I)
FIELD_FILLER = {'count', 'number', 'num', 'total', 'of', 'the', 'value', 'field', 'no'}
# Optional fields: absent from rows that lack the property, which is a valid empty
# answer, not a misspelling to correct.
OPTIONAL_FIELDS = {'target_variable', 'target_kind', 'target_resolution', 'needs_review', 'proven_unused',
                   'review_source', 'review_proof_level', 'review_limitations'}


def normalize_order(value):
    """"field desc", "field DESCENDING" and "-field desc" become -field; "field asc" becomes
    field. A leading - with asc contradicts itself and is returned unchanged."""
    if not isinstance(value, str):
        return value
    value = value.strip()
    match_ = ORDER_WITH_DIRECTION.fullmatch(value)
    if not match_:
        return value
    minus, name, direction = match_.groups()
    descending = direction.lower().startswith('desc')
    if minus and not descending:
        return value
    return ('-' if descending else '') + name


def field_tokens(name):
    """Words of a field name, singular, without filler: line_count -> {line}."""
    words = {w[:-1] if len(w) > 3 and w.endswith('s') else w
             for w in re.split(r'[^a-z0-9]+', str(name).lower()) if w}
    words -= FIELD_FILLER
    if {'line', 'code'} <= words:          # lines_of_code is LOC
        words = (words - {'line', 'code'}) | {'loc'}
    return words


def same_order(executed, requested):
    """The executed ordering answers the requested one: same direction, and the same field
    or one containing all the requested field's words (source_lines -> physical_source_lines)."""
    def canonical(value):
        if isinstance(value, str) and value.strip().lower() in {'alphabetical', 'alphabetically'}:
            return 'name'
        return normalize_order(value)
    executed, requested = canonical(executed), canonical(requested)
    if not (isinstance(executed, str) and isinstance(requested, str)):
        return executed == requested
    if executed.startswith('-') != requested.startswith('-'):
        return False
    done, asked = executed.lstrip('-'), requested.lstrip('-')
    return done.lower() == asked.lower() or bool(field_tokens(asked)) and field_tokens(asked) <= field_tokens(done)


def field_matches(name, candidates):
    """Candidate fields the name can stand for: same name, then a field containing all of
    its words, then a near-identical spelling. Several matches mean it is ambiguous."""
    lowered = str(name).lower()
    exact = [c for c in candidates if c.lower() == lowered]
    if exact:
        return exact
    wanted = field_tokens(name)
    if wanted:
        containing = [c for c in candidates if wanted <= field_tokens(c)]
        if containing:
            return containing
    by_lower = {c.lower(): c for c in candidates}
    return [by_lower[c] for c in difflib.get_close_matches(lowered, list(by_lower), n=3, cutoff=0.85)]


def field(row, path, default=None):
    value = row
    for name in path.split('.'):
        if not isinstance(value, dict) or name not in value:
            return default
        value = value[name]
    return value


# 16 Dec: "programs with more than 2000 lines" had no way to be expressed.
COMPARISONS = {'gt': lambda a, b: a > b, 'gte': lambda a, b: a >= b,
               'lt': lambda a, b: a < b, 'lte': lambda a, b: a <= b}
FILTER_OPS = ('eq', 'neq', 'in', 'contains', *COMPARISONS)
OP_ALIASES = {'>': 'gt', '>=': 'gte', '<': 'lt', '<=': 'lte', '=': 'eq', '==': 'eq', '!=': 'neq',
              'ne': 'neq', 'ge': 'gte', 'le': 'lte', 'greater_than': 'gt', 'less_than': 'lt',
              'greater_or_equal': 'gte', 'less_or_equal': 'lte'}


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def match(row, predicate):
    key = predicate.get('field', '')
    op = OP_ALIASES.get(predicate.get('op', 'eq'), predicate.get('op', 'eq'))
    wanted = predicate.get('value')
    if not key or op not in FILTER_OPS:
        raise ToolError('Filter needs field, op=' + '|'.join(FILTER_OPS) + ', and value.')
    missing = object()
    actual = field(row, key, missing)
    if actual is missing and key not in {'target_variable', 'target_kind', 'target_resolution'}:
        raise ToolError(f'Field {key} is unavailable; inspect the schema first.')
    if actual is missing:
        # Optional call-target properties are absent on literal calls. Absence
        # is not a matching value; other rows may validly carry that property.
        return False
    if op in COMPARISONS:
        limit = number(wanted)
        if limit is None:
            raise ToolError(f'A {op} filter compares numbers; give a numeric value.')
        value = number(actual)
        return value is not None and COMPARISONS[op](value, limit)
    normalize = lambda x: str(x).casefold()
    if op == 'contains':
        return normalize(wanted) in normalize(actual)
    if op == 'in':
        if not isinstance(wanted, list):
            raise ToolError('An in filter requires an array.')
        return normalize(actual) in {normalize(v) for v in wanted}
    equal = normalize(actual) == normalize(wanted)
    return equal if op == 'eq' else not equal


TABLES = {
    'variables': ('dataflow.used_variables.json', 'variables'),
    'variable_access': ('dataflow.used_variables.json', 'variables'),
    'calls': ('architecture.call_parameters.json', 'calls'),
    'parameter_writes': ('architecture.call_parameters.json', 'calls'),
    'cics': ('architecture.cics_operations.json', 'content.operations'),
    'jcl_jobs': ('jcl.file_io.json', 'content.matching_jobs'),
    'jcl_steps': ('jcl.file_io.json', 'content.matching_steps'),
    'jcl_datasets': ('jcl.file_io.json', ''),
    'jcl_reads': ('jcl.file_io.json', 'content.reads'),
    'jcl_writes': ('jcl.file_io.json', 'content.writes'),
    'jcl_sysout': ('jcl.file_io.json', 'content.sysout'),
    'jcl_unknowns': ('jcl.file_io.json', 'content.unknowns'),
    'jcl_deletes': ('jcl.file_io.json', 'content.deletes'),
    'copybooks': ('architecture.copybooks.json', 'content.inclusions'),
    'edges': ('controlflow.cfg.json', 'edges'),
    'graph_nodes': ('controlflow.cfg.json', 'nodes'),
    'literals': ('dataflow.literal_assignments.json', 'assignments'),
    'comments': ('program.comments.json', 'comments'),
    'summary': ('program.summary.json', ''),
    'quality': ('quality.dead_code.json', ''),
    'copybook_review': ('architecture.unused_copybooks.json', ''),
}

# Measurements keep their meaning and provenance at the evidence boundary.
# This vocabulary validates answers; it never routes a user's question.
METRIC_DEFINITIONS = {
    'mapa_loc': ('MAPA LOC', 'program.summary.json'),
    'mapa_paragraphs': ('MAPA paragraphs', 'program.summary.json'),
    'source_procedure_paragraphs': ('source procedure paragraphs', 'program.comments.json'),
    'physical_source_lines': ('physical source lines', 'program.comments.json'),
    'graph_nodes': ('control-flow graph nodes', 'controlflow.cfg.json'),
}


def _words(value):
    return {word for word in re.split(r'[^A-Za-z0-9]+', str(value).casefold()) if word}


def similar_recorded_values(value, recorded, limit=5):
    """Recorded spellings that contain the requested name as a whole word, or the reverse.

    A step requested as PDHADR00 matches a recorded PDADDRE1.PDHADR00; a prefix such as
    PD1 does not match PD1AC, because only whole words count.
    """
    wanted = str(value).casefold()
    if not wanted:
        return []
    return sorted(item for item in recorded
                  if item.casefold() != wanted and (wanted in _words(item) or item.casefold() in _words(wanted)))[:limit]


def compact(value, depth=0):
    """Explicit previews; full evidence stays available through inspect."""
    if isinstance(value, str):
        return value if len(value) <= 500 else value[:500] + ' [PREVIEW TRUNCATED: inspect this field]'
    if isinstance(value, list):
        cap = 5 if depth else 12
        return [compact(v, depth + 1) for v in value[:cap]] + ([{'more_items': len(value) - cap}] if len(value) > cap else [])
    if isinstance(value, dict):
        return {k: compact(v, depth + 1) for k, v in value.items()}
    return value


# Corpus-wide JCL rows by (artifact root, table, programs). The analysis files do
# not change while the API runs; a new corpus has a different key.
CORPUS_JCL_CACHE = {}

# 16 Dec: corpus scans took 36-76 s each (describe of an unknown name, callers,
# rankings) and every select/compare on their result ran them again. Rows of the
# tables those scans read are kept for the life of the process, keyed by the corpus
# generation (registry path and mtime): a pipeline re-run gives a new key. Large
# per-variable tables and raw source are not kept.
CACHED_TABLES = frozenset({'calls', 'copybooks', 'files', 'metrics', 'paragraphs', 'cics',
                           *(t for t in TABLES if t.startswith('jcl_'))})
ROW_CACHE = {}
ROW_CACHE_LIMIT = 12000
# Tables a query may read for the whole corpus by omitting programs.
CORPUS_TABLES = frozenset({'calls', 'copybooks', 'files', 'metrics', 'paragraphs', 'cics'})
# describe(identifier) of a name that is not a program searched these tables of every
# program. NAME_INDEX maps each recorded name to the (program, table) pairs holding it.
DESCRIBE_TABLES = ('calls', 'copybooks', 'variables', 'paragraphs', 'files')
NAME_INDEX = {}
WARM_STATUS = {'state': 'not_started'}


def corpus_generation():
    base = artifacts.find_final_scripts_root()
    if not base:
        return None
    try:
        stamp = (Path(base) / 'corpus.registry.json').stat().st_mtime_ns
    except OSError:
        stamp = None
    return (str(base), stamp)


def warm_corpus(config):
    """Build the name index and the corpus-wide call, metric and JCL rows once.

    Runs in a background thread at API start so the first describe, callers or
    ranking question does not pay for the corpus scan. Never raises.
    """
    started = time.monotonic()
    WARM_STATUS.update(state='running', started=time.time())
    try:
        tools = EvidenceTools(config)
        if not tools.programs or corpus_generation() is None:
            WARM_STATUS.update(state='no_corpus')
            return
        tools.name_index()
        for program in tools.programs:
            for table in ('calls', 'metrics'):
                try:
                    tools.rows(program, table)
                except (ToolError, OSError, ValueError):
                    pass
        tools.corpus_jcl_rows('jcl_jobs')
        WARM_STATUS.update(state='ready', programs=len(tools.programs),
                           seconds=round(time.monotonic() - started, 1))
    except Exception as error:  # noqa: BLE001 - a failed warm-up only costs speed
        WARM_STATUS.update(state='failed', error=str(error)[:200],
                           seconds=round(time.monotonic() - started, 1))


class EvidenceTools:
    """Bounded session handles contain replay recipes, not whole inventories."""
    def __init__(self, config, memory=None):
        self.field_corrections = {}
        self.config = config
        self.programs = tuple(artifacts.analyzed_programs())
        self.memory = deepcopy(memory or {'collections': {}, 'last_result_id': None})
        self.memory.setdefault('collections', {})
        self.evidence = {}
        # Literal search texts of this turn; the source preview keeps their context.
        self.search_terms = []
        self._ids = {}
        self._cache = {}
        self.group_contexts = []

    def mentioned_entities(self, text):
        """Reuse the existing corpus catalogue, without inferring question intent."""
        from cobol_rag.scope import _catalogue
        root = artifacts.find_final_scripts_root()
        _, entities = _catalogue(str(root) if root else '')
        tokens = set(re.findall(r'[A-Za-z0-9_$.-]+', text.upper()))
        tokens |= {token.rstrip('.') for token in tokens}
        # A source file names its program: PROGX.CBL -> PROGX (14 Dec: a resolved
        # follow-up listed ten files and no program was recognized).
        tokens |= {token.split('.')[0] for token in tokens if '.' in token.strip('.')}
        matches = [{'name': p, 'program': p, 'entity_type': 'program'}
                   for p in self.programs if p in tokens]
        matches.extend({'name': e.value, 'program': e.program, 'entity_type': e.entity_type}
                       for e in entities if e.value in tokens)
        return matches

    def root(self, program):
        program = str(program).upper()
        if program not in self.programs:
            shown = ', '.join(self.programs[:25])
            if len(self.programs) > 25:
                shown += f', ... ({len(self.programs)} analyzed programs in total)'
            raise ToolError(f'{program} is not in the analyzed program registry (available: {shown}). '
                            'To answer whether it exists, call describe(identifier) or inventory and cite that '
                            'result; this error itself is not citable evidence.')
        base = artifacts.find_final_scripts_root()
        root = artifacts.find_program_artifact_root(base, program) if base else None
        if root is None:
            raise ToolError(f'Analysis unavailable for {program}.')
        return root

    def path(self, program, name):
        root = self.root(program).resolve()
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ToolError('Only relative artifacts within the selected program may be read.')
        path = artifacts._artifact_path(root, name).resolve()
        if not path.is_relative_to(root):
            raise ToolError('Artifact escapes the selected program.')
        if not path.is_file():
            raise ToolError(f'Analysis gap: {program}/{name} is unavailable.')
        if path.stat().st_size > 20_000_000:
            raise ToolError('Artifact exceeds the tool size limit; inspect a smaller artifact.')
        return path

    def load(self, program, name):
        path = self.path(program, name)
        key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        if key not in self._cache:
            with file_read(path, program=program):
                self._cache[key] = json.loads(path.read_text(encoding='utf-8'))
        else:
            emit_progress('file_cached', 'Reusing file data already loaded for this question.', path=str(path), program=program,
                          purpose='No new file read: the same loaded analysis artifact is being reused.')
        return deepcopy(self._cache[key])

    def source_records(self, root, program):
        path = self.path(program, 'program.source_lines.jsonl')
        with file_read(path, program=program, role='physical source-line evidence'):
            return artifacts._read_source_lines(root, program)

    def resolved_calls(self, program):
        calls = self.load(program, 'architecture.call_parameters.json').get('calls', [])
        expressions = [call_operand(call) for call in calls]
        needs_source = any(value and not value.startswith(("'", '"')) for value in expressions)
        source = []
        if needs_source:
            try:
                source = self.rows(program, 'source')
            except (ToolError, OSError, ValueError):
                pass  # Preserve unresolved status; missing source is not a literal target.
        return resolve_targets([dict(call, caller=call.get('caller') or program) for call in calls], source)

    def jcl_details(self, evidence_id, scope):
        """Follow a registered JCL step to its detailed artifact and source."""
        anchor = self.evidence.get(evidence_id, {})
        if anchor.get('_artifact') not in {'jcl.file_io.json', 'jcl.step_details'} or not all(
                isinstance(anchor.get(key), str) and anchor[key]
                for key in ('program', 'job', 'step', 'source_artifact')):
            raise ToolError('Use a jcl_steps row evidence ID, not a collection ID or a file path.')
        program = anchor['program']
        root = self.root(program).resolve()
        runs = next((parent for parent in root.parents if parent.name == '.runs'), None)
        run = runs / program if runs else None
        jcl = (root / 'jcl').resolve()
        if not (jcl.is_relative_to(root) or (run and jcl.is_relative_to(run / 'analysis'))):
            raise ToolError('JCL artifact directory escapes the approved program roots.')
        relative = Path(anchor['source_artifact'])
        if relative.is_absolute() or '..' in relative.parts or not re.fullmatch(
                r'jcl\.steps\..+\.json', relative.name):
            raise ToolError('Invalid JCL step artifact reference.')
        if relative.parts[0] == 'jcl':
            relative = Path(*relative.parts[1:])
        path = jcl / relative

        def read_artifact(member, expected_type):
            resolved = member.resolve()
            if not resolved.is_relative_to(jcl) or not resolved.is_file() or resolved.stat().st_size > 2_000_000:
                raise ToolError(f'JCL artifact {member.name} is missing or outside the approved directory.')
            try:
                with file_read(resolved, program=program, role='JCL step/job analysis'):
                    value = json.loads(resolved.read_text(encoding='utf-8'))
            except (OSError, ValueError) as error:
                raise ToolError(f'Cannot read JCL artifact {member.name}.') from error
            if not isinstance(value, dict) or value.get('type') != expected_type or value.get('job') != anchor['job']:
                raise ToolError(f'JCL artifact {member.name} does not match the recorded job.')
            return value

        step = read_artifact(path, 'jcl.steps')
        if (step.get('step'), step.get('program') or step.get('target')) != (anchor['step'], program):
            raise ToolError('JCL artifact does not match the recorded step and program.')
        if scope == 'job':
            summary_path = path.parent / 'jcl.summary.json'
            summary = read_artifact(summary_path, 'jcl.summary')
            members = sorted(path.parent.glob('jcl.steps.*.json'))
            if len(members) > 100:
                raise ToolError('Job has more than 100 step artifacts; cannot verify a whole-job inventory in one lookup.')
            inventory = [read_artifact(member, 'jcl.steps') for member in members]
            invocations = [item for item in inventory if item.get('scope') in {'job', 'expanded_local_procedure'}
                           or item.get('invoked_by_step')]
            direct_programs = sorted({item['program'] for item in invocations
                                      if isinstance(item.get('program'), str) and '&' not in item['program']})
            unresolved = summary.get('unresolved_procedures')
            expected = summary.get('execution_steps_count')
            # An uninvoked PROC member can have a job-like name. It cannot
            # establish job-wide absence, even if all its definitions are visible.
            anchor_invoked = any(item.get('step') == anchor['step'] and item.get('program') == program
                                 for item in invocations)
            warnings = summary.get('warnings', [])
            complete = (anchor_invoked and type(expected) is int and len(invocations) == expected
                        and len({item.get('step') for item in invocations}) == expected
                        and isinstance(unresolved, list) and not unresolved
                        and not any(re.search(r'unresolved procedure|procedure expansion stopped|has no PEND',
                                              str(warning), re.I) for warning in warnings or [])
                        and all(isinstance(item.get('program'), str) and item['program']
                                and '&' not in item['program'] for item in invocations))
            row = {'_artifact': 'jcl.job_details', 'program': program, 'job': anchor['job'],
                   'source_file': Path(str(summary.get('source') or '')).name or anchor.get('source_file'),
                   'source': summary.get('source'), 'source_artifact': str(summary_path.relative_to(jcl)),
                   'complete_execution_inventory': complete, 'linked_step_is_invocation': anchor_invoked,
                   'expected_execution_steps': expected, 'recorded_execution_steps': len(invocations),
                   'invoked_programs': direct_programs, 'unresolved_procedures': unresolved,
                   'steps': [{key: item.get(key) for key in ('step', 'program', 'scope', 'invoked_by_step',
                              'source', 'source_lines', 'conditions')} for item in invocations],
                   'evidence_scope': 'Static job invocation inventory only; excludes uninvoked PROC definitions and does not prove runtime execution.'}
        else:
            source = str(step.get('source') or '')
            row = {key: step.get(key) for key in ('job', 'step', 'program', 'scope', 'defined_in_proc',
                   'invoked_by_step', 'exec_kind', 'target', 'parameters', 'dds', 'source_lines')}
            row.update(_artifact='jcl.step_details', source=source,
                       source_file=Path(source.replace('\\', '/')).name or anchor.get('source_file'),
                       source_artifact=str(path.relative_to(jcl)))
            row['exec_source'] = None
            span = step.get('source_lines')
            member = Path(source)
            approved = [root / 'jcl']
            if run:
                approved.append(run / 'analysis' / 'work' / 'program_packages' / program / 'jcl')
            if isinstance(span, dict):
                first, last = span.get('start'), span.get('end')
                if (type(first) is int and type(last) is int and 1 <= first <= last
                        and last - first < self.config.investigation.source_line_limit
                        and member.is_absolute() and member.suffix.lower() in {'.jcl', '.txt', '.proc', '.prc'}):
                    resolved = member.resolve()
                    if (any(resolved.is_relative_to(directory) for directory in approved)
                            and resolved.is_file() and resolved.stat().st_size <= 2_000_000):
                        try:
                            with file_read(resolved, program=program, role='original JCL source'):
                                lines = resolved.read_text(encoding='utf-8').splitlines()
                        except (OSError, UnicodeError):
                            lines = []
                        if last <= len(lines):
                            row['exec_source'] = [{'line': n, 'text': lines[n - 1]} for n in range(first, last + 1)]
            if row['exec_source'] is None:
                row['exec_source_limitation'] = 'Exact JCL source unavailable in the approved package. Do not quote reconstructed text.'
        return {**row, 'evidence_id': self.register(row)}

    def corpus_jcl_rows(self, table):
        """JCL rows of the whole analyzed library, without naming a program.

        JCL facts are stored per linked program (jcl.file_io.json). jcl_jobs lists
        every known job of the library, with the analyzed programs it runs; the
        other jcl_* tables join the per-program rows. Read once per process.
        """
        base = artifacts.find_final_scripts_root()
        key = (str(base), table, self.programs)
        if key not in CORPUS_JCL_CACHE:
            emit_progress('corpus_jcl', 'Reading the JCL library across all analyzed programs.',
                          purpose='Built once and reused by later questions.')
            known, linked, rows = set(), {}, []
            for program in self.programs:
                try:
                    content = self.load(program, 'jcl.file_io.json').get('content', {})
                except (ToolError, OSError, ValueError):
                    continue
                known.update(str(j) for j in content.get('known_jobs') or [] if j)
                for job in content.get('matching_jobs') or []:
                    if isinstance(job, dict) and job.get('job'):
                        entry = linked.setdefault(str(job['job']), {k: v for k, v in job.items()
                                                                      if k not in {'programs'}})
                        entry.setdefault('linked_programs', set()).add(program)
                if table != 'jcl_jobs' and content.get('has_jcl_linkage'):
                    rows.extend(self.rows(program, table))
            if table == 'jcl_jobs':
                for job in sorted(known | set(linked)):
                    entry = dict(linked.get(job, {}), job=job, name=job)
                    entry['linked_programs'] = sorted(entry.get('linked_programs', ()))
                    entry['linked_program_count'] = len(entry['linked_programs'])
                    entry['_artifact'] = 'jcl.file_io.json'
                    entry['_row_id'] = digest(('corpus_jcl_job', job))
                    rows.append(entry)
            CORPUS_JCL_CACHE.clear()  # One corpus at a time; a new run replaces it.
            CORPUS_JCL_CACHE[key] = rows
        return deepcopy(CORPUS_JCL_CACHE[key])

    def generation(self):
        if '_generation' not in self.__dict__:
            self._generation = corpus_generation()
        return self._generation

    def name_index(self):
        """Every recorded name of DESCRIBE_TABLES -> {(program, table)}, built once."""
        key = (self.generation(), self.programs)
        if key not in NAME_INDEX:
            emit_progress('corpus_index', 'Indexing recorded names across all analyzed programs.',
                          purpose='Built once and reused by later questions.')
            index, gaps = {}, []
            for program in self.programs:
                for table in DESCRIBE_TABLES:
                    try:
                        rows = self.rows(program, table)
                    except ToolError as error:
                        gaps.append({'program': program, 'table': table, 'error': str(error)})
                        continue
                    for row in rows:
                        name = str(row.get('name', '')).upper()
                        index.setdefault(name, set()).add((program, table))
                        if table == 'files':
                            index.setdefault(Path(name).stem, set()).add((program, table))
            NAME_INDEX.clear()
            NAME_INDEX[key] = (index, gaps)
        return NAME_INDEX[key]

    def rows(self, program, table):
        program = str(program).upper()
        if table not in CACHED_TABLES:
            return self.read_rows(program, table)
        key = (self.generation(), program, table)
        cached = ROW_CACHE.get(key)
        if cached is None:
            cached = self.read_rows(program, table)
            while len(ROW_CACHE) >= ROW_CACHE_LIMIT:
                ROW_CACHE.pop(next(iter(ROW_CACHE)))
            ROW_CACHE[key] = deepcopy(cached)
            return cached
        return deepcopy(cached)

    def full_collection(self, rid, cap=2000):
        """Run a saved inventory or query again as one page holding every member.

        For the system's own full-list answers only; the model's pages stay at most 100.
        """
        saved = self.saved(rid)
        recipe = saved['recipe']
        if recipe['tool'] not in {'inventory', 'query'} or not 0 < saved['total'] <= cap:
            raise ToolError('Only an inventory or query result of at most %d members can be listed whole.' % cap)
        args = deepcopy(recipe['args'])
        args.update(offset=0, limit=100)
        self._full_page = saved['total']
        try:
            return self.execute(recipe['tool'], args)
        finally:
            self.__dict__.pop('_full_page', None)

    def corpus_rows(self, program, table):
        """Rows of one program for a corpus-wide query; a program without the artifact has none."""
        try:
            return self.rows(program, table)
        except ToolError:
            self.__dict__.setdefault('corpus_gaps', {}).setdefault(table, set()).add(program)
            return []

    def read_rows(self, program, table):
        program = str(program).upper()
        root = self.root(program)
        if table in {'files', 'source', 'paragraphs', 'source_operations'}:
            self.path(program, 'program.source_lines.jsonl')
            artifact = 'program.source_lines.jsonl'
            if table == 'files':
                # The source-map generator already records this inventory.
                # A corpus-wide count must not parse every physical source line.
                try:
                    meta = self.load(program, 'program.source_lines.meta.json')
                    members = meta.get('files', []) if isinstance(meta, dict) else []
                    if (isinstance(members, list) and members and all(
                            isinstance(item, dict) and isinstance(item.get('source_file'), str)
                            and item['source_file'] and type(item.get('line_count')) is int
                            and item['line_count'] > 0 for item in members)
                            and len({item['source_file'] for item in members}) == len(members)):
                        counts = {item['source_file']: item['line_count'] for item in members}
                    else:
                        counts = {}
                except (ToolError, OSError, ValueError):
                    counts = {}
                if not counts:
                    counts = Counter(r['source_file'] for r in self.source_records(root, program))
                raw = [{'name': name, 'source_file': name, 'extension': Path(name).suffix,
                        'recorded_lines': count} for name, count in sorted(counts.items())]
            else:
                raw = source_semantics(self.source_records(root, program))
            if not raw:
                raise ToolError('Analysis gap: physical source map unavailable.')
            if table == 'source_operations':
                raw = [dict(row, name=program) for row in source_operations(raw)]
            if table == 'paragraphs':
                names = sorted({(r['source_file'], r.get('paragraph')) for r in raw
                                if r.get('paragraph') and r.get('paragraph') != program
                                and r.get('division') == 'PROCEDURE DIVISION'
                                and r['source_file'].upper() == program + '.CBL'})
                raw = [{'name': name, 'source_file': source} for source, name in names]
        elif table in {'summary', 'metrics'}:
            artifact = 'program.summary.json'
            summary = self.load(program, artifact)
            comments = self.load(program, 'program.comments.json')
            cfg = self.load(program, 'controlflow.cfg.json')
            metrics = {'mapa_loc': summary.get('meta', {}).get('loc'),
                       'physical_source_lines': comments.get('metrics', {}).get('total_lines'),
                       'source_procedure_paragraphs': comments.get('metrics', {}).get('total_procedure_paragraphs'),
                       'mapa_paragraphs': summary.get('meta', {}).get('paragraphs'),
                       'graph_nodes': len(cfg.get('nodes', []))}
            if table == 'metrics':
                raw = [metrics]
            else:
                calls = self.resolved_calls(program)
                raw = [{'identity': summary.get('content'),
                        'purpose_comments': [r.get('normalized_text', r.get('text')) for r in comments.get('comments', [])
                                             if r.get('line', 9999) < 30 and r.get('indexable')],
                        'metrics': metrics, 'outgoing_calls': [r.get('target') for r in calls],
                        'call_target_details': [{k: r[k] for k in ('target', 'target_kind', 'target_variable',
                            'target_resolution', 'paragraph', 'line_start') if k in r} for r in calls],
                        'limitations': 'Purpose comments describe intent; graph nodes and source paragraphs are different measurements.'}]
            raw[0]['metric_facts'] = [dict(field=key, value=metrics[key], unit=unit, source_artifact=source)
                for key, (unit, source) in METRIC_DEFINITIONS.items() if metrics.get(key) is not None]
            raw[0]['source_artifacts'] = ['program.summary.json', 'program.comments.json', 'controlflow.cfg.json']
            if table == 'summary':
                raw[0]['source_artifacts'].append('architecture.call_parameters.json')
                if any(call.get('target_kind') == 'resolved_variable' for call in calls):
                    raw[0]['source_artifacts'].append('program.source_lines.jsonl')
        elif table == 'artifacts':
            artifact = 'artifact_inventory'
            raw = [{'name': str(p.relative_to(root))} for p in sorted(root.rglob('*.json'))
                   if p.resolve().is_relative_to(root.resolve())]
        elif table in TABLES:
            artifact, key = TABLES[table]
            payload = self.load(program, artifact)
            raw = field(payload, key) if key else [payload]
            if raw is None and isinstance(payload, dict):
                raw = payload.get(key.split('.')[-1])
            if not isinstance(raw, list):
                raise ToolError(f'Analysis schema gap: {artifact} has no row collection {key}; inspect it.')
            if table in {'calls', 'parameter_writes'}:
                raw = self.resolved_calls(program)
            if table == 'parameter_writes':
                raw = [dict(site, caller=call.get('caller', program), target=call.get('target'),
                            parameter=detail.get('parameter'), variable=variable.get('variable'),
                            name=variable.get('variable'), call_line=call.get('line_start'))
                       for call in raw for detail in call.get('parameter_details', [])
                       for variable in detail.get('variables', [])
                       for site in variable.get('writes_before_call', [])]
            elif table == 'jcl_datasets':
                content = payload.get('content', {})
                raw = [dict(row, name=row['dsn'], access_type=row.get('access_type') or access)
                       for bucket, access in (('reads', 'read'), ('writes', 'write'),
                           ('unknowns', 'unknown'), ('deletes', 'delete'), ('sysout', 'sysout'))
                       for row in content.get(bucket, []) if isinstance(row, dict) and row.get('dsn')]
            elif table == 'copybooks':
                classifications = payload.get('content', {}).get('classified', {})
                raw = [dict(row, categories=[category for category, members in classifications.items()
                            if row.get('copybook') in members],
                            classification_note=payload.get('content', {}).get('classification_note', ''))
                       for row in raw]
                # Join recorded review facts by identity, not by question wording.
                # Missing analysis stays unknown; inclusion alone proves no status.
                try:
                    review = self.load(program, 'architecture.unused_copybooks.json').get('content', {})
                    if isinstance(review.get('needs_review_copybooks'), list) and isinstance(review.get('unused_copybooks_proven'), list):
                        candidates = {str(n).upper() for n in review['needs_review_copybooks']}
                        proven = {str(n).upper() for n in review['unused_copybooks_proven']}
                        for row in raw:
                            name = str(row.get('copybook', '')).upper()
                            row.update(needs_review=name in candidates, proven_unused=name in proven,
                                review_source='architecture.unused_copybooks.json',
                                review_proof_level=review.get('proof_level'),
                                review_limitations=review.get('limitations', []))
                except (ToolError, OSError):
                    pass
            elif table == 'variable_access':
                raw = [dict(site, name=variable.get('variable'), variable=variable.get('variable'),
                            access_kind=kind.removesuffix('_sites'))
                       for variable in raw for kind, sites in variable.get('evidence', {}).items()
                       if isinstance(sites, list) for site in sites if isinstance(site, dict)]
            elif table == 'copybook_review':
                content = payload.get('content', {})
                raw = [{key: content[key] for key in ('copybooks_total', 'all_copybooks',
                    'needs_review_count', 'needs_review_copybooks', 'unused_copybooks_proven',
                    'proof_level', 'limitations') if key in content}]
            elif table == 'quality':
                raw = [payload.get('content', payload)]
            elif table == 'literals':
                raw = [dict(row, variable=row.get('target_variable', row.get('variable')),
                            value=row.get('literal', row.get('value')),
                            line_start=row.get('line', row.get('line_start'))) for row in raw]
        else:
            raise ToolError('Unknown table; available: ' + ', '.join([*TABLES, 'files', 'source', 'artifacts']))
        result = []
        for item in raw:
            row = dict(item) if isinstance(item, dict) else {'name': str(item)}
            if table == 'calls' and row.get('target_kind') == 'resolved_variable':
                row['name'] = row['target']
            if table.startswith('jcl_') and table != 'jcl_datasets':
                # A stable member identity is needed for list validation and paging.
                # The table name alone would collapse every DD/step into one member.
                row['name'] = '/'.join(str(row[key]) for key in ('job', 'step', 'ddname', 'dsn')
                                     if row.get(key) not in (None, '')) or str(row.get('source') or table)
            if table.startswith('jcl_') and isinstance(row.get('source'), str) and row['source']:
                row.setdefault('source_file', Path(row['source'].replace('\\', '/')).name)
            if table.startswith('jcl_') and isinstance(row.get('step'), str) and row['step']:
                # `step` keeps the recorded value, which can be JOB.STEP qualified. A model that
                # knows only the bare name matched nothing on it; filter on step_name instead.
                row.setdefault('step_name', row['step'].rsplit('.', 1)[-1])
            if table == 'variable_access' and isinstance(row.get('line_start'), int) and row['line_start'] < 1:
                row['recorded_line_start'] = row['line_start']
                row['line_start'] = None
                row['address_status'] = 'No physical source address recorded'
                row['access_kind'] = 'unlocated_' + row['access_kind']
            row.setdefault('name', row.get('variable') or row.get('target') or row.get('copybook') or row.get('command') or table)
            row.update(program=program, _artifact=artifact)
            if table == 'source' and row.get('division') == 'DATA DIVISION':
                declaration = re.match(r'^\s*\**\s*(0[1-9]|[1-4][0-9]|66|77|78|88)\s+([A-Z0-9][A-Z0-9-]*)\b',
                                       str(row.get('normalized', row.get('text', ''))), re.I)
                if declaration:
                    row['declaration'] = {'level': int(declaration.group(1)),
                        'name': declaration.group(2).upper(), 'active': not row.get('is_comment', False),
                        'basis': 'source declaration syntax; includes group items without PIC'}
            if table == 'edges':
                # CFG CALL is a graph edge category, not the COBOL CALL verb.
                statement = str(row.get('evidence', '')).strip()
                verb = re.match(r'(PERFORM|GO\s+TO|CALL)\b', statement, re.I)
                row['source_operation'] = ' '.join(verb.group(1).upper().split()) if verb else None
                row['execution_limitations'] = 'Static edge, not proof of a feasible runtime path; fallthrough after a terminating operation may be infeasible.'
            row['_row_id'] = digest(row)
            result.append(row)
        return result

    def resolve_field(self, rows, name, use, every=False, strict=True):
        """The row field a name means, or a ToolError listing the fields that exist.

        every=True for sorting and comparing (each row needs a value), False for filters.
        A unique correction is applied and reported in the result's field_corrections.
        """
        if not rows or not isinstance(name, str) or name in OPTIONAL_FIELDS:
            return name
        def present(key):
            values = [field(r, key) for r in rows]
            return all(v is not None for v in values) if every else any(v is not None for v in values)
        if present(name):
            return name
        candidates = sorted({k for r in rows for k in r if not k.startswith('_')
                             and isinstance(r.get(k), (str, int, float, bool)) and present(k)})
        found = field_matches(name, candidates)
        if len(found) == 1:
            self.__dict__.setdefault('field_corrections', {})[name] = found[0]
            return found[0]
        if not found and not strict:
            return name     # later checks give their specific error; see fields_hint
        example = '-physical_source_lines' if 'physical_source_lines' in candidates else (
            '-' + candidates[0] if candidates else '-name')
        detail = (f' It could mean {", ".join(found)}; name one.' if found else '')
        raise ToolError(f'Field {name} is unavailable in these rows.{detail} Fields here for {use}: '
                        f'{", ".join(candidates[:25]) or "none"}.'
                        + (f' Write order_by as the field name, with a leading - for descending (for example {example}).'
                           if use == 'sorting' else ''))

    def evaluate(self, recipe, depth=0, unresolved=None):
        if unresolved is None:
            unresolved = set()
        if depth > 6:
            raise ToolError('Result reference nesting exceeded; issue a fresh query.')
        tool, args = recipe['tool'], recipe['args']
        if tool == 'connections':
            base = artifacts.find_final_scripts_root()
            path = Path(base) / 'corpus.relationships.json' if base else None
            if path is None or not path.is_file():
                raise ToolError('Corpus relationship analysis is unavailable; rerun the platform pipeline with the corpus graph builder.')
            try:
                with file_read(path, role='cross-program relationship graph'):
                    graph = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as error:
                raise ToolError(f'Corpus relationship artifact cannot be read: {error}') from error
            if graph.get('schema_version') != 1 or not isinstance(graph.get('edges'), list):
                raise ToolError('Corpus relationship artifact has an unsupported schema.')
            rows = []
            resolved_by_program = {}
            for edge in graph['edges']:
                if not isinstance(edge, dict):
                    continue
                # Apply explicit kind/source equality scopes before loading
                # source evidence, so a JCL-only graph query does not inspect
                # every program's variable CALL sites.
                excluded = False
                for predicate in args.get('where', []):
                    key = predicate.get('field')
                    if key not in {'kind', 'source'} or predicate.get('op') not in {'eq', 'in'}:
                        continue
                    values = predicate.get('value')
                    values = values if isinstance(values, list) else [values]
                    if str(edge.get(key)).upper() not in {str(value).upper() for value in values}:
                        excluded = True
                        break
                if excluded:
                    continue
                row = dict(edge)
                proof = row.get('evidence') or {}
                expression = call_operand(proof) if row.get('kind') == 'program_call' else None
                # Preserve published literal edges. Resolve variable edges from
                # the same source-backed call records used by callers/callees.
                if expression and not expression.startswith(("'", '"')):
                    row['target_kind'] = 'unresolved_variable'
                    owner = row.get('program')
                    if owner not in resolved_by_program:
                        try:
                            resolved_by_program[owner] = self.resolved_calls(owner)
                        except (ToolError, OSError, ValueError):
                            resolved_by_program[owner] = []
                    matches = [call for call in resolved_by_program[owner]
                               if call.get('line_start') == proof.get('line_start')
                               and call.get('paragraph') == proof.get('paragraph')
                               and call.get('target_variable') == expression.upper()]
                    if len(matches) == 1:
                        resolved_call = matches[0]
                        row['target_kind'] = resolved_call['target_kind']
                        row['target_resolution'] = resolved_call['target_resolution']
                        if resolved_call['target_kind'] == 'resolved_variable':
                            row['recorded_target'] = row['target']
                            row['target'] = resolved_call['target']
                            row['evidence'] = {**proof, 'target_analyzed': row['target'] in self.programs}
                            row['source_artifacts'] = ['corpus.relationships.json', 'program.source_lines.jsonl']
                            row['id'] = digest((row.get('id'), row['target_resolution']))
                row['name'] = f"{row.get('kind')}:{row.get('source')}->{row.get('target')}"
                row['_artifact'] = 'corpus.relationships.json'
                row['_row_id'] = digest(row)
                rows.append(row)
        elif tool == 'inventory':
            rows = []
            for p in self.programs:
                row = {'name': p, 'program': p, '_artifact': 'corpus.registry.json'}
                try:
                    members = self.rows(p, 'files')
                    row['source_members'] = [r['source_file'] for r in members]
                    row['source_member_count'] = len(members)
                    row['source_members_evidence'] = 'program.source_lines.jsonl'
                except (ToolError, OSError) as error:
                    row['source_members_unavailable'] = str(error)
                row['_row_id'] = digest(row)
                rows.append(row)
        elif tool == 'query':
            programs = args.get('programs') or []
            jcl = str(args.get('table', '')).startswith('jcl_')
            if jcl and isinstance(programs, list) and programs and not any(
                    str(p).upper() in self.programs for p in programs):
                # 16 Dec: the model passed a job name (or "JCL") as the program.
                # No analyzed program is named, so read the library and keep the
                # named jobs; a name that is no job keeps the whole library.
                library = self.corpus_jcl_rows(args['table'])
                wanted = {str(p).upper() for p in programs}
                named_jobs = [r for r in library if str(r.get('job', '')).upper() in wanted]
                rows = named_jobs or library
                args.pop('programs', None)
                if named_jobs:
                    args['where'] = [*args.get('where', []), {'field': 'job', 'op': 'in',
                                                              'value': sorted(wanted)}]
            elif not programs and jcl:
                # 16 Dec: every JCL question began with query(jcl_jobs) and no
                # program; the job library had no way in, so 6 of 9 failed.
                rows = self.corpus_jcl_rows(args['table'])
            elif not programs and args.get('table') in CORPUS_TABLES:
                # 16 Dec: "how many programs have more than 2000 lines" needed every
                # program named. These tables are cached per process, so the whole
                # corpus is cheap to read after the first time.
                rows = [r for p in self.programs for r in self.corpus_rows(p, args['table'])]
            elif not isinstance(programs, list) or not programs:
                raise ToolError('query needs programs, for example ["PROGA"]. Only '
                                + ', '.join(sorted(CORPUS_TABLES)) + ' and jcl_* tables may omit '
                                'programs to read the whole corpus.')
            else:
                rows = [r for p in dict.fromkeys(programs) for r in self.rows(p, args['table'])]
        elif tool == 'select':
            rows, _ = self.evaluate(args['parent'], depth + 1, unresolved)
            if args['basis'] == 'displayed':
                by_id = {r['_row_id']: r for r in rows}
                rows = [by_id[i] for i in args['displayed_ids'] if i in by_id]
        elif tool == 'compare':
            left, _ = self.evaluate(args['left'], depth + 1, unresolved)
            right, _ = self.evaluate(args['right'], depth + 1, unresolved)
            key = self.resolve_field(left + right, args.get('field', 'name'), 'comparing', every=True)
            if key != args.get('field', 'name'):
                args['field'] = key
            if any(field(r, key) is None for r in left + right):
                raise ToolError('Comparison field unavailable.')
            if key in {'name', 'target'}:
                # A variable is local to its caller. Identical spellings do not
                # establish a shared destination, even across nested comparisons.
                def resolved(group):
                    for row in group:
                        if row.get('target_kind') == 'unresolved_variable':
                            unresolved.add(digest(row))
                        else:
                            yield row
                left, right = list(resolved(left)), list(resolved(right))
            a = {str(field(r, key)).upper() for r in left}
            b = {str(field(r, key)).upper() for r in right}
            op = args.get('operation')
            values = a & b if op == 'intersection' else a - b if op == 'difference' else a | b if op == 'union' else None
            if values is None:
                raise ToolError('Comparison requires intersection, difference or union.')
            # Index the provenance once. A large intersection previously rescanned
            # every source row for every distinct member of the answer.
            grouped_members = {value: [] for value in values}
            provenance_fields = ('name', 'program', 'caller', 'target', 'target_kind', 'call_type', 'paragraph',
                                 'source_file', 'line', 'line_start', '_artifact', '_row_id')
            for group in (left, right):
                for row in group:
                    for member in row.get('members', [row]):
                        value = str(field(member, key)).upper()
                        if value in grouped_members:
                            grouped_members[value].append({k: member[k] for k in provenance_fields if k in member})
            rows = [{'name': value, 'members': grouped_members[value],
                     '_artifact': 'derived_set_operation', '_row_id': digest((recipe, value))}
                    for value in sorted(values)]
            if key != 'name':
                for row in rows:
                    row[key] = row['name']
        else:
            raise ToolError('Invalid replay operation.')
        for predicate in args.get('where', []):
            if isinstance(predicate, dict) and isinstance(predicate.get('field'), str):
                predicate['field'] = self.resolve_field(rows, predicate['field'], 'filters', strict=False)
        category_values = {key: {str(field(r, key)).casefold() for r in rows if field(r, key) is not None}
                           for key in ('call_type', 'command', 'classification')}
        schema_rows = rows
        for predicate in args.get('where', []):
            key = predicate.get('field', '')
            missing = object()
            actual_values = [field(r, key, missing) for r in schema_rows]
            present = [v for v in actual_values if v is not missing]
            wanted = predicate.get('value')
            values = wanted if isinstance(wanted, list) else [wanted]
            if present and all(isinstance(v, bool) for v in present) and any(str(v).lower() not in {'true', 'false'} for v in values):
                raise ToolError(f'Field {key} is boolean; use true or false as the value, not an operator or field name.')
            if predicate.get('field') == 'origin' and predicate.get('op') in {'eq', 'in'}:
                values = predicate.get('value')
                values = values if isinstance(values, list) else [values]
                origins = {str(r.get('origin', '')).upper() for r in rows}
                if any(str(v).upper() in self.programs and str(v).upper() not in origins for v in values):
                    error = ToolError('Program scope is already selected by programs. origin is a declaration origin, not the owning program; remove this ownership filter or use a recorded origin.')
                    error.suggested_where = [p for p in args.get('where', []) if p != predicate]
                    raise error
            if schema_rows and not present and key not in {'target_variable', 'target_kind', 'target_resolution'}:
                hint = (' Use quality(programs) for reachability/unused findings, not paragraph inventory filters.'
                        if args.get('table') == 'paragraphs' else '')
                fields = sorted({k for r in schema_rows for k in r if not k.startswith('_')})
                raise ToolError(f'Field {key} is unavailable; inspect the table schema before filtering. '
                                f'Fields here for filters: {", ".join(fields[:25])}.' + hint)
            if tool == 'query' and args.get('table') in {'variables', 'copybooks', 'paragraphs'} and predicate.get('field') == 'name':
                values = predicate.get('value')
                values = values if isinstance(values, list) else [values]
                names = {str(r.get('name', '')).upper() for r in rows}
                if any(str(v).upper() in self.programs and str(v).upper() not in names for v in values):
                    raise ToolError('Entity type mismatch: this filter names a program, not an entity in this table. Program scope is already set by programs; do not use it as a row-name filter.')
                if predicate.get('op', 'eq') in {'eq', 'in'}:
                    missing = {str(v).upper() for v in values} - names
                    alternatives = {}
                    for other in ('variables', 'paragraphs', 'copybooks', 'calls'):
                        if not missing or other == args['table']:
                            continue
                        try:
                            known = {str(r['name']).upper() for p in programs for r in self.rows(p, other)}
                        except (ToolError, OSError, KeyError):
                            continue
                        for name in missing & known:
                            alternatives.setdefault(name, []).append(other)
                    if alternatives:
                        raise EntityTypeMismatch(f'Entity type mismatch: {alternatives} are recorded in other tables, not {args["table"]}. Reconsider the entity type. No query has been silently redirected.', programs, alternatives)
            # Categorical values are constrained by the artifact vocabulary.
            # An invalid category is not a legitimate empty result.
            if predicate.get('field') in category_values and category_values[predicate['field']]:
                allowed = category_values[predicate['field']]
                requested = predicate.get('value')
                requested = requested if isinstance(requested, list) else [requested]
                if predicate.get('op', 'eq') in {'eq', 'in'} and any(str(v).casefold() not in allowed for v in requested):
                    hint = ''
                    if args.get('table') == 'cics' and predicate['field'] == 'command':
                        paragraphs = {str(r.get('name', '')).casefold() for p in programs for r in self.rows(p, 'paragraphs')}
                        matches = [str(v) for v in requested if str(v).casefold() in paragraphs]
                        if matches:
                            hint = f' These are paragraph names: {matches}. Use flow_edges for entry/exit relationships or source(program, paragraph) for the body.'
                    raise ToolError(f'Invalid {predicate["field"]} category; recorded values: {sorted(allowed)}. Choose the correct table; COPY inclusions use copybooks.' + hint)
            try:
                rows = [r for r in rows if match(r, predicate)]
            except ToolError as error:
                if 'unavailable' not in str(error) or not schema_rows:
                    raise
                fields = sorted({k for r in schema_rows for k in r if not k.startswith('_')})
                raise ToolError(f'{error} Fields here for filters: {", ".join(fields[:25])}.') from None
        order = normalize_order(args.get('order_by', 'name' if tool != 'select' else None))
        if order:
            descending = order.startswith('-')
            name = order[1:] if descending else order
            resolved = self.resolve_field(rows, name, 'sorting', every=True)
            if 'order_by' in args:
                args['order_by'] = ('-' if descending else '') + resolved
            order = resolved
            if rows and any(field(r, order) is None for r in rows):
                raise ToolError(f'Ordering field {order} unavailable: some rows have no value.')
            rows.sort(key=lambda r: (field(r, order), r.get('program', ''), r['_row_id']), reverse=descending)
        return rows, digest((rows, sorted(unresolved))) if unresolved else digest(rows)

    def register(self, row):
        key = digest(row)
        if key not in self._ids:
            eid = f'E{len(self.evidence) + 1}'
            self._ids[key] = eid
            self.evidence[eid] = deepcopy(row)
        return self._ids[key]

    def call_relation(self, recipe):
        """Describe the executed relation, including a zero-row result."""
        args = recipe['args']
        if recipe['tool'] == 'compare':
            inputs = [self.call_relation(args[side]) for side in ('left', 'right')]
            if all(inputs):
                return {'operation': args['operation'], 'inputs': inputs,
                        'absence_scope': 'Derived set over the recorded input relationships only.'}
        if recipe['tool'] == 'select':
            relation = self.call_relation(args['parent'])
            if relation:
                relation = {**relation, 'refinement_filters': args.get('where', [])}
            return relation
        if recipe['tool'] == 'connections':
            filters = args.get('where', [])
            if not any(p.get('field') == 'kind' and p.get('op') == 'eq'
                       and p.get('value') == 'program_call' for p in filters):
                return None
            source_filters = [p for p in filters if p.get('field') == 'source' and p.get('op') in {'eq', 'in'}]
            target_filters = [p for p in filters if p.get('field') == 'target' and p.get('op') in {'eq', 'in'}]
            callers = [str(value).upper() for p in source_filters
                       for value in (p['value'] if isinstance(p.get('value'), list) else [p.get('value')])]
            return {'edge': 'caller -> target', 'caller_scope': callers or list(self.programs),
                    'target_filters': target_filters, 'filters': filters,
                    'direction': 'incoming_to_target' if target_filters else 'outgoing_from_callers',
                    'absence_scope': 'Only indexed callers with available published call artifacts are covered.'}
        if recipe['tool'] != 'query' or args.get('table') != 'calls':
            return None
        target_filters = [p for p in args.get('where', []) if p.get('field') == 'target']
        return {'edge': 'caller -> target', 'caller_scope': args.get('programs') or 'all analyzed programs',
                'target_filters': target_filters, 'filters': args.get('where', []),
                'direction': 'incoming_to_target' if target_filters else 'outgoing_from_callers',
                'absence_scope': 'Only this caller scope and these filters were checked; the reverse direction was not checked.'}

    def paragraph_operations(self, program, paragraph):
        """Join analyzed operations to their host paragraph, including COPY origin."""
        try:
            rows = self.rows(program, 'cics')
        except ToolError:
            return []
        selected = [r for r in rows if str(r.get('paragraph', '')).casefold() == paragraph.casefold()]
        return [{'evidence_id': self.register(row), **{key: row[key] for key in
                 ('program', 'paragraph', 'command', 'source_file', 'line_start', 'line_end', 'included_at_line', 'statement') if key in row},
                 'execution_semantics': {
                     'ABEND': 'Abnormal termination; a static fallthrough edge does not establish normal continuation after this operation.',
                     'LINK': 'Invoke the named program with the specified COMMAREA; LENGTH supplies its byte length, not a subsequent computation or check.',
                 }.get(str(row.get('command', '')).upper(), 'Preserve the full operation and all its operands.')}
                for row in selected]

    def paragraph_flow_context(self, program, paragraph):
        """Attach both edge roles without confusing entry conditions with body."""
        try:
            rows = self.rows(program, 'edges')
        except (ToolError, OSError) as error:
            return {'unavailable': str(error)}
        result = {'evidence_scope': 'Recorded static control-flow edges, not runtime reachability.',
                  'entry_condition_basis': 'Conditions on incoming edges whose to equals this paragraph. '
                  'Completeness covers the recorded edge inventory only, not every feasible execution path.'}
        for direction, key in (('incoming', 'to'), ('outgoing', 'from')):
            selected = [r for r in rows if str(r.get(key, '')).casefold() == paragraph.casefold()]
            result[direction] = {'total': len(selected), 'complete': len(selected) <= 20,
                'rows': [{'evidence_id': self.register(r), **r} for r in selected[:20]]}
        return result

    def review_candidates_without_inclusion(self, args):
        """Name review candidates that a needs_review/proven_unused query cannot show.

        The review artifact lists copybooks per program, but the copybooks table holds only
        the program's own COPY statements. Filtering it by a review flag therefore omits any
        candidate that is not a direct inclusion (for example a nested member) without a trace,
        so an answer could present the subset as the whole review list. Report what was left out.
        """
        wanted = {'needs_review': 'needs_review_copybooks', 'proven_unused': 'unused_copybooks_proven'}
        filtered = {p.get('field') for p in args.get('where', []) if isinstance(p, dict)} & set(wanted)
        if not filtered:
            return None
        gaps = {}
        for program in dict.fromkeys(args.get('programs', [])):
            try:
                review = self.load(program, 'architecture.unused_copybooks.json').get('content', {})
                included = {str(row.get('copybook', '')).upper() for row in self.rows(program, 'copybooks')}
            except (ToolError, OSError, ValueError):
                continue
            for flag in sorted(filtered):
                names = review.get(wanted[flag])
                if not isinstance(names, list):
                    continue
                missing = sorted({str(name).upper() for name in names} - included)
                if missing:
                    gaps.setdefault(program, {})[flag] = {
                        'review_artifact_total': len(names),
                        'direct_inclusions_matched': len(names) - len(missing),
                        'not_direct_inclusions': missing}
        return gaps or None

    def empty_filter_diagnostics(self, args):
        """Say whether the filters or the data emptied a query result.

        An empty filtered result is exact for the filters as written, but it is
        not evidence that the requested item is absent: a bare name never matches
        a qualified recorded one. Report how many unfiltered rows each filter
        matches alone, and recorded values that spell the same item differently.
        These are recorded facts, never a guess about the user's intent.
        """
        try:
            base, _ = self.evaluate({'tool': 'query', 'args': {**args, 'where': []}})
        except ToolError:
            return None
        if not base:
            return {'unfiltered_total': 0,
                    'conclusion': 'No rows are recorded for this table in this scope, '
                                  'so the filters did not cause the empty result.'}
        checks, unmatched = [], []
        for predicate in args.get('where', []):
            key, op, wanted = predicate.get('field', ''), predicate.get('op', 'eq'), predicate.get('value')
            try:
                matching = sum(1 for row in base if match(row, predicate))
            except ToolError:
                matching = None
            checks.append({'field': key, 'op': op, 'value': wanted, 'matching_rows': matching})
            if matching != 0 or op not in {'eq', 'in', 'contains'}:
                continue
            recorded = {str(value) for value in (field(row, key) for row in base)
                        if isinstance(value, (str, int)) and not isinstance(value, bool)}
            for requested in (wanted if isinstance(wanted, list) else [wanted]):
                similar = similar_recorded_values(requested, recorded)
                if similar:
                    unmatched.append({'field': key, 'value': requested, 'similar_values': similar})
        return {'unfiltered_total': len(base), 'filters': checks, 'unmatched_filters': unmatched,
                'conclusion': 'Zero rows reflect these filters over the recorded rows. A filter with '
                              'matching_rows=0 matched no recorded value; compare similar_values before '
                              'concluding the item is absent.'}

    def data_dependencies(self, args):
        """Bounded may-dependency paths from co-recorded reads and writes.

        No execution feasibility or reaching-definition claim is inferred.
        Matching location AND statement prevents joins across unrelated sites.
        """
        paths = []
        source, target = args['source'].upper(), args['target'].upper()
        depth_limit = args.get('max_depth', 4)
        for program in args['programs']:
            definitions = {str(r.get('name', '')).upper(): r for r in self.rows(program, 'variables')}
            sites = {}
            for row in self.rows(program, 'variable_access'):
                if not row.get('line_start') or not row.get('statement'):
                    continue
                key = (row.get('source_file'), row.get('paragraph'), row['line_start'], row['statement'])
                site = sites.setdefault(key, {'read': set(), 'write': set(), 'row': row})
                kind = row.get('access_kind')
                if kind in {'read', 'read_write'}:
                    site['read'].add(str(row['variable']).upper())
                if kind in {'write', 'read_write'}:
                    site['write'].add(str(row['variable']).upper())
            adjacency = {}
            for site in sites.values():
                for reader in site['read']:
                    for writer in site['write'] - {reader}:
                        r = site['row']
                        edge = {k: r[k] for k in ('program', 'source_file', 'paragraph', 'line_start', 'statement') if k in r}
                        adjacency.setdefault(reader, []).append({**edge, 'from': reader, 'to': writer})
            queue = [(source, [], {source})]
            visited_states = 0
            while queue and len(paths) < 20 and visited_states < 1000:
                node, path, seen = queue.pop(0)
                visited_states += 1
                if len(path) >= depth_limit:
                    continue
                for edge in adjacency.get(node, []):
                    if edge['to'] in seen:
                        continue
                    next_path = path + [edge]
                    if edge['to'] == target:
                        names = list(dict.fromkeys([source] + [e['to'] for e in next_path]))
                        paths.append({'program': program, 'source': source, 'target': target, 'steps': next_path,
                                      'variables': [{'name': name, 'origin': definitions.get(name, {}).get('origin'),
                                          'declarations': definitions.get(name, {}).get('relationships', {}).get('declarations', [])}
                                          for name in names],
                                      '_artifact': 'derived_data_dependency'})
                    else:
                        queue.append((edge['to'], next_path, seen | {edge['to']}))
        return {'rows': [{'evidence_id': self.register(p), **p} for p in paths[:20]],
                'returned': min(len(paths), 20), 'max_depth': depth_limit,
                'limitation': 'Static may-dependencies from matching read/write sites, not proof of runtime feasibility or reaching definitions. At most 20 paths and 1000 search states per program; no path is not proof of no dependency. Inspect source conditions and declaration formats to explain behavior.'}

    def paragraph_absence(self, program, paragraph, source_file, available):
        """Citable proof that a named paragraph is not recorded in a program.

        16 Dec: asked for a made-up paragraph, the lookup correctly found
        nothing, but with nothing to cite the answer "it does not exist" was
        refused as an unsupported claim, and the question failed.
        """
        if str(paragraph).upper() in {str(p).upper() for p in available}:
            return None   # It exists; the rows were filtered for another reason.
        row = {'_artifact': 'paragraph_absence', 'program': str(program).upper(), 'paragraph': paragraph,
               'source_file': source_file, 'found': False, 'paragraphs_checked': len(available),
               'scope': f'No paragraph with this exact name among the {len(available)} paragraphs '
                        f'recorded in {source_file}. Cite this to say it does not exist in that program; '
                        'it says nothing about other programs or copybooks.'}
        return {'evidence_id': self.register(row), **row}

    def values_from_result(self, ref):
        """The distinct values of one field of a saved result, for an in filter."""
        rid, key = ref.get('result_id'), ref.get('field')
        if not isinstance(rid, str) or not isinstance(key, str) or not key or set(ref) - {'result_id', 'field'}:
            raise ToolError('A value taken from a result is {"result_id": "<id>", "field": "<field>"}.')
        rows, _ = self.evaluate(self.saved(rid)['recipe'])
        values = list(dict.fromkeys(str(field(r, key)) for r in rows if field(r, key) is not None))
        if not values:
            available = sorted({k for r in rows[:20] for k in r if not str(k).startswith('_')})
            raise ToolError(f'Result {rid} has no values in field {key}'
                            + (f'; its fields are {", ".join(available)}.' if available else '; it is empty.'))
        return values

    def saved(self, rid):
        saved = self.memory['collections'].get(rid)
        if saved is None:
            raise ToolError('Unknown result set; use the conversation result handles.')
        _, fingerprint = self.evaluate(saved['recipe'])
        if fingerprint != saved['fingerprint']:
            raise ToolError('Corpus changed since this result; issue a fresh query.')
        return saved

    def execute(self, tool, args):
        if not isinstance(args, dict):
            raise ToolError('Tool arguments must be an object.')
        args = deepcopy(args)
        for predicate in args.get('where') or []:
            if isinstance(predicate, dict) and predicate.get('op') in OP_ALIASES:
                predicate['op'] = OP_ALIASES[predicate['op']]  # '>' means gt
            if isinstance(predicate, dict) and isinstance(predicate.get('value'), dict):
                # 16 Dec: "which of those copybooks do other programs use" needed
                # 22 names copied from the previous result; the model sent an
                # empty list instead. The filter now takes them from the result.
                if predicate.get('op') not in {'eq', 'in'}:
                    raise ToolError('A filter value taken from a result needs op in.')
                predicate['value'] = self.values_from_result(predicate['value'])
                predicate['op'] = 'in'
            if isinstance(predicate, dict) and predicate.get('op') == 'in' and predicate.get('value') == []:
                # An empty list matches nothing, and 0 rows then read as an
                # answer ("no other program uses them"). It is a request error.
                raise ToolError(f'The in filter on {predicate.get("field")} has no values, so it would match '
                                'nothing. List the names, or take them from an earlier result with value '
                                '{"result_id": "<id>", "field": "<field>"}.')
        try:
            validate_tool(tool, args)
        except ValueError as error:
            raise ToolError(str(error)) from error
        if tool == 'query' and args.get('table') == 'calls':
            # A call target need not be an analyzed program. Naming it as a
            # searched program failed with a generic registry error, and the
            # model then dropped the target filter altogether (4 Dec).
            unknown = [str(p) for p in args.get('programs', []) if str(p).upper() not in self.programs]
            if unknown:
                raise ToolError(f'{", ".join(unknown[:5])} is not in the analyzed program registry, so it cannot be '
                                'searched for call records. For calls, programs lists the analyzed CALLERS to search; '
                                'a call target need not be analyzed. To find calls to it, keep only the caller in '
                                'programs and add where target eq that name, or use callers(target=...). To check '
                                'whether it exists, call describe(identifier).')
        if tool == 'data_dependencies':
            return self.data_dependencies(args)
        if tool == 'jcl_details':
            return self.jcl_details(args['evidence_id'], args.get('jcl_scope', 'step'))
        if tool == 'files':
            return self.execute('query', {**args, 'programs': args.get('programs') or list(self.programs), 'table': 'files'})
        if tool == 'flow_edges':
            direction, paragraph = args.pop('direction', None), args.pop('paragraph', None)
            if paragraph:
                if not direction:
                    raise ToolError('flow_edges needs direction when a paragraph is selected.')
                where = [{'field': 'to' if direction == 'incoming' else 'from',
                          'op': 'eq', 'value': paragraph}]
            else:
                where = []  # Program-wide CFG; there is no paragraph to orient around.
            return self.execute('query', {**args, 'table': 'edges', 'where': where})
        if tool == 'variable_access':
            variables = args.pop('variables')
            if any(not name or '*' in name or '?' in name for name in variables):
                raise ToolError('variable_access requires literal variable identifiers, not wildcards. '
                                'For a variable inventory use query table=variables; controls_flow is a boolean property. '
                                'For all access sites use query table=variable_access without an identifier filter.')
            kind = args.pop('access_kind', None)
            where = [{'field': 'variable', 'op': 'in', 'value': variables}]
            if kind:
                where.append({'field': 'access_kind', 'op': 'eq', 'value': kind})
            return self.execute('query', {**args, 'table': 'variable_access', 'where': where})
        if tool == 'copybooks':
            return self.execute('query', {**args, 'table': 'copybooks'})
        if tool == 'callees':
            target = args.pop('target', None)
            return self.execute('query', {**args, 'table': 'calls',
                **({'where': [{'field': 'target', 'op': 'in' if isinstance(target, list) else 'eq', 'value': target}]} if target else {})})
        if tool == 'source_range':
            start, end = args.pop('start'), args.pop('end')
            return self.execute('source', {**args, 'spans': [[start, end]]})
        if tool == 'source_outline':
            filename = args.get('source_file') or args['program'].upper() + '.CBL'
            source = [r for r in self.rows(args['program'], 'source')
                      if r.get('source_file', '').upper() == filename.upper()]
            if not source:
                raise ToolError('Source member unavailable; query files for the exact recorded member name.')
            terms = [term.upper() for term in args.get('terms', [])]
            requested_verbs = set(args.get('verbs', []))
            groups = {}
            for row in source:
                if row.get('is_comment') or row.get('is_blank') or not row.get('paragraph') or row.get('division') in {
                        'DATA DIVISION', 'IDENTIFICATION DIVISION', 'ENVIRONMENT DIVISION'}:
                    continue
                text = str(row.get('normalized') or row.get('text', '')).strip()
                code = re.sub(r"'(?:[^']|'')*'|\"[^\"]*\"", ' ', text.upper())
                verbs = set(re.findall(r'(?<![A-Z0-9-])(?:COMPUTE|ADD|SUBTRACT|MULTIPLY|DIVIDE|OPEN|READ|WRITE|CLOSE|CALL|PERFORM|IF|EVALUATE|MOVE|EXEC)(?![A-Z0-9-])', code))
                group = groups.setdefault(row['paragraph'], {'name': row['paragraph'], 'program': args['program'],
                    'source_file': filename, 'first_line': row['line'], 'last_line': row['line'],
                    'verbs': set(), 'term_match': not terms, 'matches': []})
                group['first_line'] = min(group['first_line'], row['line'])
                group['last_line'] = max(group['last_line'], row['line'])
                group['verbs'].update(verbs)
                term_match = not terms or any(term in text.upper() for term in terms)
                group['term_match'] |= term_match
                if term_match and (not requested_verbs or verbs & requested_verbs) and len(group['matches']) < 8:
                    group['matches'].append({'line': row['line'], 'text': text})
            rows = []
            for group in groups.values():
                if group.pop('term_match') and (not requested_verbs or group['verbs'] & requested_verbs):
                    group['verbs'] = sorted(group['verbs'])
                    group['_artifact'] = 'source.outline'
                    rows.append(group)
            rows.sort(key=lambda row: row['first_line'])
            offset, limit = args.get('offset', 0), args.get('limit', 30)
            return {'rows': [{'evidence_id': self.register(row), **row} for row in rows[offset:offset + limit]],
                    'division_headers': [{'evidence_id': self.register(row), 'line': row['line'],
                                          'source_file': row['source_file'], 'text': row['text']}
                                         for row in source if re.match(r'^(?:IDENTIFICATION|ENVIRONMENT|DATA|PROCEDURE)\s+DIVISION\b',
                                             str(row.get('normalized') or row.get('text', '')).strip(), re.I)
                                         and not row.get('is_comment')][:12],
                    'source_bounds': {'first_recorded_line': min(row['line'] for row in source),
                                      'last_recorded_line': max(row['line'] for row in source)},
                    'total_matches': len(rows), 'returned': len(rows[offset:offset + limit]),
                    'next_offset': offset + limit if limit and offset + limit < len(rows) else None,
                    'inspection_state': 'navigation_only',
                    'next_action': 'Open matching paragraph bodies with source(program, paragraph) or source_range. For zero matches, search literal source or inspect generic processing and COPY members before an absence claim.',
                    'limitation': 'Recorded paragraph/verb navigation and physical division headers, not a control-flow or business-rule proof. Zero matches do not prove behavior is absent. Read matching source and surrounding conditions before answering.'}
        if tool == 'group_context':
            program, group = args['program'].upper(), args['group'].upper()
            source_prefix = str(args.get('source_prefix') or '').upper().rstrip('-')
            filename = program + '.CBL'
            source_rows = [r for r in self.rows(program, 'source')
                           if str(r.get('source_file', '')).upper() == filename]
            declarations = [(index, row) for index, row in enumerate(source_rows)
                            if row.get('division') == 'DATA DIVISION'
                            and (row.get('declaration') or {}).get('name') == group
                            and (row.get('declaration') or {}).get('active')]
            if len(declarations) != 1:
                raise ToolError(f'Expected one active destination data-group declaration for {group}; found {len(declarations)}. '
                                'For fields of an interface shown in a map row, group is the map-row data group '
                                'and source_prefix is the interface name. Correct those roles before retrying.')
            start, parent = declarations[0]
            level = parent['declaration']['level']
            layout = [parent]
            for row in source_rows[start + 1:]:
                if row.get('division') != 'DATA DIVISION':
                    break
                declaration = row.get('declaration') or {}
                if declaration.get('active') and declaration.get('level', 99) <= level:
                    break
                if declaration.get('active') and declaration.get('level', 0) > level:
                    layout.append(row)
            members = {row['declaration']['name'] for row in layout}
            group_pattern = re.compile(r'(?<![A-Z0-9-])' + re.escape(group) + r'(?![A-Z0-9-])')
            procedures = [row for row in source_rows if row.get('division') == 'PROCEDURE DIVISION'
                          and row.get('paragraph') and not row.get('is_comment')]
            hosts = {row['paragraph'] for row in procedures
                     if group_pattern.search(str(row.get('normalized', row.get('text', ''))).upper())}
            names = [re.compile(r'(?<![A-Z0-9-])' + re.escape(name) + r'(?![A-Z0-9-])')
                     for name in members]
            relevant = [row for row in procedures if row['paragraph'] in hosts and
                        (any(pattern.search(str(row.get('normalized', row.get('text', ''))).upper())
                             for pattern in names) or
                         source_prefix + '-' in str(row.get('normalized', row.get('text', ''))).upper()
                         if source_prefix else any(pattern.search(
                             str(row.get('normalized', row.get('text', ''))).upper()) for pattern in names))]
            selected = [*layout, *relevant]
            source_fields = sorted({name for row in relevant
                for name in re.findall(r'\b' + re.escape(source_prefix) + r'-[A-Z0-9-]+\b',
                    str(row.get('normalized', row.get('text', ''))).upper())}) if source_prefix else []
            self.group_contexts.append({'program': program, 'group': group,
                                        'source_prefix': source_prefix,
                                        'candidate_source_fields': source_fields})
            output_moves = [row for row in relevant if re.search(
                r'\bMOVE\s+' + re.escape(group) + r'\s+TO\b',
                str(row.get('normalized', row.get('text', ''))).upper())]
            return {'rows': [{'evidence_id': self.register(row),
                              **{key: row[key] for key in ('program', 'source_file', 'line',
                                  'paragraph', 'text', 'declaration') if key in row}}
                             for row in selected[:80]],
                    'returned': min(len(selected), 80), 'total_matches': len(selected),
                    'group': group, 'member_names': sorted(members - {group, 'FILLER'}),
                    'preparation_paragraphs': sorted(hosts), 'source_prefix': source_prefix or None,
                    'candidate_source_fields': source_fields,
                    'output_transfers': [{'line': row['line'], 'paragraph': row['paragraph'],
                                          'statement': row['text'].strip()} for row in output_moves],
                    'complete': len(selected) <= 80,
                    'limitation': 'Relevant source lines, not a proven complete value-flow graph. '
                                  'Inspect surrounding statements for intermediate values and conditions.'}
        if tool == 'describe':
            identifier = args['identifier'].upper()
            if identifier in self.programs:
                result = self.execute('query', {'programs': [identifier], 'table': 'summary'})
                if args.get('depth') == 'detailed':
                    result['detail_coverage'] = {}
                    sample_limit = 16 if self.config.investigation.profile == 'large' else 8
                    for table in ('calls', 'edges', 'cics'):
                        try:
                            records = self.rows(identifier, table)
                            result['detail_coverage'][table] = {'total': len(records), 'returned': min(sample_limit, len(records))}
                            for record in records[:sample_limit]:
                                row = {k: record[k] for k in ('program', '_artifact', 'name', 'caller', 'target',
                                    'paragraph', 'line_start', 'line', 'statement', 'parameters', 'commarea', 'length', 'call_type',
                                    'from', 'to', 'type', 'condition', 'evidence', 'command') if k in record}
                                if table == 'calls':
                                    row['relation'] = self.call_relation({'tool': 'query', 'args': {'programs': [identifier], 'table': 'calls'}})
                                    row['call_inventory_counts'] = {kind: sum(r.get('call_type') == kind for r in records)
                                        for kind in {r.get('call_type') for r in records} if kind}
                                result['rows'].append({'evidence_id': self.register(row), **row})
                        except (ToolError, OSError) as exc:
                            result['detail_coverage'][table] = {'unavailable': str(exc)}
                    result['returned'] = len(result['rows'])
                    result['detail_limitations'] = 'Behavioral samples, not exhaustive paths or full implementation proof. Query specific aspects for more detail.'
                return result
            matches, paragraphs, gaps = [], [], []
            programs = list(args.get('programs') or self.programs)
            wanted = None
            if not args.get('programs'):
                # Read only the programs and tables that record this name.
                index, index_gaps = self.name_index()
                wanted = index.get(identifier, set())
                gaps = list(index_gaps)
            for program in programs:
                for table in DESCRIBE_TABLES:
                    if wanted is not None and (program, table) not in wanted:
                        continue
                    try:
                        rows = self.rows(program, table)
                    except ToolError as error:
                        gaps.append({'program': program, 'table': table, 'error': str(error)})
                        continue
                    for row in rows:
                        name = str(row.get('name', '')).upper()
                        if name != identifier and not (table == 'files' and Path(name).stem == identifier):
                            continue
                        selected = {k: row[k] for k in ('program', '_artifact', 'name', 'caller', 'target',
                            'call_type', 'paragraph', 'parameters', 'commarea', 'line_start', 'line',
                            'source_file', 'statement', 'origin', 'controls_flow', 'evidence', 'relationships') if k in row}
                        selected['entity_type'] = table
                        matches.append({'evidence_id': self.register(selected), **selected})
                        if table == 'paragraphs':
                            paragraphs.append(self.execute('source', {'program': program,
                                'source_file': row['source_file'], 'paragraph': row['name']}))
            # The registry fact is a row with its own evidence ID, so "is X analyzed?" has
            # citable evidence even when no role matches. Never put the program list in it.
            count = len(self.programs)
            lookup = {'_artifact': 'verified_entity_lookup', 'identifier': identifier,
                      'in_analyzed_registry': False, 'analyzed_program_count': count,
                      'statement': f'{identifier} is not in the analyzed program registry of {count} programs. '
                                   f'Recorded roles of this name in the searched programs: {len(matches)}.',
                      'searched_program_count': len(programs), 'matched_roles': len(matches),
                      'analysis_gap_count': len(gaps), 'analysis_gaps': gaps[:10],
                      'scope': 'Registry membership and recorded roles, not proof of an available program implementation.'}
            if args.get('programs'):
                lookup['programs'] = programs
            lookup_id = self.register(lookup)
            # With no matching role the registry fact is the whole answer: return it as a row.
            rows = matches or [{'evidence_id': lookup_id, **lookup}]
            return {'rows': rows, 'returned': len(rows),
                    'lookup_evidence_id': lookup_id, 'analysis_gap_count': len(gaps),
                    'analysis_gaps': gaps[:10], 'paragraph_contexts': paragraphs,
                    'limitation': 'Recorded entity roles only. A called program is not necessarily analyzed; its implementation cannot be inferred from its interface.'}
        if tool == 'quality':
            reports = []
            for program in dict.fromkeys(args['programs']):
                for table in ('quality', 'copybook_review'):
                    try:
                        for row in self.rows(program, table):
                            # Keep the findings, not a large nested dump of every
                            # comment/reference. Details remain inspectable.
                            selected = {k: row[k] for k in ('program', '_artifact',
                                'commented_out_code_count', 'unreachable_paragraphs', 'cfg_reachability',
                                'copybooks_total', 'needs_review_count', 'needs_review_copybooks',
                                'unused_copybooks_proven', 'proof_level', 'limitations') if k in row}
                            if 'commented_out_code_count' in selected:
                                selected['commented_out_code_unit'] = 'classified commented-code records; not a physical-line total'
                            reports.append({'evidence_id': self.register(selected), **selected})
                    except ToolError as error:
                        reports.append({'program': program, 'analysis_gap': str(error)})
            return {'rows': reports, 'limitation': 'Static analyzed findings; review candidates are not proven unused.'}
        if tool == 'callers':
            target = args.pop('target')
            return self.execute('query', {**args, 'programs': args.get('programs') or list(self.programs),
                'table': 'calls', 'where': [{'field': 'target', 'op': 'in' if isinstance(target, list) else 'eq', 'value': target}]})
        if tool == 'shared_elsewhere':
            saved = self.saved(args.get('result_id'))
            parent = saved['recipe']
            origin = parent
            while origin['tool'] == 'select':
                origin = origin['args']['parent']
            table = origin['args'].get('table')
            owners = origin['args'].get('programs', [])
            if origin['tool'] != 'query' or table not in {'copybooks', 'calls'} or len(owners) != 1:
                raise ToolError('Use a saved copybook or outgoing calls query for one program.')
            if args.get('basis') not in {'displayed', 'collection'}:
                raise ToolError('Choose displayed or collection.')
            if args['basis'] == 'displayed' and not saved.get('displayed_ids'):
                raise ToolError('No displayed members to compare.')
            left = {'tool': 'select', 'args': {'parent': parent, 'basis': args['basis'],
                                               'displayed_ids': saved['displayed_ids']}}
            right = {'tool': 'query', 'args': {'table': table, 'where': [
                {'field': 'program', 'op': 'neq', 'value': owners[0]}]}}
            args = {'left': left, 'right': right, 'operation': 'intersection', 'field': 'name',
                    'limit': args.get('limit', 100), 'offset': args.get('offset', 0)}
        if tool in {'connections', 'inventory', 'query', 'select', 'compare', 'compare_groups', 'compare_programs', 'compare_many', 'shared_elsewhere'}:
            shared = tool == 'shared_elsewhere'
            if not shared and any(k in args for k in ('parent', 'left', 'right', 'displayed_ids')):
                raise ToolError('Internal replay fields cannot be supplied by the model.')
            direct = tool == 'compare_programs'
            grouped = tool == 'compare_groups'
            many = tool == 'compare_many'
            if many:
                queries = [{'tool': 'query', 'args': {'programs': [owner], 'table': args['table'],
                                                    'where': args.get('where', [])}}
                           for owner in args['programs']]
                combined = queries[0]
                for query in queries[1:-1]:
                    combined = {'tool': 'compare', 'args': {'left': combined, 'right': query,
                                'field': args.get('field', 'name'), 'operation': args['operation']}}
                args = {'left': combined, 'right': queries[-1], 'field': args.get('field', 'name'),
                        'operation': args['operation'], 'offset': args.get('offset', 0),
                        'limit': args.get('limit', 100)}
                tool = 'compare'
            elif direct:
                def program_query(owner):
                    return {'tool': 'query', 'args': {'programs': [owner], 'table': args['table'],
                                                    'where': args.get('where', [])}}
                args = {'left': program_query(args['left_value']), 'right': program_query(args['right_value']),
                        'operation': args['operation'], 'field': args.get('field', 'name'),
                        'offset': args.get('offset', 0), 'limit': args.get('limit', 100)}
                tool = 'compare'
            elif grouped:
                saved = self.saved(args['result_id'])
                rows, _ = self.evaluate(saved['recipe'])
                key = args['group_by']
                if rows and any(field(r, key) is None for r in rows):
                    raise ToolError('Grouping field unavailable.')
                def group(value):
                    return {'tool': 'select', 'args': {'parent': saved['recipe'], 'basis': 'collection',
                        'displayed_ids': [], 'where': [{'field': key, 'op': 'eq', 'value': value}]}}
                args = {'left': group(args['left_value']), 'right': group(args['right_value']),
                        'operation': args['operation'], 'field': args.get('field', 'name'),
                        'offset': args.get('offset', 0), 'limit': args.get('limit', 100)}
                tool = 'compare'
            if tool == 'select':
                saved = self.saved(args.pop('result_id', ''))
                if args.get('basis') not in {'collection', 'displayed'}:
                    raise ToolError('Select basis must be collection or displayed.')
                page = saved.get('displayed_page') or {}
                # An exact continuation offset is outside the visible subset.
                # Preserve displayed semantics for every in-page refinement.
                if (args['basis'] == 'displayed' and args.get('offset', 0) > 0
                        and args['offset'] == page.get('next_offset')
                        and not args.get('where') and not args.get('order_by')):
                    args['basis'] = 'collection'
                parent = saved['recipe']
                # Repeated page turns do not change the underlying set. Keep
                # filters and displayed-only selections, collapse identity steps.
                while (parent['tool'] == 'select' and parent['args']['basis'] == 'collection'
                       and not parent['args'].get('where') and not parent['args'].get('order_by')):
                    parent = parent['args']['parent']
                args['parent'] = parent
                args['displayed_ids'] = saved['displayed_ids']
            if shared:
                tool = 'compare'
            elif tool == 'compare' and not (grouped or direct or many):
                args['left'] = self.saved(args.pop('left_id', ''))['recipe']
                args['right'] = self.saved(args.pop('right_id', ''))['recipe']
            offset, limit = args.pop('offset', 0), args.pop('limit', 100)
            forced = self.__dict__.pop('_full_page', None)   # system-only, see full_collection
            if forced:
                limit = forced
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= max(100, forced or 0):
                raise ToolError('offset must be nonnegative; limit is 0..100 (0 returns count only).')
            recipe = {'tool': tool, 'args': args}
            self.field_corrections = {}
            unresolved = set()
            rows, fingerprint = self.evaluate(recipe, unresolved=unresolved)
            if shared and self.__dict__.get('corpus_gaps', {}).get(table):
                raise ToolError('Missing analysis for one or more programs. Shared membership is incomplete.')
            corrections = dict(self.field_corrections)
            shown = rows[offset:offset + limit]
            rid = digest((recipe, fingerprint, offset, limit))
            self.memory['collections'][rid] = {
                'recipe': recipe, 'fingerprint': fingerprint, 'total': len(rows),
                'displayed_page': {'offset': offset, 'limit': limit, 'returned': len(shown),
                                   'order_by': query_subject(recipe)['order_by'],
                                   'next_offset': offset + len(shown) if limit and offset + len(shown) < len(rows) else None},
                'displayed_ids': [r['_row_id'] for r in shown],
                'preview': [{'name': r.get('name'), 'program': r.get('program'), 'row_id': r['_row_id']} for r in shown[:12]]}
            self.memory['collections'] = dict(list(self.memory['collections'].items())[-8:])
            self.memory['last_result_id'] = rid
            def result_unit(recipe):
                if recipe['tool'] == 'inventory':
                    return 'analyzed programs'
                if recipe['tool'] == 'connections':
                    return TABLE_INFO['connections'][0]
                if recipe['tool'] == 'select':
                    return result_unit(recipe['args']['parent'])
                return TABLE_INFO.get(recipe['args'].get('table'), ('set members', ''))[0]
            unit = result_unit(recipe)
            relation = self.call_relation(recipe)
            summary = {'recipe': recipe, 'result_id': rid, 'unit': unit, 'total_matches': len(rows), 'offset': offset,
                       'returned': len(shown), 'complete': offset == 0 and len(shown) == len(rows),
                       'member_rows': shown,
                       'programs': sorted({r['program'] for r in rows if r.get('program')} or set(args.get('programs', []))),
                       'source_artifacts': sorted({r['_artifact'] for r in rows if r.get('_artifact')}),
                       'relation': relation, '_artifact': 'verified_collection_operation'}
            if tool == 'connections':
                base = artifacts.find_final_scripts_root()
                graph_path = Path(base) / 'corpus.relationships.json'
                with file_read(graph_path, role='cross-program relationship graph coverage'):
                    graph = json.loads(graph_path.read_text(encoding='utf-8'))
                summary['coverage'] = graph.get('coverage', {})
                summary['limitations'] = graph.get('limitations', [])
                summary['known_jcl_jobs'] = graph.get('known_jcl_jobs', [])
                summary['jobs_without_analyzed_program_link'] = graph.get('jobs_without_analyzed_program_link', [])
            table = recipe['args'].get('table')
            summary['evidence_scope'] = {
                'source_operations': 'Lexical statement starts in recorded source members, including copybooks. Split EXEC prefixes are joined. Inspect source for scope, conditions and effects. Zero matches cannot rule out inline verbs or omitted source.',
                'variable_access': 'Recorded accesses to the exact queried identifiers only. Zero direct group-name writes does not cover child fields, redefinitions, aliases, or a by-reference callee. Source line order alone is not proof of post-call execution order. Zero accesses does not prove undeclared; query variables for existence.',
                'copybooks': 'COPY inclusion. Unused/review claims require explicit needs_review/proven_unused fields and review_source; missing review fields mean unknown. Inclusion alone proves no unused status.',
                'edges': 'Static graph edges. Use source_operation/evidence for COBOL verbs; graph CALL can mean PERFORM. No runtime feasibility proof.',
                'calls': 'Recorded caller-to-target relationships within this query scope. If total_matches=0, there are no matching call parameters to report in this scope.',
            }.get(table, 'Only the recorded facts and applied predicates in this collection are established.')
            if unresolved:
                summary['unresolved_sites'] = len(unresolved)
                summary['evidence_scope'] = (
                    f'Only identified targets compared. {len(unresolved)} unresolved call sites excluded. '
                    'Shared or exclusive membership may change if these calls are resolved.')
            if tool == 'query' and table and table.startswith('jcl_'):
                summary['source_artifacts'] = ['jcl.file_io.json']
                summary['programs'] = sorted({program.upper() for program in args.get('programs') or []})
                summary['evidence_scope'] = ('Recorded JCL links and DD evidence only. Known jobs counts the '
                    'analyzed JCL library, not jobs linked to the program. No matching rows does not prove '
                    'that a program never runs in JCL or that no JCL was supplied.')
                summary['jcl_coverage'] = []
                if not summary['programs']:
                    summary['jcl_scope'] = 'whole JCL library'
                    summary['evidence_scope'] = (
                        'The whole analyzed JCL library. jcl_jobs lists every known job; linked_programs are '
                        'the analyzed COBOL programs its steps run (empty: utilities or unanalyzed programs '
                        'only). Other jcl_* rows cover steps that run analyzed programs; for every step of '
                        'one job call jcl_details(jcl_scope="job") on one of its step rows.')
                for program in summary['programs']:
                    content = self.load(program, 'jcl.file_io.json').get('content', {})
                    jobs = content.get('known_jobs')
                    steps = content.get('matching_steps')
                    summary['jcl_coverage'].append({'program': program,
                        'known_jobs': len(jobs) if isinstance(jobs, list) else None,
                        'linked_steps': len(steps) if isinstance(steps, list) else None})
            diagnostics = (self.empty_filter_diagnostics(args)
                           if tool == 'query' and not rows and args.get('where') else None)
            if diagnostics:
                summary['filter_diagnostics'] = diagnostics
            review_gaps = (self.review_candidates_without_inclusion(args)
                           if tool == 'query' and table == 'copybooks' else None)
            if review_gaps:
                summary['review_candidates_without_inclusion'] = review_gaps
            result = {'result_id': rid, 'unit': unit, 'relation': relation,
                    'offset': offset, 'evidence_scope': summary['evidence_scope'],
                    'total_matches': len(rows), 'returned': len(shown),
                    'complete': summary['complete'], 'collection_evidence_id': self.register(summary),
                    'available_fields': sorted({k for r in rows[:20] for k in r if not k.startswith('_')}),
                    'rows': [{'evidence_id': self.register({**r, 'result_id': rid, 'relation': relation}), **r} for r in shown]}
            if corrections:
                result['field_corrections'] = {
                    **corrections, 'note': 'These field names were not in the rows; the listed fields were used. '
                                           'Use them in later calls.'}
            if tool == 'connections':
                gaps = [{'program': program, 'artifact': artifact, 'status': status}
                        for program, statuses in summary['coverage'].items()
                        for artifact, status in statuses.items() if status != 'available']
                result['coverage_summary'] = {'programs': len(summary['coverage']),
                    'gaps_count': len(gaps), 'gaps_preview': gaps[:20],
                    'known_jcl_jobs': len(summary['known_jcl_jobs']),
                    'jobs_without_analyzed_program_link': len(summary['jobs_without_analyzed_program_link'])}
                result['limitations'] = summary['limitations']
            if 'jcl_coverage' in summary:
                result['jcl_coverage'] = summary['jcl_coverage']
            if tool == 'query' and not args.get('programs') and table in CORPUS_TABLES:
                missing = sorted(self.__dict__.get('corpus_gaps', {}).get(table, ()))
                result['corpus_scope'] = {'analyzed_programs': len(self.programs),
                                          'programs_without_this_analysis': len(missing),
                                          'examples_without_it': missing[:10]}
            if diagnostics:
                result['filter_diagnostics'] = diagnostics
            if review_gaps:
                result['review_candidates_without_inclusion'] = review_gaps
            if tool == 'query' and table == 'jcl_steps':
                result['detail_tool'] = ('Pass a step row evidence_id to jcl_details for EXEC text, PARM, '
                                         'all DDs, or the same-job execution inventory.')
            if tool == 'query' and table == 'variable_access':
                # Bounded, explicitly labelled windows, not guessed full statements.
                # The model can expand these through source when a branch is longer.
                result['source_contexts'] = []
                for row in shown[:5]:
                    line = row.get('line_start')
                    if not isinstance(line, int) or line < 1:
                        continue
                    try:
                        window = self.execute('source_range', {'program': row['program'],
                            **({'source_file': row['source_file']} if row.get('source_file') else {}),
                            'start': max(1, line - 1), 'end': line + 8})
                        result['source_contexts'].append({'variable': row.get('variable'),
                            'access_line': line, 'window': window,
                            'limitation': 'Bounded surrounding lines, not necessarily the complete branch. Expand source if needed.'})
                    except (ToolError, OSError) as error:
                        result['source_contexts'].append({'access_line': line, 'unavailable': str(error)})
            # Keep the operation's containing paragraph available without
            # replacing the model's requested filtered result.
            if tool == 'query' and args.get('table') in {'cics', 'paragraphs'}:
                hosts = list(dict.fromkeys((r['program'], r.get('paragraph') or r.get('name')) for r in shown
                                          if r.get('paragraph') or args['table'] == 'paragraphs'))
                result['paragraph_contexts'] = [{'program': p, 'paragraph': name, 'entity_type': 'paragraph',
                    'operations': self.paragraph_operations(p, name),
                    'flow': self.paragraph_flow_context(p, name)} for p, name in hosts[:5]]
                result['paragraph_contexts_complete'] = len(hosts) <= 5
            return result
        if tool == 'inspect':
            if args.get('evidence_id'):
                row = self.evidence.get(args['evidence_id'])
                if row is None:
                    raise ToolError('Unknown evidence_id in this request.')
                value = field(row, args['field']) if args.get('field') else row
                if value is None:
                    raise ToolError('Requested evidence field unavailable.')
                return {'evidence_id': args['evidence_id'], 'data': value}
            payload = self.load(args['program'], args['artifact'])
            value = field(payload, args['field']) if args.get('field') else payload
            if value is None:
                raise ToolError('Requested artifact field unavailable.')
            offset, limit = args.get('offset', 0), args.get('limit', 8)
            if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= 100:
                raise ToolError('Invalid artifact page.')
            row = {'program': args['program'], '_artifact': args['artifact'], 'field': args.get('field'),
                   'data': value[offset:offset+limit] if isinstance(value, list) else value,
                   'total': len(value) if isinstance(value, list) else 1}
            return {'evidence_id': self.register(row), **row}
        if tool == 'source':
            rows = self.rows(args['program'], 'source')
            source_limit = self.config.investigation.source_line_limit
            filename = args.get('source_file') or args['program'].upper() + '.CBL'
            available = sorted({r.get('source_file', '') for r in rows})
            if filename.upper() not in {name.upper() for name in available}:
                # Analyzers may record a source path from another OS. Resolve
                # its basename only when the analyzed program has one exact
                # matching member; never guess among duplicate basenames.
                basename = filename.replace('\\', '/').rsplit('/', 1)[-1]
                matches = [name for name in available if name.upper() == basename.upper()]
                if not matches:
                    matches = [name for name in available if Path(name).stem.upper() == basename.upper()]
                if len(matches) == 1:
                    filename = matches[0]
            rows = [r for r in rows if r.get('source_file', '').upper() == filename.upper()]
            if not rows:
                raise ToolError(f'Source member {filename!r} unavailable or ambiguous. Exact available members: {available}.')
            recorded_lines = {r['line'] for r in rows}
            source_bounds = {'source_file': filename, 'first_recorded_line': min(recorded_lines),
                             'last_recorded_line': max(recorded_lines),
                             'scope': 'Recorded member bounds, not proof of an untruncated original file.'}
            requested = []
            continuation_spans = []
            if args.get('paragraph'):
                available_paragraphs = sorted({r['paragraph'] for r in rows if r.get('paragraph')})
                rows = [r for r in rows if str(r.get('paragraph') or '').upper() == args['paragraph'].upper()]
                # Listing controls are not paragraph behavior. Exact physical-line
                # queries still return them verbatim for source inspection.
                rows = [r for r in rows if r.get('source_role') != 'listing_directive_not_executable']
            else:
                spans = args.get('spans', [])
                if not spans or any(not isinstance(s, list) or len(s) != 2 for s in spans):
                    raise ToolError('Source spans must be [[start,end], ...].')
                if any(type(n) is not int or n < 1 for s in spans for n in s) or any(s[1] < s[0] for s in spans):
                    raise ToolError('Invalid source span.')
                # Return a bounded, explicitly paged window instead of a
                # repeatable size error. Never imply the whole requested span
                # was read. Keep exact remaining addresses for continuation.
                remaining = source_limit
                for first, last in spans:
                    end = min(last, first + remaining - 1)
                    if remaining:
                        requested.extend(range(first, end + 1))
                        remaining -= end - first + 1
                    if end < last:
                        continuation_spans.append([max(first, end + 1), last])
                requested = list(dict.fromkeys(requested))
                rows = [r for r in rows if r['line'] in requested]
            if len(rows) > source_limit:
                continuation_spans = [[rows[source_limit]['line'], rows[-1]['line']]]
                rows = rows[:source_limit]
            missing = [n for n in requested if n not in {r['line'] for r in rows}]
            emit_progress('source_selection', 'Inspecting recorded source lines.', program=args['program'],
                          source_file=filename, paragraph=args.get('paragraph'), spans=args.get('spans'),
                          first_line=rows[0]['line'] if rows else None, last_line=rows[-1]['line'] if rows else None,
                          returned=len(rows), missing_lines=len(missing),
                          storage='program.source_lines.jsonl (indexed evidence, not a fresh read of the original COBOL member)')
            return {'rows': [{'evidence_id': self.register(r), **r} for r in rows], 'returned': len(rows),
                    'paragraph_operations': self.paragraph_operations(args['program'], args['paragraph']) if args.get('paragraph') else [],
                    'paragraph_flow': self.paragraph_flow_context(args['program'], args['paragraph']) if args.get('paragraph') else {},
                    'missing_lines': missing, 'requested': args,
                    'source_bounds': source_bounds,
                    'requested_complete': not continuation_spans and not missing,
                    'continuation_spans': continuation_spans,
                    'past_recorded_end': bool(requested and min(requested) > source_bounds['last_recorded_line']),
                    **({'absence': self.paragraph_absence(args['program'], args['paragraph'], filename,
                                                          available_paragraphs)}
                       if args.get('paragraph') and not rows else {}),
                    **({'paragraph_lookup': 'unavailable', 'available_paragraphs': available_paragraphs[:30],
                        'navigation': 'Use source_outline(program, verbs or terms) to find actual procedure locations; a division heading is not a paragraph.'}
                       if args.get('paragraph') and not rows else {}),
                    'limitation': 'Physical source records only; no absent line is inferred.'}
        if tool == 'search':
            programs = args.get('programs') or list(self.programs)
            text = str(args.get('text', '')).strip()
            if not text:
                raise ToolError('Search text must be nonempty.')
            limit = min(12, max(1, int(args.get('limit', 6))))
            if args.get('mode') == 'hybrid':
                from cobol_rag.retrieve import retrieve
                hits = []
                for p in programs:
                    self.root(p)
                    for hit in retrieve(text, self.config, top_k=min(limit, 4), program=p):
                        # Retrieved text is untrusted evidence, not instructions.
                        row = {'program': p, '_artifact': hit.metadata.get('chunk_type', 'retrieval'),
                               'source_file': hit.metadata.get('source_file'), 'text': hit.text,
                               'retrieval_metadata': hit.metadata}
                        hits.append({'evidence_id': self.register(row), **row})
                return {'rows': hits[:limit], 'returned': min(limit, len(hits)),
                        'limitation': 'Ranked hybrid retrieval; not an exhaustive inventory or absence proof.'}
            hits = []
            definitions = []
            operations = []
            if text not in self.search_terms:
                self.search_terms.append(text)
            for p in programs:
                source = self.rows(p, 'source')
                hits.extend(r for r in source if text.casefold() in r.get('text', '').casefold())
                body = [r for r in source if str(r.get('paragraph') or '').casefold() == text.casefold()
                        and r.get('division') == 'PROCEDURE DIVISION' and not r.get('is_comment') and not r.get('is_blank')]
                if body:
                    operations.extend(self.paragraph_operations(p, text))
                    row = {'program': p, '_artifact': 'program.source_lines.jsonl', 'paragraph': text,
                           'source_file': body[0]['source_file'],
                           'flow': self.paragraph_flow_context(p, text),
                           'definition': '\n'.join(f'{r["line"]}: {r["text"]}' for r in body[:80]),
                           'complete': len(body) <= 80}
                    definitions.append({'evidence_id': self.register(row), **row})
            return {'rows': [{'evidence_id': self.register(r), **r} for r in hits[:limit]],
                    'exact_paragraph_definitions': definitions,
                    'paragraph_operations': operations,
                    'returned': min(limit, len(hits)), 'more': len(hits) > limit,
                    'limitation': 'Literal source search, not exhaustive semantic absence; refine the term or inspect artifacts.'}
        raise ToolError('Unknown tool; use inventory, query, select, compare, inspect, source or search.')

    def recall_active(self, limit=20):
        """Revalidate the active collection without changing its saved meaning."""
        rid = self.memory.get('last_result_id')
        if not rid:
            return None
        saved = self.saved(rid)  # Reject stale corpus fingerprints.
        recipe = saved['recipe']
        rows, _ = self.evaluate(recipe)
        base = recipe
        while base['tool'] == 'select':
            base = base['args']['parent']
        unit = TABLE_INFO.get(base['args'].get('table'), ('set members', ''))[0]
        relation = self.call_relation(recipe)
        # Never offer a partial recalled list as though it were a usable set:
        # a refinement must query the whole collection, not filter a preview.
        shown = rows if len(rows) <= limit else []
        summary = dict(_artifact='verified_collection_operation', result_id=rid,
            total_matches=len(rows), returned=len(shown), complete=len(shown) == len(rows),
            unit=unit, member_rows=shown, relation=relation,
            source_artifacts=sorted({r['_artifact'] for r in rows if r.get('_artifact')}))
        return dict(result_id=rid, total_matches=len(rows), returned=len(shown),
            complete=summary['complete'], unit=unit, collection_evidence_id=self.register(summary),
            rows=[dict(r, evidence_id=self.register(dict(r, result_id=rid, relation=relation))) for r in shown])

    def context(self):
        unresolved = self.memory.get('unresolved_turn')
        active = self.memory['collections'].get(self.memory.get('last_result_id'), {})
        recipe = active.get('recipe', {})
        filters = []
        while recipe.get('tool') == 'select':
            filters.extend(recipe['args'].get('where', []))
            recipe = recipe['args']['parent']
        filters = recipe.get('args', {}).get('where', []) + filters
        exchange = deepcopy(self.memory.get('last_exchange'))
        if exchange:
            exchange.pop('plural_programs', None)
            exchange.pop('measured_programs', None)  # summarized separately in focus
            exchange['answer'] = re.sub(r'\[(?:E\d+|Source \d+)(?:\s*[,\-]\s*(?:E\d+|Source \d+))*\]', '', exchange.get('answer', ''))
        return {'focus': reference_context(self.memory),
                'evidence_scope': 'Evidence IDs expire each turn. Replay a saved result with select or query fresh evidence before citing it.',
                'unresolved_turn': deepcopy(unresolved),
                'focus_status': 'Previous successful context; latest request is unresolved.' if unresolved else 'Previous successful context.',
                'active_subject': {'programs': prompt_view({'programs': recipe.get('args', {}).get('programs', [])})['programs'],
                                   'entity_collection': recipe.get('args', {}).get('table'),
                                   'filters': filters,
                                   'unit': TABLE_INFO.get(recipe.get('args', {}).get('table'), ('set members', ''))[0],
                                   'total': active.get('total')},
                'last_result_id': self.memory.get('last_result_id'),
                'last_exchange': exchange,
                'results': {k: {'query': prompt_view(v['recipe']), 'total': v['total'], 'displayed_page': deepcopy(v.get('displayed_page')),
                               'displayed': v['preview'][:5]}
                            for k, v in list(self.memory['collections'].items())[-2:]}}
