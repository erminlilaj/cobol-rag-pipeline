"""Render exact collection facts after the executor has applied scope and filters."""

import re

from cobol_rag.investigation_protocol import TABLE_INFO
from cobol_rag.investigation_tools import (METRIC_DEFINITIONS, ToolError, digest, field, normalize_order,
                                           same_order)


NAMED_TABLES = {'copybooks', 'variables', 'paragraphs', 'files', 'graph_nodes', 'artifacts'}


def collection_scope(recipe):
    """Return the leaf tables and program scopes of the executed operation."""
    tool, args = recipe['tool'], recipe['args']
    if tool == 'select':
        return collection_scope(args['parent'])
    if tool == 'compare':
        left_tables, left_programs = collection_scope(args['left'])
        right_tables, right_programs = collection_scope(args['right'])
        return left_tables | right_tables, left_programs | right_programs
    return {args.get('table', tool)}, {program.upper() for program in args.get('programs', [])}


def supports_record_count(recipe):
    """Owner filters still leave one metrics record per program, never a measurement."""
    args = recipe.get('args', {})
    if recipe.get('tool') == 'select':
        return supports_record_count(args['parent'])
    return args.get('table') != 'metrics' or any(
        predicate.get('field') in METRIC_DEFINITIONS for predicate in args.get('where', []))


def exact_collections(request, tools, named_programs):
    """Yield reviewable candidates, never infer missing rows or choose among recipes."""
    if not request or request.get('scope') != 'corpus' or request.get('output') not in {'count', 'list'}:
        return []
    if request.get('measure'):
        return []
    if any(request.get(key) for key in ('call_relation', 'call_relations', 'jcl_detail', 'job_inventory')):
        return []
    output = request['output']
    semantics = request.get('collection_semantics')
    if semantics in {'narrative', 'sections'} or (output == 'list' and semantics not in {'inventory', 'set_comparison'}):
        return []
    candidates = {}
    for eid, row in tools.evidence.items():
        if row.get('_artifact') != 'verified_collection_operation':
            continue
        if row.get('relation') and not (semantics == 'set_comparison' and row['recipe']['tool'] == 'compare'
                                        and row['recipe']['args'].get('field') == 'name'):
            continue
        if row.get('unresolved_sites'):
            # A partial comparison needs a qualified answer and full review.
            continue
        rid = row['result_id']
        if rid not in tools.memory['collections']:
            continue
        recipe = row['recipe']
        tables, owners = collection_scope(recipe)
        if len(tables) != 1 or (named_programs and named_programs != owners):
            continue
        table = next(iter(tables))
        is_comparison = recipe['tool'] == 'compare'
        if (semantics == 'set_comparison') != is_comparison:
            continue
        unit = ('distinct ' + TABLE_INFO.get(table, (row['unit'],))[0]) if is_comparison else row['unit']
        if table == 'calls' and is_comparison:
            unit = 'distinct call targets'
        if output == 'count':
            # A metrics row describes one program. Only filtered program counts
            # can use the number of matching rows as the requested quantity.
            if not supports_record_count(recipe):
                continue
            if request.get('offset', 0) or request.get('limit') is not None or request.get('analysis_checks'):
                continue
        elif not _renderable_list(request, row, table):
            continue
        identity = (digest(recipe), row['total_matches']) if output == 'count' else rid
        candidates[identity] = (eid, row, table, owners, unit)
    return list(candidates.values())


def _renderable_list(request, row, table):
    total, offset, returned = row['total_matches'], row['offset'], row['returned']
    if offset != request.get('offset', 0):
        return False
    limit = request.get('limit')
    expected = max(0, total - offset)
    if limit is not None:
        expected = min(limit, expected)
    if returned != expected or returned > 60:
        return False
    if total == 0 and table in {'jcl_steps', 'jcl_jobs'}:
        return bool(row.get('jcl_coverage'))
    compared_calls = table == 'calls' and row['recipe']['tool'] == 'compare'
    if (not compared_calls and table not in NAMED_TABLES | {'inventory'}) or request.get('analysis_checks'):
        return False
    if row['recipe']['tool'] == 'compare' and row['recipe']['args'].get('field', 'name') != 'name':
        return False
    names = [member.get('name') for member in row['member_rows']]
    return len(names) == returned and all(isinstance(name, str) and name for name in names)


def operation_is_shared_across_corpus(recipe):
    if recipe['tool'] != 'compare' or recipe['args']['operation'] != 'intersection':
        return False
    right = recipe['args']['right']
    _, owners = collection_scope(recipe['args']['left'])
    return (right['tool'] == 'query' and not right['args'].get('programs')
            and any(f['field'] == 'program' and f['op'] == 'neq' and owners == {f['value']}
                    for f in right['args'].get('where', [])))


def render_collection(selection, output, *, count_only=False):
    """Render the given executor result while preserving its unit and provenance."""
    eid, row, table, owners, unit = selection
    total = row['total_matches']
    programs = ', '.join(sorted(owners)) if len(owners) <= 6 else f'{len(owners)} analyzed programs'
    scope = f' for {programs}' if programs else ''
    if output == 'count':
        if count_only:
            return str(total)
        quantity = f'{total} ({unit})' if total == 1 else f'{total} {unit}'
        return f'The verified count{scope} is {quantity}. [{eid}]'
    if not row['member_rows']:
        if total:
            return f'No members on the requested page{scope}. There are {total} matching {unit}. [{eid}]'
        noun = 'recorded JCL job steps' if table == 'jcl_steps' else 'linked JCL jobs' if table == 'jcl_jobs' else unit
        answer = f'No {noun} matched the requested scope{scope}. [{eid}]'
        for note in (row.get('filter_diagnostics') or {}).get('unmatched_filters', []):
            answer += (f" The {note['field']} value {note['value']!r} matched no row exactly; "
                       f"similar recorded values: {', '.join(note['similar_values'])}.")
        for coverage in row.get('jcl_coverage', []):
            program, known, linked = coverage['program'], coverage.get('known_jobs'), coverage.get('linked_steps')
            if known is None:
                answer += f' The analyzed JCL library coverage for {program} is unknown.'
            elif known == 0:
                answer += ' The analyzed JCL library contains no recorded jobs.'
            else:
                answer += f' The analyzed JCL library has {known} known jobs.'
            if linked is not None:
                noun = 'step' if linked == 1 else 'steps'
                answer += f' The corpus records {linked} linked {noun} for {program} before any query filters.'
        return answer
    recipe = row['recipe']
    members = []
    for member in row['member_rows']:
        provenance = []
        for source in member.get('members', [member]):
            origin = source.get('source_file') or source.get('program')
            if not origin:
                continue
            line = source.get('line_start') or source.get('line')
            locator = f'{origin}:{line}' if line else origin
            if source.get('source_file') and source.get('program') and source['program'] != origin:
                locator = f'{source["program"]} ({locator})'
            provenance.append(locator)
        if operation_is_shared_across_corpus(recipe) and len(set(provenance)) > 4:
            examples = list(dict.fromkeys(provenance))[:4]
            provenance = examples + ['additional sites in evidence']
        sources = f' · {", ".join(dict.fromkeys(provenance))}' if provenance else ''
        members.append(f'- {member["name"]}{sources}')
    operation = recipe['args'].get('operation') if recipe['tool'] == 'compare' else None
    if operation == 'difference':
        _, left_owners = collection_scope(recipe['args']['left'])
        title = f'{unit.capitalize()} exclusive to {", ".join(sorted(left_owners))}' if left_owners else f'Set difference{scope}'
    else:
        label = {'intersection': 'Shared', 'union': 'Combined'}.get(operation, 'Verified')
        title = f'{label} {unit}{scope}'
    if operation_is_shared_across_corpus(recipe):
        title = f'{unit.capitalize()}{scope} also recorded in other programs'
    return f'{title} [{eid}]\n\n' + '\n'.join(members)


# --- Structured answers the system writes itself (14 Dec) -------------------------------
# A ranking was retyped out of order and a comparison left out copybooks; each mistake
# then cost a check, a review and a repair. When the executed results already hold the
# whole answer, the system writes it from them. Anything incomplete returns None and the
# model answers as before.

COMPARED_TABLE_WORDS = {
    'calls': re.compile(r'\bcalls\b|\bcallees?\b|\bcalled\s+programs?\b', re.I),
    'copybooks': re.compile(r'\bcopy\s?-?books?\b', re.I),
    'variables': re.compile(r'\bvariables?\b|\bdata\s+items?\b', re.I),
    'paragraphs': re.compile(r'\bparagraphs?\b', re.I),
}
SECTION_TITLES = {'calls': 'Calls (called programs)', 'copybooks': 'Copybooks', 'variables': 'Variables',
                  'paragraphs': 'Paragraphs'}
MAX_STRUCTURED_MEMBERS = 100
# A full comparison (shared, only in A, only in B) is written only when the question asks
# to compare or for exclusive members; "which appear in both" asks for the shared set only.
FULL_COMPARISON_WORDS = re.compile(r'\bcompar(?:e|es|ed|ing|ison)\b|\bexclusive\b|\bdifferences?\b|'
                                   r'\bdiffer\b|\bonly\s+in\b|\bunique\s+to\b|\bversus\b|\bvs\.?\b', re.I)


def compared_table(recipe):
    """Base table of a comparison recipe (through nested compares and selects)."""
    while recipe.get('tool') in {'compare', 'select'}:
        args = recipe.get('args', {})
        recipe = args.get('left') if recipe.get('tool') == 'compare' else args.get('parent')
        recipe = recipe or {}
    return recipe.get('args', {}).get('table')


def _collections(tools):
    for eid, row in tools.evidence.items():
        if (row.get('_artifact') == 'verified_collection_operation' and not row.get('relation')
                and row.get('result_id') in tools.memory.get('collections', {})):
            yield eid, row


def _complete_page(row, request):
    total, offset, returned = row['total_matches'], row['offset'], row['returned']
    if offset != request.get('offset', 0):
        return False
    limit = request.get('limit')
    expected = max(0, total - offset)
    if limit is not None:
        expected = min(limit, expected)
    return returned == expected and returned <= MAX_STRUCTURED_MEMBERS


def ranking_requested(request):
    """A corpus list ordered by something other than the name."""
    if not request or request.get('scope') != 'corpus' or request.get('output') != 'list':
        return False
    order = normalize_order(request.get('order_by'))
    return isinstance(order, str) and order.lstrip('-').lower() not in {'', 'name'}


def ranking_selection(request, tools, named_programs, reviewed=()):
    """The one executed result sorted as requested on a measured field, with every value.
    Results already reviewed (delivered or rejected) are left out, so a rejected one never
    blocks a later, correct result."""
    if not ranking_requested(request):
        return None
    requested = normalize_order(request.get('order_by'))
    found = {}
    for eid, row in _collections(tools):
        if ('ranking', row['result_id']) in reviewed:
            continue
        recipe = row['recipe']
        executed = recipe['args'].get('order_by')
        if not isinstance(executed, str) or not same_order(executed, requested):
            continue
        key = executed.lstrip('-')
        members = row['member_rows']
        if not members or any(field(m, key) is None for m in members) or not _complete_page(row, request):
            continue
        tables, owners = collection_scope(recipe)
        if len(tables) != 1 or (named_programs and not named_programs <= owners):
            continue
        found[digest(recipe)] = (eid, row, next(iter(tables)), owners, executed)
    return next(iter(found.values())) if len(found) == 1 else None


def programs_named(tools, text):
    """Analyzed programs named in a text, in the order they appear."""
    upper = str(text or '').upper()
    tokens = {t.rstrip('.') for t in re.findall(r'[A-Z0-9_$.-]+', upper)}
    tokens |= {t.split('.')[0] for t in tokens if '.' in t}       # PROGX.CBL names PROGX
    named = [p for p in tools.programs if p in tokens]
    return sorted(named, key=lambda p: upper.find(p))


SOURCE_FILE = re.compile(r'\b[A-Z0-9$#@_-]+\.(?:CBL|COB|CPY|CBX|PCO|JCL)\b', re.I)


# "Which of them has the fewest lines?" ranks the previous answer's programs (16 Dec:
# it ranked the whole corpus). English and Italian back-references.
BACK_REFERENCE = re.compile(r'\b(them|those|these|quell[ie]|quest[ie]|loro)\b', re.I)


def previous_result(tools):
    # A missing prior handle must not silently become the current turn's query.
    return getattr(tools, 'previous_result_id', (tools.memory or {}).get('last_result_id'))


def measured_programs(tools):
    return ((tools.memory or {}).get('last_exchange') or {}).get('measured_programs')


def previous_programs(tools):
    """Analyzed programs of the conversation's last result, or None when there is none."""
    rid = previous_result(tools)
    if not rid:
        names = measured_programs(tools)
        if names and set(names) <= set(tools.programs):
            tools.used_previous = len(names)
            return list(names)
        return None
    try:
        saved = tools.saved(rid)
        rows, _ = tools.evaluate(saved['recipe'])
        # A count has no visible members. Replay its full filtered recipe.
        # An empty page, however, must never expand to the full collection.
        page = saved.get('displayed_page')
        count_only = saved.get('count_only') or (page is not None and page.get('limit') == 0)
        if 'displayed_ids' in saved and not count_only:
            by_id = {row['_row_id']: row for row in rows}
            rows = [by_id[i] for i in saved['displayed_ids']]
    except (ToolError, OSError, ValueError, KeyError):
        return None
    known = set(tools.programs)
    found = []
    for row in rows:
        for value in (row.get('program'), row.get('name')):
            name = str(value or '').upper()
            if name in known and name not in found:
                found.append(name)
                break
    if found:
        tools.used_previous = len(found)   # shown to the user as what "them" meant
    return found or None


def ranking_programs(request, question, tools):
    """Programs to rank: those the resolved request names (two or more), the previous
    result's programs for a back-reference, or the whole corpus for an explicit top N.
    Otherwise the model chooses."""
    named = programs_named(tools, ' '.join(t for t in (request.get('resolved_question'), question) if t))
    if len(named) >= 2:
        if ((previous_result(tools) or measured_programs(tools)) and BACK_REFERENCE.search(question or '')
                and not programs_named(tools, question)):
            previous = previous_programs(tools)
            if not previous or set(previous) != set(named):
                return None
        return named
    text = ' '.join(t for t in (request.get('resolved_question'), question) if t)
    if not named and BACK_REFERENCE.search(str(question or '')):
        return previous_programs(tools)   # None: no previous list, so never the corpus
    # "Rank those 10" names a list, not the corpus: only a question that names no
    # program or file is a corpus-wide top N.
    if (not named and not SOURCE_FILE.search(text) and isinstance(request.get('limit'), int)
            and 0 < request['limit'] <= MAX_STRUCTURED_MEMBERS):
        return list(tools.programs)
    return None


def run_ranking(request, programs, tools, trace):
    """Execute the sorted metrics query the ranking needs; errors are left to the model."""
    limit = request.get('limit') if isinstance(request.get('limit'), int) else MAX_STRUCTURED_MEMBERS
    args = dict(programs=list(programs), table='metrics', order_by=normalize_order(request['order_by']),
                offset=request.get('offset', 0) or 0, limit=min(limit, MAX_STRUCTURED_MEMBERS))
    shown = {**args, 'programs': len(args['programs'])}
    try:
        result = tools.execute('query', dict(args))
    except (ToolError, OSError, ValueError) as error:
        trace.append({'tool': 'query', 'status': 'error', 'args': shown, 'error': str(error)[:300],
                      'by': 'structured_answer'})
        return False
    trace.append({'tool': 'query', 'status': 'ok', 'args': shown, 'returned': result['returned'],
                  'result_id': result['result_id'], 'by': 'structured_answer'})
    return True


def render_ranking(selection):
    eid, row, table, owners, executed = selection
    key, descending = executed.lstrip('-'), executed.startswith('-')
    unit = METRIC_DEFINITIONS.get(key, (key.replace('_', ' '),))[0]
    lines = []
    for position, member in enumerate(row['member_rows'], start=row['offset'] + 1):
        name = member.get('name') or member.get('program') or '?'
        value = field(member, key)
        shown = f'{value:,}' if isinstance(value, int) and not isinstance(value, bool) else str(value)
        owner = member.get('program')
        where = f' ({owner})' if member.get('name') and owner and owner != name else ''
        lines.append(f'{position}. {name}{where} — {shown} {unit}')
    order = 'highest first' if descending else 'lowest first'
    total, returned = row['total_matches'], row['returned']
    scope = f'Top {returned} of {total}' if returned < total else f'All {total}'
    return f'{scope}, ranked by {unit}, {order} [{eid}]\n\n' + '\n'.join(lines)


def _program_order(named_programs, text):
    upper = text.upper()
    return sorted(named_programs, key=lambda p: (upper.find(p) if upper.find(p) >= 0 else len(upper) + 1, p))


def _existing_compare(tools, table, operation, left, right):
    for eid, row in _collections(tools):
        recipe = row['recipe']
        args = recipe.get('args', {})
        if (recipe.get('tool') != 'compare' or args.get('operation') != operation
                or args.get('field', 'name') != 'name' or compared_table(recipe) != table):
            continue
        sides = (collection_scope(args['left'])[1], collection_scope(args['right'])[1])
        wanted = [({left}, {right})] + ([({right}, {left})] if operation == 'intersection' else [])
        if sides in wanted and row['offset'] == 0 and row['returned'] == row['total_matches']:
            return eid, row
    return None


def _run_compare(tools, table, operation, left, right, trace):
    args = dict(table=table, left_value=left, right_value=right, operation=operation, limit=MAX_STRUCTURED_MEMBERS)
    try:
        result = tools.execute('compare_programs', dict(args))
    except (ToolError, OSError, ValueError) as error:
        trace.append({'tool': 'compare_programs', 'status': 'error', 'args': args, 'error': str(error)[:300],
                      'by': 'structured_answer'})
        return None
    trace.append({'tool': 'compare_programs', 'status': 'ok', 'args': args, 'returned': result['returned'],
                  'result_id': result['result_id'], 'by': 'structured_answer'})
    row = tools.evidence[result['collection_evidence_id']]
    if row['returned'] != row['total_matches']:
        return None
    return result['collection_evidence_id'], row


def comparison_plan(request, question, named_programs):
    """(left, right, tables) for a two-program set comparison that names its tables, else None."""
    if (not request or request.get('scope') != 'corpus' or request.get('output') != 'list'
            or request.get('collection_semantics') != 'set_comparison' or len(named_programs) != 2):
        return None
    text = ' '.join(t for t in (request.get('resolved_question'), question) if t)
    if not FULL_COMPARISON_WORDS.search(text):
        return None
    tables = [t for t, pattern in COMPARED_TABLE_WORDS.items() if pattern.search(text)]
    if not tables:
        return None
    left, right = _program_order(named_programs, text)
    return left, right, tables


def comparison_sections(plan, tools, trace):
    left, right, tables = plan
    sections = []
    for table in tables:
        parts = []
        for operation, a, b, label in (('intersection', left, right, 'Shared'),
                                       ('difference', left, right, f'Only in {left}'),
                                       ('difference', right, left, f'Only in {right}')):
            found = _existing_compare(tools, table, operation, a, b) or _run_compare(tools, table, operation, a, b, trace)
            if found is None or found[1].get('unresolved_sites'):
                return None
            parts.append((label, *found))
        sections.append((table, parts))
    return sections


def render_comparison(plan, sections):
    left, right, _ = plan
    blocks = [f'Comparison of {left} and {right}']
    for table, parts in sections:
        lines = [SECTION_TITLES.get(table, table.capitalize())]
        for label, eid, row in parts:
            names = [str(m.get('name')) for m in row['member_rows']]
            lines.append(f'- {label} ({len(names)}): {", ".join(names) if names else "none"} [{eid}]')
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)


def structured_answer(question, request, tools, named_programs, trace, reviewed):
    """(key, candidate, execution) when the system can write the whole answer, else None."""
    selection = ranking_selection(request, tools, named_programs, reviewed)
    if selection is None and ranking_requested(request):
        # Step 4: a ranking by a measured value needs no exploration; run the sorted query.
        programs = ranking_programs(request, question, tools)
        attempt = ('ranking_run', normalize_order(request['order_by']), tuple(programs or ()))
        if programs and attempt not in reviewed:
            reviewed.add(attempt)
            if run_ranking(request, programs, tools, trace):
                selection = ranking_selection(request, tools, set(programs) if len(programs) < len(tools.programs)
                                              else named_programs, reviewed)
    if selection is not None:
        eid, row, table, owners, executed = selection
        key = ('ranking', row['result_id'])
        if key in reviewed:
            return None
        candidate = {'action': 'final', 'mode': 'technical', 'status': 'complete', 'result_id': row['result_id'],
                     'collection_output': 'list', 'evidence_ids': [eid], 'answer': render_ranking(selection)}
        execution = {'recipe': row['recipe'], 'table': table, 'programs': sorted(owners), 'order_by': executed,
                     'exact_matching_records': row['total_matches'], 'offset': row['offset'],
                     'returned': row['returned']}
        return key, candidate, execution
    full = full_list(question, request, tools, trace, reviewed)
    if full is not None:
        return full
    plan = comparison_plan(request, question, named_programs)
    if plan is None:
        return None
    key = ('comparison', plan[0], plan[1], tuple(plan[2]))
    if key in reviewed:
        return None
    sections = comparison_sections(plan, tools, trace)
    if sections is None:
        return None
    ids = [eid for _, parts in sections for _, eid, _ in parts]
    candidate = {'action': 'final', 'mode': 'technical', 'status': 'complete', 'collection_output': 'list',
                 'evidence_ids': ids, 'answer': render_comparison(plan, sections)}
    execution = {'comparison': [{'table': table, 'set': label, 'evidence_id': eid,
                                 'exact_matching_records': row['total_matches']}
                                for table, parts in sections for label, eid, row in parts],
                 'programs': [plan[0], plan[1]]}
    return key, candidate, execution


# --- Whole lists the model fetched one page of (16 Dec) ----------------------------------
# "List all programs" (1,062): the model fetched 25, the checks asked for a labelled partial
# page and the reviewer rejected any partial page, so the question failed after 11 calls.
# Writing 1,062 names would take the model about a minute; the system writes them at once.

ALL_WORDS = re.compile(r'\b(all|every|entire|complete|full|whole|tutt[ie]|ogni|intera|completa|elenco completo)\b', re.I)
FULL_LIST_LIMIT = 2000


def full_list(question, request, tools, trace, reviewed):
    """(key, candidate, execution) for the whole of a set whose first page was fetched, else None."""
    if (not request or request.get('output') != 'list' or request.get('limit') is not None
            or request.get('offset') or request.get('analysis_checks')
            or request.get('collection_semantics') in {'narrative', 'sections', 'set_comparison'}
            or not ALL_WORDS.search(str(question or ''))):
        return None
    pages = {}
    for row in tools.evidence.values():
        if row.get('_artifact') != 'verified_collection_operation' or row.get('relation'):
            continue
        recipe = row.get('recipe') or {}
        tables, _ = collection_scope(recipe)
        if recipe.get('tool') in {'inventory', 'query'} and len(tables) == 1 and (
                next(iter(tables)) in NAMED_TABLES | {'inventory'}):
            pages.setdefault(digest(recipe), row)
    if len(pages) != 1:
        return None
    page = next(iter(pages.values()))
    total = page['total_matches']
    key = ('full_list', digest(page['recipe']))
    if key in reviewed or page['offset'] or page['returned'] >= total or not 0 < total <= FULL_LIST_LIMIT:
        return None
    reviewed.add(key)
    try:
        result = tools.full_collection(page['result_id'])
    except (ToolError, OSError, ValueError) as error:
        trace.append({'status': 'full_list_failed', 'error': str(error)[:200]})
        return None
    eid = result['collection_evidence_id']
    row = tools.evidence[eid]
    tables, owners = collection_scope(row['recipe'])
    names = [str(member.get('name')) for member in row['member_rows'] if member.get('name')]
    if len(names) != total:
        return None
    trace.append({'tool': row['recipe']['tool'], 'status': 'ok', 'returned': total, 'by': 'structured_answer',
                  'args': {'limit': total}})
    unit = row.get('unit') or 'members'
    answer = f'All {total} {unit} [{eid}]:\n\n' + ', '.join(names)
    candidate = {'action': 'final', 'mode': 'technical', 'status': 'complete', 'result_id': row['result_id'],
                 'collection_output': 'list', 'evidence_ids': [eid], 'answer': answer}
    execution = {'recipe': row['recipe'], 'unit': unit, 'table': next(iter(tables)), 'programs': sorted(owners),
                 'exact_matching_records': total, 'offset': 0, 'returned': total}
    return ('full_list', row['result_id']), candidate, execution


def measurement_answer(question, request, tools, reviewed, count_only):
    """Compute one typed measurement. Missing input makes the entire result unavailable."""
    if not request or request.get('scope') != 'corpus' or request.get('output') != 'count':
        return None
    measure = request.get('measure')
    operation = request.get('aggregation')
    if not measure or operation not in {'value', 'sum', 'maximum', 'minimum'}:
        return None
    if request.get('analysis_checks') or request.get('limit') or request.get('offset'):
        return None
    scope = request.get('measurement_scope')
    programs = programs_named(tools, request['resolved_question'])
    if BACK_REFERENCE.search(question or '') and not programs_named(tools, question):
        previous = previous_programs(tools)
        if scope != 'named':
            return None
        if previous_result(tools) or measured_programs(tools):
            if not previous or (programs and set(programs) != set(previous)):
                return None
            programs = previous
    if scope == 'whole_corpus' and not programs and not programs_named(tools, question):
        programs = list(tools.programs)
    elif scope != 'named' or not set(programs_named(tools, question)).issubset(programs):
        return None
    if not programs or (operation == 'value' and len(programs) != 1):
        return None
    if operation in {'maximum', 'minimum'} and len(programs) < 2:
        return None
    key = ('measurement', measure, operation, tuple(programs))
    if key in reviewed:
        return None
    reviewed.add(key)
    values = {}
    try:
        if measure in METRIC_DEFINITIONS:
            unit, source = METRIC_DEFINITIONS[measure]
            for program in programs:
                rows = tools.rows(program, 'metrics')
                if len(rows) != 1 or type(rows[0].get(measure)) is not int:
                    return None
                values[program] = rows[0][measure]
        elif measure in {'CALL', 'CICSLINK', 'CICSXCTL'}:
            source = 'architecture.call_parameters.json'
            unit = {'CALL': 'COBOL CALL', 'CICSLINK': 'CICS LINK', 'CICSXCTL': 'CICS XCTL'}[measure] + ' sites'
            for program in programs:
                rows = tools.rows(program, 'calls')
                if any(not row.get('call_type') for row in rows):
                    return None
                sites = [(row.get('source_file'), row.get('line_start')) for row in rows
                         if row['call_type'] == measure]
                if any(line is None for _, line in sites) or len(set(sites)) != len(sites):
                    return None
                values[program] = len(sites)
        else:
            return None
    except (ToolError, OSError, ValueError, KeyError):
        return None
    if operation in {'maximum', 'minimum'}:
        value = (max if operation == 'maximum' else min)(values.values())
        if sum(count == value for count in values.values()) > MAX_STRUCTURED_MEMBERS:
            return None
    else:
        value = sum(values.values())
    execution = dict(measure=measure, aggregation=operation, unit=unit, scope=scope,
                     program_count=len(programs), value=value, source_artifact=source)
    if scope == 'named':
        execution['programs'] = programs
    record = dict(execution, _artifact='verified_measurement', source_artifacts=[source], values=values)
    eid = tools.register(record)
    answer = render_measurement(record, eid, count_only)
    candidate = dict(action='final', mode='technical', status='complete', collection_output='count',
                     evidence_ids=[eid], answer=answer)
    return key, candidate, execution


def render_measurement(record, eid, count_only):
    value = record['value']
    if count_only:
        return str(value)
    values = record['values']
    operation = record['aggregation']
    if operation in {'maximum', 'minimum'}:
        winners = [name for name, count in values.items() if count == value]
        label = f"{operation.capitalize()} across {len(values)} analyzed programs — {', '.join(winners)}"
    else:
        owners = ', '.join(values) if record['scope'] == 'named' else f'all {len(values)} analyzed programs'
        label = owners if operation == 'value' else f'Total for {owners}'
    return f"{label} — {value:,} {record['unit']}. [{eid}]"


_STOP_REASONS = {
    'stopped_deadline': 'The investigation reached its time limit.',
    'stopped_context_limit': 'The evidence packet exceeded the model context window.',
    'stopped_model_limit': 'The investigation reached its model request limit.',
    'stopped_tool_limit': 'The investigation reached its lookup limit.',
    'stopped_no_progress': 'Further steps produced no new evidence.',
    'stopped_repeated_answer': 'Repeated revisions failed the same verification checks.',
    'stopped_repeated_protocol_error': 'The model repeatedly returned an invalid response format.',
    'stopped_repeated_request': 'The model repeated a previous request.',
    'stopped_review_protocol_error': 'The reviewer did not return a usable verdict.',
    'stopped_bounded_source_exploration': 'The investigation reached its source exploration limit.',
}


def failure_summary(trace, calls, lookups, records):
    """Explain observable failures without quoting model drafts or raw exceptions."""
    reason = next((_STOP_REASONS[row['status']] for row in reversed(trace)
                   if row.get('status') in _STOP_REASONS), '')
    parts = [reason]
    if trace and trace[-1].get('status') == 'partial_synthesis_rejected':
        parts.append('The partial answer also failed verification.' if reason else
                     'The partial answer failed verification.')
    parts.append('I could not verify an answer.')
    parts.append(f'Model requests: {calls}. Tool calls: {lookups}. Evidence records collected: {records}.')
    return ' '.join(filter(None, parts))
