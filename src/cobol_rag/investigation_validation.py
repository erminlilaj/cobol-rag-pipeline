"""Deterministic checks on cited evidence and the requested answer contract."""
from dataclasses import replace
import re

from cobol_rag.investigation_delivery import (
    COMPARED_TABLE_WORDS, MAX_STRUCTURED_MEMBERS, compared_table, render_measurement, supports_record_count,
)
from cobol_rag.program_focus import scope_errors
from cobol_rag.investigation_tools import digest, same_order


def response_contract(question):
    from cobol_rag.query_plan import parse_response_contract
    contract = parse_response_contract(question)
    # A count request is not an instruction to print a bare integer.
    if contract.format == 'count' and not contract.only_requested_content:
        return replace(contract, format='default')
    return contract


def canonical_order(value):
    """Normalize protocol aliases and "field desc"/"field asc" forms, not question wording."""
    from cobol_rag.investigation_tools import normalize_order
    if isinstance(value, str) and value.strip().lower() in {'alphabetical', 'alphabetically'}:
        return 'name'
    return normalize_order(value)


def metric_label_errors(answer, evidence):
    """Check measurement labels in generated prose, not question wording/routing."""
    aliases = {
        'mapa_loc': r'(?:MAPA\s+)?(?:LOC|lines of code)',
        'mapa_paragraphs': r'MAPA\s+paragraphs',
        'source_procedure_paragraphs': r'source\s+(?:procedure\s+)?paragraphs',
        'physical_source_lines': r'physical\s+(?:source\s+)?lines',
        'graph_nodes': r'(?:control.flow\s+)?graph\s+nodes',
    }
    facts = [f for row in evidence for f in row.get('metric_facts', [])]
    text = re.sub(r'[`*]', '', answer)
    errors = []
    for key, label in aliases.items():
        expected = {str(f['value']) for f in facts if f['field'] == key}
        if not expected:
            continue
        patterns = [rf'\b(\d[\d,]*)\s+{label}\b', rf'\b{label}\s*[:=]\s*(\d[\d,]*)\b']
        for pattern in patterns:
            for value in re.findall(pattern, text, flags=re.I):
                if value.replace(',', '') not in expected:
                    errors.append(f'metric_value_unit_mismatch: {key}={value}; cited values={sorted(expected)}')
    if any(f['field'] in {'mapa_paragraphs', 'source_procedure_paragraphs'} for f in facts):
        if re.search(r'\b\d[\d,]*\s+paragraphs\b', text, flags=re.I):
            errors.append('ambiguous_paragraph_measurement: label the value as MAPA paragraphs or source procedure paragraphs.')
    return errors


def call_review_errors(review, contracts):
    """Bind the reviewer's semantic interpretation to the executed edge roles.

    The model interprets the original question; code checks the relationship.
    A boolean approval alone cannot certify a reversed relationship.
    """
    if 'requested_call_relations' in review:
        requested = review['requested_call_relations']
        if not isinstance(requested, list) or not requested:
            return ['Requested call relations must be a nonempty list.']
        return [error for relation in requested
                for error in call_review_errors({'requested_call_relation': relation}, contracts)]
    def leaves(relation):
        if relation.get('inputs'):
            return [leaf for child in relation['inputs'] for leaf in leaves(child)]
        return [relation]
    relations = [(leaf, contract) for contract in contracts if contract.get('relation')
                 for leaf in leaves(contract['relation'])]
    if not relations:
        return []
    requested = review.get('requested_call_relation')
    if isinstance(requested, dict) and requested.get('direction') == 'not_requested' and requested.get('reason'):
        return []  # Incidental call evidence must not create a new user requirement.
    if not isinstance(requested, dict) or requested.get('direction') not in {'incoming', 'outgoing'}:
        return ['Reviewer must resolve requested_call_relation from the original question: subject and direction incoming/outgoing.']
    role = 'callers' if requested['direction'] == 'outgoing' else 'targets'
    subjects = requested.get(role, requested.get('subjects',
        [requested.get('target', '')] if role == 'targets' and requested.get('target') else [requested.get('subject', '')]))
    if not isinstance(subjects, list) or not subjects or any(not isinstance(s, str) or not s.strip() for s in subjects):
        return ['Requested call relation has no subject.']
    subjects = {s.upper() for s in subjects}
    matched = set()
    row_targets = {}
    for relation, contract in relations:
        callers = {str(p).upper() for p in relation.get('caller_scope', [])}
        targets = {str(v).upper() for p in relation.get('target_filters', [])
                   if p.get('op') in {'eq', 'in'}
                   for v in (p['value'] if isinstance(p.get('value'), list) else [p.get('value')])}
        requested_targets = {str(t).upper() for t in requested.get('targets', [])}
        if requested.get('target'):
            requested_targets.add(str(requested['target']).upper())
        if requested['direction'] == 'outgoing' and (not targets or targets == requested_targets):
            matched.update(subjects & callers)
        if requested['direction'] == 'outgoing' and requested_targets and contract.get('call_type'):
            caller = str(contract.get('caller') or contract.get('program') or '').upper()
            target = str(contract.get('target') or '').upper()
            if caller in callers and caller in subjects and target in requested_targets and (not targets or target in targets):
                row_targets.setdefault(caller, set()).add(target)
        if requested['direction'] == 'incoming':
            required_callers = {str(p).upper() for p in requested.get('callers', [])}
            if not required_callers or required_callers <= callers:
                matched.update(subjects & targets)
    matched.update(caller for caller, targets in row_targets.items() if requested_targets <= targets)
    if subjects <= matched:
        return []
    return [f'call_direction_mismatch: requested {requested["direction"]} relative to {sorted(subjects - matched)}; retrieve the matching relationship, not its reverse.']


def call_kind_errors(answer, rows):
    """Reject unambiguous grouped call-kind claims contradicted by retrieved calls."""
    errors = []
    call_types = {'CICS LINK': 'CICSLINK', 'CICS XCTL': 'CICSXCTL', 'CALL': 'CALL', 'COBOL CALL': 'CALL'}
    facts = {}
    for row in rows:
        if row.get('program') and row.get('target') and row.get('call_type'):
            facts.setdefault((row['program'].upper(), row['target'].upper()), set()).add(row['call_type'].upper())
    for sentence in re.split(r'[.\n]', answer):
        upper = sentence.upper()
        tokens = set(re.findall(r'[A-Z0-9_-]+', upper))
        if re.search(r'(?:\bCOBOL\s+CALL\b|\bvia\s+CALL\b|`CALL`)', sentence, re.I):
            for row in rows:
                if row.get('source_operation') == 'PERFORM' and row.get('from') in tokens and row.get('to') in tokens:
                    errors.append(f'Source-operation contradiction: {row["from"]} reaches {row["to"]} through PERFORM, not the COBOL CALL statement. Graph type CALL is not a source verb.')
        numbers = dict(zip(('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'), range(11)))
        for count, kind in re.findall(r'\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:outgoing\s+)?CICS\s+(LINK|XCTL)\s+calls?\b', sentence, re.I):
            claimed = int(count) if count.isdigit() else numbers[count.lower()]
            for row in rows:
                counts = row.get('call_inventory_counts')
                if row.get('program') in tokens and counts is not None and claimed != counts.get('CICS' + kind.upper(), 0):
                    errors.append(f'Call count/unit contradiction: {row["program"]} has {counts.get("CICS" + kind.upper(), 0)} CICS {kind.upper()} calls, not {claimed}.')
        attached = {}
        for target, kind in re.findall(
                r'(?<![A-Z0-9_-])([A-Z0-9_-]+)`?\s*\(\s*(?:VIA\s+)?`?(CICS\s+(?:LINK|XCTL)|(?:COBOL\s+)?CALL)`?\s*\)', upper):
            attached.setdefault(target, set()).add(call_types[' '.join(kind.split())])
        kinds = set(re.findall(r'\bCICS\s+(LINK|XCTL)\b', upper))
        without_cics_verb = re.sub(r'\bCICS\s+(?:LINK|XCTL)\s+CALL\b', '', upper)
        grouped = not attached and len(kinds) == 1 and not re.search(r'\bCALL\b', without_cics_verb)
        # Only an explicit attachment or a homogeneous grouped assertion is
        # safe to check here. Ambiguous prose is left to semantic review.
        owners = {program for program, target in facts if program in tokens and target in tokens}
        if len(owners) != 1:
            continue
        for (program, target), actual in facts.items():
            if program not in owners or target not in tokens:
                continue
            expected_kinds = attached.get(target, set())
            if grouped:
                expected_kinds = {'CICS' + next(iter(kinds))}
            for expected in sorted(expected_kinds - actual):
                errors.append(f'Call-kind contradiction: {program} -> {target} is {sorted(actual)}, not {expected}.')
    return errors


def collection_contracts(tools, ids):
    """Keep executed predicates and counts out of lossy prose previews."""
    result_ids = {tools.evidence[i].get('result_id') for i in ids if i in tools.evidence}
    return [{key: row[key] for key in ('result_id', 'recipe', 'unit', 'total_matches',
                'offset', 'returned', 'complete', 'programs', 'relation', 'evidence_scope', 'jcl_coverage',
                'filter_diagnostics', 'review_candidates_without_inclusion') if key in row}
            for row in tools.evidence.values()
            if row.get('_artifact') == 'verified_collection_operation'
            and row.get('result_id') in result_ids]


def result_directory(tools):
    """Stable handles survive observation rotation; never repeat full member payloads."""
    return [{'evidence_id': eid, **{k: row[k] for k in
            ('result_id', 'unit', 'total_matches', 'offset', 'returned') if k in row},
            'operation': row.get('recipe', {}).get('tool'),
            'names': sorted(collection_names(row))[:100]}
            for eid, row in tools.evidence.items()
            if row.get('_artifact') == 'verified_collection_operation'][-8:]


def collection_names(bundle):
    """Project graph relationships onto endpoints, never synthetic table labels."""
    recipe = bundle.get('recipe', {})
    predicates = []
    while recipe:
        args = recipe.get('args', {})
        predicates.extend(args.get('where', []))
        if recipe.get('tool') != 'select':
            break
        recipe = args.get('parent', {})
    rows = bundle.get('member_rows', [])
    if recipe.get('args', {}).get('table') == 'edges':
        fields = {p.get('field') for p in predicates}
        projection = ['from'] if 'to' in fields else ['to'] if 'from' in fields else ['from', 'to']
        return {str(row[key]) for row in rows for key in projection if row.get(key)}
    if recipe.get('args', {}).get('table') == 'comments':
        # Comment rows share the synthetic name "comments". Their source
        # positions, not that table label, identify the requested items.
        return {f"{row.get('program', '')}:{row['line']}" for row in rows if row.get('line') is not None}
    # A summary row (copybook_review, quality, metrics) is named after its table when it has
    # no identity of its own. That label is not a member an answer must name (16 Dec:
    # "which ones are they?" about flagged copybooks failed on it twice).
    table = recipe.get('args', {}).get('table')
    return {str(row['name']) for row in rows if row.get('name') and str(row['name']) != table}


def collection_table(bundle):
    """Base table of a cited collection, looking through select refinements."""
    recipe = bundle.get('recipe', {})
    while recipe.get('tool') == 'select':
        recipe = recipe.get('args', {}).get('parent', {})
    return recipe.get('args', {}).get('table')


def requested_call_targets(request):
    """Call targets the user restricted the request to, upper-cased; empty when unrestricted.

    "Which paragraph in PROGA calls SUBX?" can be answered from all of
    PROGA's calls. Calls to other targets are outside the request, so an answer
    that leaves them out is not an incomplete list.
    """
    if not request:
        return set()
    relations = [request.get('call_relation'), *(request.get('call_relations') or [])]
    return {str(target).upper() for relation in relations if isinstance(relation, dict)
            for target in (relation.get('targets') or []) if isinstance(target, str)}


def unknown_evidence_guidance(candidate, tools):
    """Say which cited IDs are unknown and which exist, so a retry can differ.

    The bare code unknown_evidence_reference gave the model nothing to change,
    and it resent the same answer until the loop stopped (4 Dec, "How many is that?").
    """
    ids = candidate.get('evidence_ids')
    valid = list(tools.evidence)
    shown = ', '.join(valid[:40]) + (f', ... ({len(valid)} in total)' if len(valid) > 40 else '')
    if not isinstance(ids, list):
        problem = 'evidence_ids must be a JSON list of evidence IDs such as ["E1"]'
    else:
        unknown = [str(i)[:40] for i in ids if i not in tools.evidence]
        problem = 'these evidence_ids were not registered in this turn: ' + ', '.join(unknown[:10])
    return (f'Unknown evidence reference: {problem}. Valid evidence IDs now: {shown or "none"}. '
            'result_id values and IDs from earlier turns are not evidence IDs; cite a row evidence_id or '
            'a collection_evidence_id returned in this turn.')


OMITTED_MEMBERS = 'Requested list omits returned members'


def complete_omitted_members(question, candidate, errors, tools, requirements, request):
    """Add the members a list answer left out of its one complete, cited result.

    16 Dec: a list of 33 variables was rejected twice because the model wrote only
    some of them, then the question failed. The members are known exactly, so the
    system writes the rest, cites the result and checks the answer again. Only when
    omission is the sole problem; the reviewer still judges the completed answer.
    """
    if not errors or not all(e.startswith(OMITTED_MEMBERS) for e in errors):
        return None
    cited = {tools.evidence.get(i, {}).get('result_id') for i in candidate.get('evidence_ids') or []}
    cited.discard(None)
    bundles = [(eid, row) for eid, row in tools.evidence.items()
               if row.get('_artifact') == 'verified_collection_operation' and row.get('result_id') in cited]
    if candidate.get('result_id'):
        bundles = [(eid, row) for eid, row in bundles if row['result_id'] == candidate['result_id']] or bundles
    if len({row['result_id'] for _, row in bundles}) != 1:
        return None
    eid, bundle = bundles[0]
    if not bundle.get('complete') or bundle.get('total_matches', 0) > MAX_STRUCTURED_MEMBERS:
        return None
    missing = missing_collection_members(bundle, candidate.get('answer', ''))
    if not missing:
        return None
    completed = dict(candidate)
    noun = 'member' if len(missing) == 1 else 'members'
    completed['answer'] = (str(candidate.get('answer', '')).rstrip() +
                           f"\n\nThe verified result also contains {len(missing)} {noun} not named above: "
                           + ', '.join(missing) + f'. [{eid}]')
    completed['evidence_ids'] = list(dict.fromkeys([*(candidate.get('evidence_ids') or []), eid]))
    if answer_checks(question, completed, tools, requirements, request):
        return None
    return completed


def missing_collection_members(bundle, answer):
    names = collection_names(bundle)
    recipe = bundle.get('recipe', {})
    predicates = []
    while recipe.get('tool') == 'select':
        predicates.extend(recipe.get('args', {}).get('where', []))
        recipe = recipe.get('args', {}).get('parent', {})
    table = recipe.get('args', {}).get('table')
    if table == 'comments':
        positions = {int(match.group(1) or match.group(2)) for match in re.finditer(
            r'\b(?:line|riga)\s+(\d+)\b|^\s*(?:[-*]\s*)?(\d+)\s*:', answer, re.I | re.M)}
        return sorted(name for name in names if int(name.rsplit(':', 1)[1]) not in positions)
    graph = recipe.get('tool') == 'connections'
    if graph or table in {'jcl_steps', 'jcl_reads', 'jcl_writes', 'jcl_unknowns', 'jcl_deletes', 'jcl_sysout'}:
        # The key is a storage identity, not a required spelling. Require the
        # fields of each member in the same sentence/line, or the literal key.
        clauses = [{token.rstrip('.') for token in re.findall(r'[A-Z0-9_$#@./-]+', chunk)}
                   for chunk in re.split(r'\n|(?<=[.!?;])\s+', answer.upper().replace('->', ' → '))]
        missing = set()
        rows = bundle.get('member_rows', [])
        predicates.extend(recipe.get('args', {}).get('where', []))
        fixed = {p.get('field') for p in predicates if p.get('op') == 'eq'}
        endpoints = {'source', 'target'} - fixed or {'source', 'target'}
        if len(rows) == 1:
            clauses = [set().union(*clauses)]
        for row in rows:
            if not row.get('name'):
                continue
            name = str(row['name'])
            if graph:
                fields = {str(row[key]).upper() for key in endpoints if row.get(key)}
                def named(value, tokens):
                    return value in tokens or ('/' in value and set(value.split('/')) <= tokens)
                if fields and any(all(named(value, tokens) for value in fields) for tokens in clauses):
                    continue
                missing.add(name)
                continue
            fields = {str(row[key]).upper() for key in ('job', 'step', 'ddname', 'dsn')
                      if row.get(key) not in (None, '')}
            if not any(name.upper() in tokens or (fields and fields <= tokens)
                       for tokens in clauses):
                missing.add(name)
        return sorted(missing)
    tokens = {token.rstrip('.') for token in re.findall(r'[A-Za-z0-9_$#@.-]+', answer.upper())}
    return sorted(name for name in names if name.upper() not in tokens)


MISSPECIFIED_FILTER = 'Empty result may reflect a mis-specified filter'


def misspecified_filter_errors(cited_rows, answer):
    """Reject an absence claim resting on a filter that matched no recorded spelling.

    The executor reports, for an empty filtered collection, recorded values that
    spell a filtered name differently (a bare step name versus its qualified
    form). Such an empty result is exact for the filters as written but is not
    evidence of absence, so the answer must either name those values or the
    model must query again. Structural, not linguistic: it never parses wording.
    """
    errors = []
    for row in cited_rows:
        if row.get('_artifact') != 'verified_collection_operation' or row.get('total_matches') != 0:
            continue
        for note in (row.get('filter_diagnostics') or {}).get('unmatched_filters', []):
            similar = [value for value in note.get('similar_values', []) if isinstance(value, str)]
            if similar and not any(value.upper() in answer.upper() for value in similar):
                errors.append(f"{MISSPECIFIED_FILTER}: {note.get('field')}={note.get('value')!r} matched no recorded "
                              f"value exactly, but recorded values {similar} contain that name. Query again with "
                              'a recorded value or without that filter, or name those values in the answer, '
                              'before concluding the item is absent.')
    return errors


UNLISTED_REVIEW_CANDIDATES = 'Review candidates that are not direct inclusions are omitted'


NUMBER_WORDS = {word: value for value, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
    'sixteen seventeen eighteen nineteen twenty'.split())}


def stated_numbers(answer):
    """Integers written in the answer, as digits or as words up to twenty."""
    numbers = {int(value.replace(',', '')) for value in re.findall(r'(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w])', answer)}
    numbers.update(NUMBER_WORDS[word] for word in re.findall(r'[a-z]+', answer.lower()) if word in NUMBER_WORDS)
    return numbers


def unlisted_review_candidate_errors(cited_rows, answer, count_only=False):
    """Reject a review-flag answer that silently shows only the direct-inclusion subset.

    A copybooks query filtered by needs_review/proven_unused can only show copybooks the
    program includes itself, while the review artifact flags more (nested members). The
    executor reports the ones left out; the answer must name them, so a subset is never
    presented as the whole review list. Structural: it compares identifiers, not wording.

    For a count ("How many is that?") the answer must give the review artifact's
    full total, not name every member: on 4 Dec a correct count was rejected
    twice until the model listed the names.
    """
    errors = []
    text = answer.upper()
    numbers = stated_numbers(answer) if count_only else set()
    for row in cited_rows:
        if row.get('_artifact') != 'verified_collection_operation':
            continue
        for program, flags in (row.get('review_candidates_without_inclusion') or {}).items():
            for flag, gap in flags.items():
                names = [name for name in gap.get('not_direct_inclusions', []) if isinstance(name, str)]
                unnamed = [name for name in names if name not in text]
                total = gap.get('review_artifact_total')
                if count_only and unnamed and isinstance(total, int):
                    if total not in numbers:
                        errors.append(f"{UNLISTED_REVIEW_CANDIDATES}: the review artifact for {program} flags "
                                      f"{total} copybooks ({flag}); this query shows only "
                                      f"{gap.get('direct_inclusions_matched')} direct inclusions. For this count, "
                                      f"state the full total {total} and that {len(names)} of them are not direct "
                                      'inclusions, citing the quality tool result.')
                    continue
                if unnamed:
                    errors.append(f"{UNLISTED_REVIEW_CANDIDATES}: the review artifact for {program} flags "
                                  f"{gap.get('review_artifact_total')} copybooks ({flag}), but this query shows only "
                                  f"{gap.get('direct_inclusions_matched')} direct inclusions. Also list "
                                  f"{', '.join(unnamed[:10])}{', ...' if len(unnamed) > 10 else ''} "
                                  '(the quality tool returns the full review list), then answer again.')
    return errors


# --- Ranked lists (14 Dec: a line-count ranking was accepted out of order) -------------
RANKING_WORDS = re.compile(
    r'\b(?:rank(?:ed|ing|s)?|sort(?:ed)?|order(?:ed)?\s+by|descending|ascending|'
    r'(?:highest|lowest|largest|smallest|biggest|longest|shortest|most|fewest|least)\s+to\s+'
    r'(?:highest|lowest|largest|smallest|biggest|longest|shortest|most|fewest|least))\b', re.I)
DESCENDING_WORDS = re.compile(r'\b(?:descending|(?:highest|largest|biggest|longest|most)\s+to)\b', re.I)
ASCENDING_WORDS = re.compile(r'\b(?:ascending|(?:lowest|smallest|shortest|fewest|least)\s+to)\b', re.I)
LIST_ITEM = re.compile(r'^\s*(?:\d{1,3}[.)]|[-*\u2022])\s+(.+)$', re.M)
QUANTITY = re.compile(
    r'(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)\s*(?:(?:physical|source|code|executable|total)\s+)*'
    r'(lines?|loc|paragraphs?|calls?|statements?|copybooks?|programs?|steps?|variables?|records?|jobs?)\b', re.I)
BARE_QUANTITY = re.compile(r'\((\d{1,3}(?:,\d{3})+|\d+)\)')


def _unit(word):
    word = word.lower()
    return 'lines' if word in {'loc', 'line', 'lines'} else word.rstrip('s')


def ranking_order_errors(texts, answer, order_by=None):
    """A ranked list must follow its own stated values in one direction.

    Applies to numbered or bulleted items that each state a value with the same
    unit (for example "X.CBL (1,200 lines)"). The direction comes from
    order_by, else from the wording, else from the first and last values.
    """
    wording = ' '.join(t for t in texts if t)
    if not (RANKING_WORDS.search(wording) or RANKING_WORDS.search(answer)
            or (order_by and canonical_order(order_by) not in {'name', '-name'})):
        return []
    items = []
    for text in LIST_ITEM.findall(answer):
        found = {}
        for value, unit in QUANTITY.findall(text):
            found.setdefault(_unit(unit), int(value.replace(',', '')))
        if not found:
            bare = BARE_QUANTITY.search(text)
            if bare:
                found['value'] = int(bare.group(1).replace(',', ''))
        if found:
            label = re.sub(r'[*_`]', '', text).split()[0].rstrip(':,;') if text.split() else text
            items.append((label, found))
    if len(items) < 3:
        return []
    shared = set.intersection(*(set(f) for _, f in items))
    if len(shared) > 1:
        named = {u for u in shared if re.search(r'\b' + u[:5], wording, re.I)}
        shared = named if len(named) == 1 else set()
    if len(shared) != 1:
        return []
    unit = shared.pop()
    values = [(label, found[unit]) for label, found in items]
    if order_by and canonical_order(order_by) not in {'name', '-name'}:
        descending = str(canonical_order(order_by)).startswith('-')
    elif DESCENDING_WORDS.search(wording + ' ' + answer) and not ASCENDING_WORDS.search(wording + ' ' + answer):
        descending = True
    elif ASCENDING_WORDS.search(wording + ' ' + answer) and not DESCENDING_WORDS.search(wording + ' ' + answer):
        descending = False
    else:
        descending = values[0][1] >= values[-1][1]
    for i, (label, value) in enumerate(values):
        later = values[i + 1:]
        wrong = [v for v in later if (v[1] > value if descending else v[1] < value)]
        if wrong:
            other = max(wrong, key=lambda v: v[1]) if descending else min(wrong, key=lambda v: v[1])
            shown = '' if unit == 'value' else ' ' + unit
            return [f'Ranked list is out of order: {label} ({value:,}{shown}) is listed before {other[0]} '
                    f'({other[1]:,}{shown}) in a {"descending (highest first)" if descending else "ascending (lowest first)"} '
                    'ranking. Reorder every item by its stated value before answering; do not change the values.']
    return []


# --- Comparisons must cover every table they ask about (14 Dec Q20: calls only) ---------
# COMPARED_TABLE_WORDS and compared_table live in investigation_delivery.


def comparison_coverage_errors(texts, candidate, tools, request=None):
    """A comparison answer must cite a comparison for each table the request names."""
    cited = []
    for eid in candidate.get('evidence_ids') or []:
        rid = (tools.evidence.get(eid) or {}).get('result_id')
        saved = tools.memory.get('collections', {}).get(rid) if rid else None
        if saved and saved.get('recipe') not in cited:
            cited.append(saved.get('recipe'))
    compares = [r for r in cited if r and r.get('tool') == 'compare']
    semantics = (request or {}).get('collection_semantics')
    if not compares and not (semantics == 'set_comparison' and cited):
        return []
    wording = ' '.join(t for t in texts if t)
    requested = [t for t, pattern in COMPARED_TABLE_WORDS.items() if pattern.search(wording)]
    covered = {compared_table(r) for r in compares}
    missing = [t for t in requested if t not in covered]
    if not missing or not requested:
        return []
    executed = {compared_table(saved.get('recipe') or {}) for saved in tools.memory.get('collections', {}).values()
                if (saved.get('recipe') or {}).get('tool') == 'compare'}
    advice = []
    for table in missing:
        if table in executed:
            advice.append(f'{table}: a comparison was already computed; cite its collection_evidence_id')
        else:
            advice.append(f'{table}: run compare_programs with table={table} (intersection for shared members, '
                          'difference in each direction for exclusive members) and cite the results')
    return ['The comparison asks about ' + ', '.join(requested) + ' but cites no comparison for '
            + ', '.join(missing) + '. ' + '; '.join(advice) + '. Do not call a requested part unverified '
            'when its comparison can be computed; if the tool reports it unavailable, say so.']


def answer_checks(question, candidate, tools, requirements, request=None):
    from cobol_rag.query_plan import QueryPlan, parse_response_contract, validate_plan_answer
    answer = str(candidate.get('answer') or '').strip()
    reasons = []
    cleaned = re.sub(r'\[E\d+\]', '', answer).strip()
    if not cleaned or cleaned in {'{}','[]','json\n{}','```json\n{}\n```'}:
        reasons.append('empty_answer')
    if cleaned.casefold().rstrip('.?!') == question.strip().casefold().rstrip('.?!') and not (
            request and request.get('scope') == 'conversational' and candidate.get('mode') == 'conversational'):
        reasons.append('question_echo')
    ids = candidate.get('evidence_ids', [])
    if not isinstance(ids, list) or any(i not in tools.evidence for i in ids):
        reasons.append('unknown_evidence_reference')
        ids = []
    from cobol_rag.citations import evidence_ids
    try:
        citations = evidence_ids(answer)
    except ValueError:
        citations = []
        reasons.append('invalid_citation_range')
    if any(i not in ids for i in citations):
        reasons.append('unlisted_citation')
    if candidate.get('mode') == 'technical' and not ids:
        reasons.append('program_claim_without_evidence')
    if ids and candidate.get('mode') != 'technical':
        reasons.append('evidence_based_answer_must_use_technical_mode')
    if (ids and request and request.get('output') == 'other'
            and (request.get('depth') == 'detailed' or request.get('collection_semantics') == 'narrative'
                 or request.get('explanation_goals'))
            and all(tools.evidence[eid].get('_artifact') == 'source.outline' for eid in ids)):
        reasons.append('Source outlines are navigation only: open the relevant source bodies before explaining '
                       'behavior or claiming its logic is unavailable. Preserve any verified per-program findings.')
    # In a large corpus, ordinary words in a social reply can also be indexed
    # identifiers. Token overlap is not a factual claim. The semantic reviewer
    # still checks that the reply actually answers the original social request
    # and does not assert unsupported program facts.
    social_reply = (request and request.get('scope') in {'general', 'conversational'}
                    and candidate.get('mode') in {'general', 'conversational'} and not ids)
    if not social_reply:
        mentioned_programs = set(re.findall(r'[A-Za-z0-9_-]+', answer.upper())) & set(tools.programs)
        if mentioned_programs and not ids:
            reasons.append('corpus_entity_answer_requires_evidence')
        if not ids and tools.mentioned_entities(question + ' ' + answer):
            reasons.append('corpus_entity_answer_requires_evidence')
    if request and request.get('scope') == 'corpus' and not ids and candidate.get('mode') != 'clarification':
        reasons.append('corpus_entity_answer_requires_evidence')
    cited_rows = [tools.evidence[i] for i in ids]
    reasons.extend(scope_errors(tools, candidate, cited_rows, request))
    cited_rows += [member for row in list(cited_rows) for member in row.get('member_rows', [])]
    reasons.extend(misspecified_filter_errors(cited_rows, cleaned))
    count_only = bool((request and request.get('output') == 'count') or candidate.get('collection_output') == 'count')
    reasons.extend(unlisted_review_candidate_errors(cited_rows, cleaned, count_only=count_only))
    if request and 'storage_effects' in request.get('analysis_checks', []) and candidate.get('status') == 'complete':
        exact_accesses = [row for row in cited_rows if row.get('_artifact') == 'verified_collection_operation'
                         and row.get('recipe', {}).get('args', {}).get('table') == 'variable_access']
        if exact_accesses and all(row.get('total_matches') == 0 for row in exact_accesses):
            reasons.append('Storage-effect coverage is partial: empty exact-identifier access queries do not establish absence of child-field, alias or callee writes. Mark partial and state these gaps.')
    if candidate.get('mode') == 'technical' and candidate.get('status') == 'complete':
        for context in getattr(tools, 'group_contexts', []):
            fields = context['candidate_source_fields']
            if fields and not any(re.search(r'(?<![A-Z0-9-])' + re.escape(name) +
                                            r'(?![A-Z0-9-])', cleaned.upper()) for name in fields):
                reasons.append('source_field_names_missing: this answer used a group-context lookup '
                               f'for {context["source_prefix"]} but named no source fields from that interface. '
                               'List supported source fields, not only destination group members.')
    reasons.extend(call_kind_errors(cleaned, list(tools.evidence.values())))
    jcl_detail = request.get('jcl_detail') if request else None
    step_details = [row for row in cited_rows if row.get('_artifact') == 'jcl.step_details']
    job_details = [row for row in cited_rows if row.get('_artifact') == 'jcl.job_details']
    if request and request.get('job_inventory') and candidate.get('status') == 'complete':
        if not any(row.get('complete_execution_inventory') for row in job_details):
            reasons.append('Whole-job claims require a cited complete jcl_details job result. '
                           'A program-scoped JCL result is insufficient; report unresolved job coverage as partial.')
    empty_jcl = any(row.get('_artifact') == 'verified_collection_operation'
                    and row.get('total_matches') == 0
                    and row.get('recipe', {}).get('args', {}).get('table', '').startswith('jcl_')
                    for row in cited_rows)
    if jcl_detail and candidate.get('status') == 'complete' and not empty_jcl:
        key, expected_type = {'exec': ('exec_source', list), 'parm': ('parameters', dict),
                              'dds': ('dds', list), 'sysout': ('dds', list)}[jcl_detail]
        details = [row for row in step_details if isinstance(row.get(key), expected_type)]
        if not details:
            reasons.append(f'JCL {jcl_detail} requires cited step details containing {key}; '
                           'step names, line ranges, or named datasets alone are insufficient.')
        if jcl_detail == 'dds':
            tokens = {token.rstrip('.') for token in re.findall(r'[A-Z0-9_$#@.-]+', cleaned.upper())}
            missing_dds = sorted({dd['ddname'].upper() for row in details for dd in row['dds']
                                  if isinstance(dd, dict) and isinstance(dd.get('ddname'), str)
                                  and dd['ddname'].upper() not in tokens})
            if missing_dds:
                reasons.append('JCL answer omits recorded DD names: ' + ', '.join(missing_dds))
        if jcl_detail == 'sysout':
            destinations = {str(dd['sysout']) for row in details for dd in row['dds']
                            if isinstance(dd, dict) and dd.get('sysout') is not None}
            if any(not re.search(r'(?<!\*)\*(?!\*)', cleaned) if value == '*'
                   else value not in cleaned for value in destinations):
                reasons.append('SYSOUT destination missing: report the recorded sysout value, not only the DD name.')
    if request and request.get('depth') == 'detailed' and candidate.get('status') == 'complete' and cited_rows:
        artifacts_used = {r.get('_artifact') for r in cited_rows} - {None, 'verified_collection_operation'}
        if artifacts_used and artifacts_used <= {'program.summary.json'}:
            reasons.append('Detailed explanation has only overview evidence; retrieve relevant behavior or source evidence before claiming completeness.')
    reasons.extend(metric_label_errors(cleaned, cited_rows))
    if count_only and candidate.get('status') == 'complete':
        if request and request.get('measure') and request.get('aggregation') and request.get('measurement_scope'):
            matched = [eid for eid in ids if tools.evidence[eid].get('_artifact') == 'verified_measurement']
            measurement = tools.evidence[matched[0]] if len(matched) == 1 else None
            if (not measurement or measurement['measure'] != request['measure']
                    or measurement['aggregation'] != request['aggregation']
                    or measurement['scope'] != request['measurement_scope']
                    or answer != render_measurement(measurement, matched[0], response_contract(question).format == 'count')):
                reasons.append('A complete measurement needs a computed value with the requested scope and unit.')
        for row in cited_rows:
            recipe = row.get('recipe') or {}
            if not supports_record_count(recipe):
                if not row.get('member_rows') or row.get('unit', '').lower() in cleaned.lower():
                    reasons.append('Read the requested metric field. The row count measures programs only.')
                    break
    if ids and all(tools.evidence[i].get('_artifact') == 'verified_collection_operation' and
                   not tools.evidence[i].get('member_rows') for i in ids):
        totals = {str(tools.evidence[i]['total_matches']) for i in ids}
        numbers = set(re.findall(r'(?<![\w-])\d+(?![\w-])', cleaned))
        # A verified empty inventory also supports a scoped absence statement;
        # natural language need not contain the literal digit "0".
        if totals != {'0'} and not totals.intersection(numbers):
            reasons.append('Collection summaries support counts only. For names or member properties, cite the row evidence IDs from the tool result.')
    if candidate.get('status') not in {'complete', 'partial'}:
        reasons.append('invalid_answer_status')
    if candidate.get('mode') == 'technical' and candidate.get('status') == 'complete':
        from cobol_rag.scope import source_addresses_in
        requested = source_addresses_in(question)
        present = {r.get('line') for i,r in tools.evidence.items() if i in ids and r.get('_artifact') == 'program.source_lines.jsonl'}
        if jcl_detail == 'exec':
            present.update(line['line'] for row in step_details for line in row.get('exec_source') or [])
        if any(b-a > 120 or any(n not in present for n in range(a,b+1))
               for a,b in ((r['line_start'],r['line_end']) for r in requested)):
            reasons.append('requested_source_addresses_not_covered')
        if requested:
            # Citation-only line entries are not source content. This is an
            # answer-content check, not a question-to-answer template.
            empty_entries = re.findall(r'^\s*(?:[-*]\s*)?(?:Line\s+)?(\d+)\s*:\s*$', cleaned, flags=re.M | re.I)
            nonblank_lines = {str(r.get('line')) for r in cited_rows
                              if r.get('_artifact') == 'program.source_lines.jsonl' and str(r.get('text', '')).strip()}
            if set(empty_entries) & nonblank_lines:
                reasons.append('source_entries_missing_text: include the actual source text, not only line numbers and citations')
    coverage = {c.get('requirement'): c.get('status') for c in candidate.get('coverage', []) if isinstance(c, dict)}
    if coverage and any(r not in coverage for r in requirements):
        reasons.append('dropped_requirement')
    if candidate.get('status') == 'complete' and any(v != 'answered' for v in coverage.values()):
        reasons.append('incomplete_answer_marked_complete')
    if candidate.get('mode') not in {'technical','general','conversational','clarification'}:
        reasons.append('invalid_answer_mode')
    rid = candidate.get('result_id')
    if rid and rid not in tools.memory['collections']:
        reasons.append('unknown_result_reference')
    # Row citations carry a verified result handle. Use that operation's
    # metadata for coverage too; requiring a redundant summary citation should
    # not reject a fully supported answer about an individual member.
    cited_results = {tools.evidence[i].get('result_id') for i in ids}
    cited_results.discard(None)
    bundles = [r for r in tools.evidence.values()
               if r.get('_artifact') == 'verified_collection_operation'
               and r.get('result_id') in cited_results]
    if (jcl_detail and step_details) or (request and request.get('jcl_scope') == 'job' and job_details):
        # The locator collection is supporting provenance, not the requested
        # DD/EXEC/PARM or job-wide result, even when cited alongside details.
        locators = {bundle['result_id'] for bundle in bundles
                    if bundle.get('recipe', {}).get('args', {}).get('table') == 'jcl_steps'}
        cited_results -= locators
        bundles = [bundle for bundle in bundles if bundle['result_id'] not in locators]
    if request and request.get('output') == 'list' and not cited_results and ids and not (step_details or job_details):
        # Source-line citations must not evade a collection query already
        # executed in this turn. This matters for commented-code inventories.
        available = [r for r in tools.evidence.values()
                     if r.get('_artifact') == 'verified_collection_operation']
        if len(available) == 1:
            bundles = available
            cited_results = {available[0]['result_id']}
    # A selected result defines the answer set. Other cited collections may
    # explain its members without becoming additional requested members.
    if rid in cited_results:
        bundles = [r for r in bundles if r.get('result_id') == rid]
    inventory = (request or {}).get('collection_semantics') != 'narrative'
    if inventory and request and request.get('output') == 'list' and cited_results:
        if candidate.get('collection_output') != 'list':
            reasons.append('Requested list requires collection_output=list, not an optional preview.')
        if candidate.get('status') == 'complete':
            groups = {}
            for bundle in bundles:
                group = groups.setdefault(digest(bundle.get('recipe')), {'total': bundle['total_matches'], 'rows': set(), 'positions': set()})
                group['rows'].update(r.get('_row_id', digest(r)) for r in bundle.get('member_rows', []))
                group['positions'].update(range(bundle.get('offset', 0), bundle.get('offset', 0) + bundle.get('returned', 0)))
            start = request.get('offset', 0)
            if not groups or any(not set(range(start, min(group['total'], start + (request.get('limit') or group['total']))))
                                 <= group['positions'] for group in groups.values()):
                reasons.append('Requested collection is incomplete; retrieve the missing members before finalizing.')
            if any(p < start or (request.get('limit') and p >= start + request['limit'])
                   for g in groups.values() for p in g['positions']):
                reasons.append('Requested page differs from the cited result. Select the requested offset and limit before answering; do not substitute a larger inventory.')
            if request.get('order_by') and any(not same_order(b.get('recipe', {}).get('args', {}).get('order_by', 'name'), request['order_by']) for b in bundles):
                reasons.append('Requested ordering differs from the cited result; select with the requested order_by before answering.')
    if inventory and candidate.get('collection_output') == 'list' and cited_results:
        if not bundles:
            reasons.append('List output needs the collection_evidence_id to verify page completeness.')
        if request and request.get('limit') is None and len(bundles) == 1:
            page = bundles[0]
            if page['returned'] < page['total_matches']:
                counts = {int(value.replace(',', '').replace('.', '')) for value in re.findall(
                    r'(?<![\w])(?:\d{1,3}(?:[,.]\d{3})+|\d+)(?![\w])', answer)}
                if candidate.get('status') != 'partial' or page['total_matches'] not in counts or not re.search(
                        r'\b(?:more|remaining|next|additional)\b', answer, re.I):
                    reasons.append('Large inventory is a partial page: state the exact total, list this page, and say more remain or give the next offset.')
        separate_sections = request and request.get('collection_semantics') in {'sections', 'inventory'}
        # Several compare results can each be a requested answer set ("shared
        # and exclusive calls and copybooks" needs six). The check below is for
        # citing the input collections instead of a comparison of them.
        comparison_results = bool(bundles) and all(b.get('recipe', {}).get('tool') == 'compare' for b in bundles)
        if (len({digest(b.get('recipe')) for b in bundles}) > 1 and not rid and not comparison_results
                and request and request.get('collection_semantics') == 'set_comparison'):
            inputs = list(dict.fromkeys(b['result_id'] for b in bundles))
            reasons.append('Multiple input collections do not define the answer set. Select or compare the requested members and return its result_id; cite other collections only as context. '
                           'For a set comparison call tool="compare" with args={"left_id": "' + inputs[0] + '", "right_id": "' + inputs[1] + '", "field": "name", "operation": "intersection", "limit": 100}. '
                           'Choose intersection, difference, or union according to the request. Use result IDs, not evidence IDs. Then cite the returned collection_evidence_id and return the new result_id.')
        targets = requested_call_targets(request)
        missing = sorted({name for bundle in bundles for name in missing_collection_members(bundle, answer)
                          if not (targets and collection_table(bundle) == 'calls' and name.upper() not in targets)}
                         ) if len(bundles) == 1 or rid or separate_sections or comparison_results else []
        if missing:
            reasons.append('Requested list omits returned members: ' + ', '.join(missing[:25]) +
                           '. Check whether the cited result matches the ORIGINAL request. If a subset or set comparison was requested, execute select/compare_groups to produce that result and cite its collection_evidence_id and result_id. Never expand the answer to an unwanted inventory. For a combined multi-program result use compare_groups(result_id, group_by="program", left_value=first program, right_value=second program, field="name", operation="intersection") for shared members, or difference for exclusive members. If the full inventory was requested, include all its members.')
    contract = response_contract(question)
    if contract.exact_item_count and request and request.get('output') == 'list' and contract.format == 'default':
        # A prose enumeration can contain exactly N verified members without
        # N bullet lines. Count typed identities, not Markdown presentation.
        member_names = {str(r['name']).upper() for b in bundles for r in b.get('member_rows', []) if r.get('name')}
        answer_tokens = {t.rstrip('.') for t in re.findall(r'[A-Za-z0-9_$.-]+', answer.upper())}
        if len(member_names) == contract.exact_item_count and member_names <= answer_tokens:
            contract = replace(contract, exact_item_count=None)
    # Citations are supporting UI metadata, not part of a count or sentence budget.
    validation = validate_plan_answer(QueryPlan(response_contract=contract), cleaned)
    reasons.extend(validation.reasons)
    if contract.format == 'count' and cleaned.isdigit():
        counts = set()
        for row in cited_rows:
            if row.get('_artifact') == 'verified_measurement':
                counts.add(row['value'])
            elif row.get('_artifact') == 'verified_collection_operation':
                if supports_record_count(row.get('recipe') or {}):
                    counts.add(row['total_matches'])
        if int(cleaned) not in counts:
            reasons.append('count_not_computed_by_tool')
    wording = (question, (request or {}).get('resolved_question'))
    reasons.extend(ranking_order_errors(wording, cleaned, (request or {}).get('order_by')))
    reasons.extend(comparison_coverage_errors(wording, candidate, tools, request))
    return list(dict.fromkeys(reasons))
