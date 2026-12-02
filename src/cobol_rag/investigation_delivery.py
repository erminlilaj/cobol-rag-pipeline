"""Render exact collection facts after the executor has applied scope and filters."""

from cobol_rag.investigation_protocol import TABLE_INFO
from cobol_rag.investigation_tools import digest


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


def exact_collections(request, tools, named_programs):
    """Yield reviewable candidates, never infer missing rows or choose among recipes."""
    if not request or request.get('scope') != 'corpus' or request.get('output') not in {'count', 'list'}:
        return []
    if any(request.get(key) for key in ('call_relation', 'call_relations', 'jcl_detail', 'job_inventory')):
        return []
    output = request['output']
    semantics = request.get('collection_semantics')
    if semantics in {'narrative', 'sections'} or (output == 'list' and semantics not in {'inventory', 'set_comparison'}):
        return []
    candidates = {}
    for eid, row in tools.evidence.items():
        if row.get('_artifact') != 'verified_collection_operation' or row.get('relation'):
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
        if output == 'count':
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
    if table not in NAMED_TABLES | {'inventory'} or request.get('analysis_checks'):
        return False
    if row['recipe']['tool'] == 'compare' and row['recipe']['args'].get('field', 'name') != 'name':
        return False
    names = [member.get('name') for member in row['member_rows']]
    return len(names) == returned and all(isinstance(name, str) and name for name in names)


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
        sources = f' · {", ".join(dict.fromkeys(provenance))}' if provenance else ''
        members.append(f'- {member["name"]}{sources}')
    recipe = row['recipe']
    operation = recipe['args'].get('operation') if recipe['tool'] == 'compare' else None
    if operation == 'difference':
        _, left_owners = collection_scope(recipe['args']['left'])
        title = f'{unit.capitalize()} exclusive to {", ".join(sorted(left_owners))}' if left_owners else f'Set difference{scope}'
    else:
        label = {'intersection': 'Shared', 'union': 'Combined'}.get(operation, 'Verified')
        title = f'{label} {unit}{scope}'
    return f'{title} [{eid}]\n\n' + '\n'.join(members)
