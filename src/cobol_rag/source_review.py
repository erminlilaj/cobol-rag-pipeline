"""Bounded review context from already retrieved source, never new evidence."""
import re


def assignment_paths(tools, cited_ids=None, limit=8):
    """Expose static bypasses and later writes near retrieved assignments.

    Only match unambiguous single-line statements within one source member.
    A later write is a review candidate, not proof it executes on the same path.
    """
    members = {}
    for eid, row in tools.evidence.items():
        if (row.get('is_comment') or not row.get('paragraph') or not row.get('source_file')
                or type(row.get('line')) is not int or not isinstance(row.get('text'), str)):
            continue
        key = (row.get('program'), row['source_file'])
        text = (row.get('normalized') or row['text']).strip()
        members.setdefault(key, {})[row['line']] = (eid, row['paragraph'].upper(), text)

    paths = {}
    cited = set(cited_ids) if cited_ids is not None else None
    for (program, member), lines in members.items():
        labels = {}
        for line, (_, paragraph, text) in lines.items():
            if text.upper() == paragraph + '.':
                labels.setdefault(paragraph, []).append(line)
        guards, writes = {}, {}
        for line, (eid, paragraph, text) in sorted(lines.items()):
            text = text.upper()
            jump = re.fullmatch(r'GO\s+(?:TO\s+)?([\w-]+)\.?', text)
            prior = lines.get(line - 1)
            if jump and prior and prior[1] == paragraph and prior[2].upper().startswith('IF '):
                destinations = labels.get(jump[1], [])
                if len(destinations) == 1 and destinations[0] > line and not prior[2].endswith('.'):
                    guards.setdefault(paragraph, []).append(dict(
                        condition_id=prior[0], condition=prior[2][:240], jump_id=eid,
                        destination=jump[1], destination_line=destinations[0],
                        destination_id=lines[destinations[0]][0]))
            write = re.fullmatch(r'MOVE\s+.+?\s+TO\s+([\w-]+)\.?', text)
            compute = re.match(r'COMPUTE\s+([\w-]+)\s*=', text)
            if not (write or compute):
                continue
            field = (write or compute)[1]
            key = (paragraph, field)
            if key in writes:
                writes[key]['later_write'] = dict(evidence_id=eid, line=line, text=text[:180])
                del writes[key]
            if cited is not None and eid not in cited:
                continue
            for guard in guards.get(paragraph, []):
                if line >= guard['destination_line']:
                    continue
                identity = (program, member, guard['jump_id'], field)
                if identity in paths:
                    continue
                if len(paths) >= limit:
                    continue
                path = dict(program=program, source_file=member, paragraph=paragraph,
                            field=field, assignment_id=eid, assignment_line=line, **guard)
                paths[identity] = path
                writes[key] = path
    return list(paths.values())


def review_context(tools, entities=()):
    focus = [{'program': e.get('program'), 'name': e['name'], 'kind': e.get('entity_type')}
             for e in entities if e.get('entity_type') not in {'program', 'programs'}][:12]
    names = {e['name'].upper() for e in focus}
    members = {}
    for row in tools.evidence.values():
        if (row.get('source_file') and type(row.get('line')) is int and isinstance(row.get('text'), str)
                and not row.get('is_comment')):
            key = (row.get('program'), row['source_file'])
            members.setdefault(key, {})[row['line']] = row
    branches, operations = [], []
    for (program, member), rows in members.items():
        for line, row in sorted(rows.items()):
            text = str(row.get('normalized') or row['text']).strip()
            if re.match(r'^(?:OPEN|READ|WRITE|CLOSE|EXEC\s+CICS)\b', text, re.I):
                operations.append({'program': program, 'source_file': member, 'line': line,
                                   'text': text[:240]})
            if not re.match(r'^IF\s', text, re.I):
                continue
            span, complete = [], False
            for number in range(line, line + 24):
                if number not in rows:
                    break
                other_paragraph = rows[number].get('paragraph')
                if other_paragraph and row.get('paragraph') and other_paragraph != row['paragraph']:
                    break
                source = rows[number]['text']
                span.append({'line': number, 'text': source})
                unquoted = re.sub(r"'(?:[^']|'')*'|\"[^\"]*\"", '', source)
                if unquoted.rstrip().endswith('.'):
                    complete = True
                    break
            branches.append({'program': program, 'source_file': member, 'start': line,
                             'paragraph': row.get('paragraph'),
                             'contains_focal_name': str(row.get('paragraph') or '').upper() in names or
                             any(re.search(r'(?<![A-Z0-9-])' + re.escape(name) +
                                                                r'(?![A-Z0-9-])', text.upper()) for name in names),
                             'recorded_through_period': complete, 'source': span})
    branches.sort(key=lambda row: (not row['contains_focal_name'], row['start']))
    # Source remains bounded; completeness is only that of this recorded window.
    selected = []
    owners = {}
    for row in branches:
        owners.setdefault(row['program'], []).append(row)
    for program, rows in owners.items():
        first_by_paragraph = {}
        for row in rows:
            address = (row['source_file'], row['paragraph'])
            first_by_paragraph.setdefault(address, row)
        first = list(first_by_paragraph.values())
        first_ids = {id(row) for row in first}
        owners[program] = first + [row for row in rows if id(row) not in first_ids]
    interleaved = [rows[index] for index in range(max((len(rows) for rows in owners.values()), default=0))
                   for rows in owners.values() if index < len(rows)]
    for row in interleaved[:4]:
        row = {**row, 'source': row['source'][:16]}
        row['recorded_through_period'] = row['recorded_through_period'] and len(row['source']) < 16
        selected.append(row)
    accesses = []
    for row in tools.evidence.values():
        recipe = row.get('recipe', {})
        if recipe.get('tool') == 'query' and recipe.get('args', {}).get('table') == 'variable_access':
            accesses.append({'query': recipe['args'], 'matches': row.get('total_matches'),
                             'storage_scope': 'Exact queried identifiers only; excludes unqueried child fields, aliases and callee side effects.'})
    return {'focal_entities': focus, 'condition_windows': selected,
            'file_and_cics_operations': operations[:12], 'access_scopes': accesses[-4:],
            'limitation': 'Already retrieved static source only. A source window is not a runtime proof; verify the complete condition, true/false scope and exact destination.'}
