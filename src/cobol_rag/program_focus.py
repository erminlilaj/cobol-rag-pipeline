"""Resolve program membership from prior verified results once, before any lookups."""
from dataclasses import dataclass
import re

from cobol_rag.conversation_memory import prompt_view, query_subject
from cobol_rag.investigation_tools import ToolError


def programs_named(tools, text):
    """Analyzed programs named in a text, in the order they appear."""
    upper = str(text or '').upper()
    tokens = {t.rstrip('.') for t in re.findall(r'[A-Z0-9_$.-]+', upper)}
    tokens |= {t.split('.')[0] for t in tokens if '.' in t}       # PROGX.CBL names PROGX
    named = [p for p in tools.programs if p in tokens]
    return sorted(named, key=lambda p: upper.find(p))


REFERENCE = re.compile(
    r'\b(?:them|those|these|both(?=\s+(?:programs?|members?|of)\b|[.?!,]|$)|which ones?|the others|of the (?:two|above)|'
    r'quell[ie]|quest[ie]|loro|entramb[ie]|quale dei)\b', re.I)
COMPARATIVE = re.compile(
    r'\b(?:rank\w*|sort|largest|smallest|fewest|most|least|longest|shortest|highest|lowest|'
    r'biggest|maximum|minimum|combined|total|more lines|less lines|maggiore|minore)\b', re.I)


def previous_result(tools):
    return getattr(tools, 'previous_result_id', (tools.memory or {}).get('last_result_id'))


def _members(tools, saved, current=None):
    recipe = saved['recipe']
    table = query_subject(recipe)['table']
    base = recipe
    while base['tool'] == 'select':
        base = base['args']['parent']
    if table not in {'calls', 'metrics'} and base['tool'] not in {'inventory', 'connections'}:
        return []
    if base['tool'] == 'connections' and not tools.call_relation(recipe):
        return []
    # The current turn already has the verified page. Only a count with
    # undisplayed members needs to run the full filtered recipe again.
    if current and (current.get('complete') or not saved.get('count_only')):
        rows = current['member_rows']
    else:
        rows, _ = tools.evaluate(recipe)
    page = saved.get('displayed_page')
    count = saved.get('count_only') or (page is not None and page.get('limit') == 0)
    if 'displayed_ids' in saved and not count:
        by_id = {row['_row_id']: row for row in rows}
        rows = [by_id[i] for i in saved['displayed_ids']]
    if table == 'calls' or base['tool'] == 'connections':
        relation = tools.call_relation(recipe) or {}
        incoming = relation.get('direction') == 'incoming_to_target'
        if (current and current.get('unresolved_sites')) or any(row.get('target_kind') == 'unresolved_variable' for row in rows):
            return []
        if base['tool'] == 'compare':
            return [r.get('name') for r in rows]
        if incoming:
            return [r.get('caller') or r.get('source') or r.get('program') for r in rows]
        return [r.get('target') for r in rows]
    if table == 'metrics' or base['tool'] == 'inventory':
        return [r.get('program') or r.get('name') for r in rows]
    return []  # Copybook, variable and paragraph names are not program lists.


def previous_programs(tools):
    """Do not silently drop external targets or revert to the last successful turn."""
    if tools.memory.get('unresolved_turn'):
        return None
    rid = previous_result(tools)
    exchange = tools.memory.get('last_exchange') or {}
    try:
        if exchange.get('plural_programs'):
            values = exchange['plural_programs']
        elif rid:
            values = _members(tools, tools.saved(rid))
        else:
            values = exchange.get('measured_programs', [])
    except (ToolError, OSError, ValueError, KeyError):
        return None
    names = list(dict.fromkeys(str(v or '').upper() for v in values))
    return names if names and set(names) <= set(tools.programs) else None


@dataclass(frozen=True)
class ProgramFocus:
    names: tuple = ()
    blocked: bool = False
    inherited: bool = False
    filtered: bool = False
    required_operations: tuple = ()

    def hint(self):
        if self.blocked:
            return {'clarify': 'Program list unresolved. Ask which programs to use.'}
        if self.filtered:
            return {'requires_filter_evidence': True, 'required_operations': list(self.required_operations)}
        if self.names:
            return prompt_view({'programs': list(self.names), 'inherited': self.inherited})
        return None


OTHER_ENTITY = re.compile(
    r'\b(?:those|these|both|which)\s+(?:\d+\s+)?(?:copybooks?|variables?|fields?|jobs?|steps?|'
    r'paragraphs?|datasets?|files?|tables?|records?|statements?|lines?)\b', re.I)
SINGULAR = re.compile(r'\b(?:it|its|that program|the (?:first|second|last|winner|largest|smallest))\b', re.I)
ADDITION = re.compile(r'\b(?:them|these programs|those programs)\s+(?:(?:together|along)\s+)?(?:plus|with|and|including)\b', re.I)
FILTERED = re.compile(r'\bprograms?\s+(?:using|containing|that|which|with both|where)\b', re.I)


def resolve_focus(tools, question, request):
    request = request or {}
    explicit = programs_named(tools, question)
    resolved = programs_named(tools, request.get('resolved_question'))
    prior = previous_result(tools) or tools.memory.get('last_exchange')
    comparative = bool(request.get('measure') or request.get('aggregation') or
                       str(request.get('order_by') or '').lower() not in {'', 'name', 'name asc'}
                       or COMPARATIVE.search(question))
    if OTHER_ENTITY.search(question) and not re.search(r'\b(?:those|these|both) programs\b', question, re.I):
        return ProgramFocus()
    if FILTERED.search(question) and comparative and not explicit:
        operations = ()
        if re.search(r'\bboth\b', question, re.I):
            operations = tuple(sorted(set(re.findall(r'\b(?:SQL|CICS)\b', question.upper()))))
        return ProgramFocus(filtered=True, required_operations=operations)
    reference = bool(REFERENCE.search(question))
    addition = bool(explicit and ADDITION.search(question))
    operand = reference and re.search(r'\b(?:than|calls?|calling|invokes?)\s+', question, re.I)
    if explicit and not (addition or operand):
        return ProgramFocus(tuple(explicit)) if comparative else ProgramFocus()
    singular = not reference and bool(SINGULAR.search(question))
    if not reference and not singular:
        return ProgramFocus()
    if tools.memory.get('unresolved_turn'):
        return ProgramFocus(blocked=True)
    if not comparative and not (operand or re.search(r'\b(?:those|these|both) programs\b', question, re.I)):
        return ProgramFocus()
    names = previous_programs(tools)
    if singular:
        exchange = tools.memory.get('last_exchange') or {}
        subject = exchange.get('singular_program')
        if names and re.search(r'\bthe (?:first|second|last)\b', question, re.I):
            position = re.search(r'\bthe (first|second|last)\b', question, re.I)[1].lower()
            index = {'first': 0, 'second': 1, 'last': -1}[position]
            subject = names[index] if index < len(names) else None
        elif not subject and names and len(names) == 1:
            subject = names[0]
        if subject and subject in tools.programs:
            return ProgramFocus((subject,), inherited=True)
        if names and len(resolved) == 1 and resolved[0] in names:
            return ProgramFocus(tuple(resolved), inherited=True)
        return ProgramFocus(blocked=True) if prior else ProgramFocus()
    if names:
        tools.used_previous = len(names)
        if addition:
            names = list(dict.fromkeys(names + explicit))
        return ProgramFocus(tuple(names), inherited=True)
    if prior or not resolved:
        return ProgramFocus(blocked=True)
    return ProgramFocus(tuple(resolved))


def focus_for(tools, question, request):
    focus = getattr(tools, 'program_focus', None)
    return focus if focus is not None else resolve_focus(tools, question, request)


def remember_programs(tools, candidate, question):
    """Keep the plural inputs separate from the most recent singular subject."""
    if candidate.get('status') != 'complete':
        return {}
    ids = candidate.get('evidence_ids', [])
    record = tools.evidence.get(ids[0], {}) if len(ids) == 1 else {}
    measured = record.get('_artifact') == 'verified_measurement'
    rid = candidate.get('result_id')
    result = {}
    if measured:
        names = list(record['values'])
        result['measured_programs'] = names
        if record['aggregation'] in {'minimum', 'maximum'}:
            winners = [p for p, n in record['values'].items() if n == record['value']]
            if len(winners) == 1:
                result['singular_program'] = winners[0]
    else:
        cited = [tools.evidence[eid] for eid in ids if eid in tools.evidence]
        handles = list(dict.fromkeys(r['result_id'] for r in cited if r.get('result_id')))
        if rid and rid not in handles:
            handles.append(rid)
        # Non-program collections preserve an unambiguous owner for singular
        # follow-ups. Their items must not become a list of programs.
        if handles:
            recipes = [tools.memory['collections'].get(h, {}).get('recipe', {}) for h in handles]
            subjects = [query_subject(recipe) for recipe in recipes]
            if all(s['table'] and s['table'] not in {'calls', 'metrics'} for s in subjects):
                owners = {p for subject in subjects for p in subject['programs']}
                explicit = set(programs_named(tools, question))
                if len(owners) == 1 and (not explicit or explicit == owners):
                    owner = next(iter(owners))
                    result['singular_program'] = owner
                    previous = previous_programs(tools)
                    if previous and len(previous) > 1 and owner in previous:
                        result['plural_programs'] = previous
                return result
        names = []
        roles = set()
        for handle in handles:
            current = next((r for r in tools.evidence.values() if r.get('result_id') == handle
                            and r.get('_artifact') == 'verified_collection_operation' and 'member_rows' in r), None)
            try:
                saved = tools.memory['collections'][handle]
                recipe = saved['recipe']
                relation = tools.call_relation(recipe) or {}
                roles.add(relation.get('direction', query_subject(recipe)['table']))
                members = _members(tools, saved, current)
            except (ToolError, ValueError, OSError, KeyError):
                return {}
            if not members or len(roles) > 1:
                return {}
            names.extend(members)
        if not handles:
            calls = [r for r in cited if r.get('caller') and r.get('target')]
            if calls:
                if any(c.get('target_kind') == 'unresolved_variable' for c in calls):
                    return {}
                names = [c['caller'] if (c.get('relation') or {}).get('direction') == 'incoming_to_target'
                         else c['target'] for c in calls]
            else:
                names = programs_named(tools, question)
        names = list(dict.fromkeys(str(v or '').upper() for v in names))
        if not names or not set(names) <= set(tools.programs):
            return {}
    if len(names) == 1:
        result['singular_program'] = names[0]
    if len(names) == 1 and not rid:
        previous = previous_programs(tools)
        if previous and names[0] in previous:
            names = previous
    if len(names) > 1:
        result['plural_programs'] = names
    return result


def metric_inputs(row, tools):
    """Use the entire comparison input, not just the winners on the visible page."""
    if row.get('_artifact') == 'verified_measurement':
        return set(row['values'])
    recipe = row.get('recipe')
    if not recipe:
        return None
    subject = query_subject(recipe)
    if subject['table'] != 'metrics':
        return None
    if row.get('complete'):
        return {member.get('program') for member in row.get('member_rows', [])}
    try:
        rows, _ = tools.evaluate(recipe)
        return {member.get('program') for member in rows}
    except (ToolError, ValueError, OSError, KeyError):
        return set()


def operation_coverage(rows):
    coverage = {}
    for row in rows:
        table = query_subject(row.get('recipe') or {})['table']
        for member in row.get('member_rows', [row]):
            operations = coverage.setdefault(member.get('program'), set())
            if table == 'cics' and member.get('command'):
                operations.add('CICS')
            verb = str(member.get('operation') or '').upper()
            if verb in {'EXEC SQL', 'EXEC CICS'}:
                operations.add(verb.split()[1])
    return coverage


def scope_errors(tools, candidate, cited_rows, request):
    """Common gate for deterministic, model-written and recovery answers."""
    focus = getattr(tools, 'program_focus', None)
    if not focus or candidate.get('mode') != 'technical':
        return []
    if focus.blocked:
        return ['Unresolved program reference. Ask the user which programs to use.']
    if focus.required_operations and candidate.get('status') == 'complete':
        coverage = operation_coverage(cited_rows)
        compared = {p for row in cited_rows for p in metric_inputs(row, tools) or ()}
        if not compared or any(not set(focus.required_operations) <= coverage.get(p, set()) for p in compared):
            return ['Verify all required operations for each compared program before ranking.']
    if focus.filtered and any(metric_inputs(row, tools) is not None for row in cited_rows):
        if not any(query_subject(row['recipe'])['table'] not in {'metrics', None} if row.get('recipe')
                   else row.get('_artifact') not in {'verified_measurement', 'metrics', 'program.comments.json'}
                   for row in cited_rows):
            return ['Verify the requested filter before comparing program metrics.']
    if not focus.names:
        return []
    request = request or {}
    allowed = set(focus.names)
    coverage = set()
    for row in cited_rows:
        inputs = metric_inputs(row, tools)
        if inputs is not None:
            if inputs - allowed:
                return ['Program comparison includes programs outside the requested scope.']
            coverage.update(inputs)
        elif row.get('program'):
            coverage.add(row['program'])
        elif row.get('programs'):
            coverage.update(row['programs'])
    metric_comparison = bool(request.get('measure') or request.get('aggregation') or any(
        r.get('_artifact') == 'verified_measurement' or
        (r.get('recipe') and query_subject(r['recipe'])['table'] == 'metrics') for r in cited_rows))
    if focus.inherited and not metric_comparison:
        # Returned callees/callers can legitimately be outside the subject set.
        # Validate which side was queried, not every name in the answer.
        relations = [row['relation'] for row in cited_rows if row.get('relation')]
        if relations:
            subjects = set()
            for relation in relations:
                if relation.get('direction') == 'incoming_to_target':
                    values = [f['value'] for f in relation.get('target_filters', []) if f.get('op') in {'eq','in'}]
                    subjects.update(str(p).upper() for v in values for p in (v if isinstance(v, list) else [v]))
                elif relation.get('direction') == 'outgoing_from_callers':
                    callers = relation.get('caller_scope')
                    if isinstance(callers, list):
                        subjects.update(callers)
            if subjects:
                # A target filter over named callers may also represent
                # an outgoing question restricted to one specific target.
                callers = {p for rel in relations if isinstance(rel.get('caller_scope'), list)
                           for p in rel['caller_scope']}
                if allowed not in (subjects, callers):
                    return ['The call lookup changed the previous program list.']
                return []
    if focus.inherited:
        if coverage - allowed or (metric_comparison and set(programs_named(tools, candidate.get('answer'))) - allowed):
            return ['The answer changed the previous program list.']
        if candidate.get('status') == 'complete' and coverage != allowed:
            return ['A complete comparison requires evidence for every program in the previous list.']
        if not coverage:
            return ['The evidence does not establish a program in the previous list.']
    return []
