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
    r'\b(?:them|those|these|both|which ones?|the others|of the (?:two|above)|'
    r'quell[ie]|quest[ie]|loro|entramb[ie]|quale dei)\b', re.I)
COMPARATIVE = re.compile(
    r'\b(?:rank\w*|sort|largest|smallest|fewest|most|least|longest|shortest|highest|lowest|'
    r'biggest|maximum|minimum|combined|total|more lines|less lines|maggiore|minore)\b', re.I)


def previous_result(tools):
    return getattr(tools, 'previous_result_id', (tools.memory or {}).get('last_result_id'))


def _members(tools, saved):
    recipe = saved['recipe']
    rows, _ = tools.evaluate(recipe)
    page = saved.get('displayed_page')
    count = saved.get('count_only') or (page is not None and page.get('limit') == 0)
    if 'displayed_ids' in saved and not count:
        by_id = {row['_row_id']: row for row in rows}
        rows = [by_id[i] for i in saved['displayed_ids']]
    subject = query_subject(recipe)
    table = subject['table']
    base = recipe
    while base['tool'] == 'select':
        base = base['args']['parent']
    if table == 'calls' or base['tool'] == 'connections':
        relation = tools.call_relation(recipe) or {}
        incoming = relation.get('direction') == 'incoming_to_target'
        if any(row.get('target_kind') == 'unresolved_variable' for row in rows):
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

    def hint(self):
        if self.blocked:
            return {'clarify': 'Program list unresolved. Ask which programs to use.'}
        if self.names:
            return prompt_view({'programs': list(self.names), 'inherited': self.inherited})
        return None


def resolve_focus(tools, question, request):
    request = request or {}
    explicit = programs_named(tools, question)
    resolved = programs_named(tools, request.get('resolved_question'))
    reference = bool(REFERENCE.search(question))
    comparative = bool(request.get('measure') or request.get('aggregation') or
                       request.get('order_by') or COMPARATIVE.search(question))
    if len(explicit) >= 2 or explicit and (not reference or not re.search(r'\b(?:of them|of those|of these|both)\b', question, re.I)):
        return ProgramFocus(tuple(explicit)) if comparative else ProgramFocus()
    if reference and tools.memory.get('unresolved_turn'):
        return ProgramFocus(blocked=True)
    if not comparative:
        return ProgramFocus()
    prior = previous_result(tools) or tools.memory.get('last_exchange')
    if reference or (prior and resolved and not explicit and request.get('measurement_scope') != 'whole_corpus'):
        names = previous_programs(tools)
        if names:
            tools.used_previous = len(names)
            return ProgramFocus(tuple(names), inherited=True)
        if prior or not resolved:
            return ProgramFocus(blocked=True)
        return ProgramFocus(tuple(resolved))
    return ProgramFocus()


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
    if measured:
        names = list(record['values'])
    elif rid:
        try:
            values = _members(tools, tools.saved(rid))
        except (ToolError, OSError, ValueError, KeyError):
            return {}
        names = list(dict.fromkeys(str(v or '').upper() for v in values))
        if not names or not set(names) <= set(tools.programs):
            return {}
    else:
        names = programs_named(tools, question)
    result = {'measured_programs': names} if measured else {}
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


def scope_errors(tools, candidate, cited_rows, request):
    """Common gate for deterministic, model-written and recovery answers."""
    focus = getattr(tools, 'program_focus', None)
    if not focus or candidate.get('mode') != 'technical':
        return []
    if focus.blocked:
        return ['Unresolved program reference. Ask the user which programs to use.']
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
    metric_comparison = bool(request.get('measure') or request.get('aggregation') or
                             request.get('order_by') or any(r.get('_artifact') == 'verified_measurement' for r in cited_rows))
    if focus.inherited and (metric_comparison or not (request.get('call_relation') or request.get('call_relations'))):
        if coverage - allowed or set(programs_named(tools, candidate.get('answer'))) - allowed:
            return ['The answer changed the previous program list.']
        if candidate.get('status') == 'complete' and coverage != allowed:
            return ['A complete comparison requires evidence for every program in the previous list.']
        if not coverage:
            return ['The evidence does not establish a program in the previous list.']
    return []
