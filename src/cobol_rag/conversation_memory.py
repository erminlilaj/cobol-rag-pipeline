"""One evidence-free reference context for optional conversational follow-ups."""
from copy import deepcopy

# A saved recipe can scope a whole-corpus search (callers lists every analyzed
# program). Shown verbatim, one such list repeated in each prompt of a
# conversation added over 15,000 tokens to every later model call. The model
# only needs to know the scope; replay uses the saved recipe by result_id.
MAX_PROMPT_PROGRAMS = 20


def prompt_view(value):
    """Copy of a recipe/subject for a prompt, with long program scopes summarized."""
    if isinstance(value, dict):
        view = {}
        for key, item in value.items():
            if key == 'programs' and isinstance(item, list) and len(item) > MAX_PROMPT_PROGRAMS:
                view[key] = {'program_count': len(item),
                             'note': 'Long program scope summarized for the prompt; it is kept in the saved '
                                     'result. Reuse it by result_id instead of copying a program list.'}
            else:
                view[key] = prompt_view(item)
        return view
    if isinstance(value, list):
        return [prompt_view(item) for item in value]
    return deepcopy(value)


def query_subject(recipe):
    """Extract scope and filters without losing nested selections/comparisons."""
    args = recipe.get('args', {})
    if recipe.get('tool') == 'select':
        subject = query_subject(args.get('parent', {}))
        subject['filters'] += deepcopy(args.get('where', []))
        if args.get('order_by'):
            subject['order_by'] = args['order_by']
        return subject
    if recipe.get('tool') == 'compare':
        left, right = (query_subject(args.get(side, {})) for side in ('left', 'right'))
        return {'programs': sorted(set(left['programs'] + right['programs'])),
                'table': left['table'] if left['table'] == right['table'] else None,
                'filters': [], 'operation': args.get('operation'),
                'inputs': [left, right], 'order_by': args.get('order_by', 'name')}
    return {'programs': list(args.get('programs', [])), 'table': args.get('table'),
            'filters': deepcopy(args.get('where', [])), 'order_by': args.get('order_by', 'name')}


def reference_context(memory):
    """Saved facts are references, never current-turn evidence or authority."""
    exchange = memory.get('last_exchange') or {}
    rid = memory.get('last_result_id')
    saved = memory.get('collections', {}).get(rid) or {}
    full_recipe = saved.get('recipe', {})
    recipe = prompt_view(full_recipe)
    verified = {'status': exchange.get('status', 'unknown'),
                'question': exchange.get('question'),
                'resolved_request': deepcopy(exchange.get('resolved_request')),
                'coverage': deepcopy(exchange.get('coverage', [])),
                'subject': prompt_view(query_subject(full_recipe)),
                'result': {'result_id': rid if saved else None, 'recipe': recipe,
                           'total': saved.get('total'),
                           'displayed_page': deepcopy(saved.get('displayed_page'))}}
    if exchange.get('singular_program'):
        verified['singular_focus'] = exchange['singular_program']
    if exchange.get('plural_programs'):
        verified['plural_focus'] = prompt_view({'programs': exchange['plural_programs']})
    if not saved and exchange.get('measured_programs'):
        verified['subject'] = prompt_view({'programs': exchange['measured_programs'], 'table': 'programs'})
        verified['result']['total'] = len(exchange['measured_programs'])
    if not exchange and not saved:
        verified['status'] = 'empty'
    unresolved = memory.get('unresolved_turn')
    if unresolved:
        return {'version': 1, 'status': 'unresolved',
                'current_request': deepcopy(unresolved),
                'previous_verified_context': verified,
                'instruction': 'The latest request is unresolved. Do not silently attach a follow-up to the previous successful topic; resolve the current request or ask for clarification.'}
    return {'version': 1, **verified,
            'instruction': 'Use only to resolve references. Replay the recipe or retrieve fresh evidence before making factual claims. Preserve partial coverage and displayed-page versus full-collection scope.'}


def _plain(text):
    return ' '.join(str(text or '').casefold().split()).rstrip(' .?!')


def understood_summary(question, resolved, memory, used_previous=None):
    """What the system took the question to mean, for the user to see under the answer.

    16 Dec: a wrong reading of "them" or "that job" was visible only in the debug
    trace. The rewritten question, and the earlier answer it builds on, are shown so
    a wrong reading is caught at once. None when there was no resolution.
    """
    rewritten = (resolved or {}).get('resolved_question')
    if not isinstance(rewritten, str) or not rewritten.strip():
        return None
    summary = {'question': rewritten.strip(), 'rewritten': _plain(rewritten) != _plain(question)}
    memory = memory or {}
    exchange = memory.get('last_exchange') or {}
    saved = (memory.get('collections') or {}).get(memory.get('last_result_id')) or {}
    if summary['rewritten'] and (exchange.get('question') or saved):
        previous = {}
        if exchange.get('question'):
            previous['question'] = str(exchange['question'])[:300]
        if saved:
            subject = query_subject(saved.get('recipe', {}))
            previous['total'] = saved.get('total')
            previous['unit'] = subject.get('table')
        if used_previous:
            previous['used_programs'] = used_previous
        summary['previous'] = previous
    return summary
