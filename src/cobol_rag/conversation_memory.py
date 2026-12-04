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
