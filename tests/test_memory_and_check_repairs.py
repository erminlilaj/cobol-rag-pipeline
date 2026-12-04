"""Repairs from the 20-question memory test on the Mac mini (4 December).

Four questions were rejected. Each test reproduces the cause with small
synthetic evidence and no LLM:
  - memory repeated a 1,059-program scope in every later prompt (Q14 deadline);
  - six compare results for one comparison were rejected as "multiple inputs" (Q20);
  - an answer limited to the requested call target was called incomplete (Q19);
  - "unknown evidence reference" said nothing the model could fix (Q7).
"""
import json
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.conversation_memory import MAX_PROMPT_PROGRAMS, reference_context
from cobol_rag.investigation import answer_checks, investigate, resolve_request, unknown_evidence_guidance
from cobol_rag.investigation_tools import EvidenceTools, ToolError
from test_investigation import FakeBudget

PROGRAMS = tuple(f'P{i:03d}' for i in range(60))
DATA = {
    ('A', 'calls'): [dict(name='B', caller='A', target='B', paragraph='P1'),
                     dict(name='C', caller='A', target='C', paragraph='P2')],
    ('B', 'calls'): [dict(name='C', caller='B', target='C', paragraph='Q1'),
                     dict(name='D', caller='B', target='D', paragraph='Q2')],
    ('A', 'copybooks'): [dict(name='CPY1'), dict(name='CPY2')],
    ('B', 'copybooks'): [dict(name='CPY2'), dict(name='CPY3')],
    ('P007', 'calls'): [dict(name='TGT', caller='P007', target='TGT')],
}


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs',
                        lambda: ('A', 'B', *PROGRAMS))

    def rows(self, program, table):
        if str(program).upper() not in self.programs:
            self.root(program)  # the real rows() refuses an unknown program through root()
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(DATA.get((program, table), [])))]

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def collection(tools, result):
    return tools.evidence[result['collection_evidence_id']]


# 1. Memory must not repeat a whole-corpus program scope in every prompt.

def test_whole_corpus_scope_is_summarized_in_prompts_but_kept_for_replay(tools):
    result = tools.execute('callers', dict(target='TGT'))
    assert result['total_matches'] == 1
    saved = tools.memory['collections'][result['result_id']]['recipe']
    assert len(saved['args']['programs']) == 62          # replay keeps the exact scope

    focus = reference_context(tools.memory)
    scope = focus['result']['recipe']['args']['programs']
    assert scope['program_count'] == 62 and 'result_id' in scope['note']
    assert focus['subject']['programs']['program_count'] == 62
    assert 'P059' not in json.dumps(focus)

    context = tools.context()
    assert context['active_subject']['programs']['program_count'] == 62
    assert all(r['query']['args']['programs']['program_count'] == 62 for r in context['results'].values())
    assert 'P059' not in json.dumps(context)
    assert len(json.dumps(context)) < 4000

    captured = []

    class Resolver:
        def call(self, instructions, payload, *args, **kwargs):
            captured.append(payload)
            return dict(resolved_question='What does TGT do?', output='other', limit=None, scope='corpus')

    resolve_request('What does it do?', '', tools.memory, Resolver())
    assert captured[0]['previous_verified_query']['args']['programs']['program_count'] == 62
    assert 'P059' not in json.dumps(captured[0])

    # The saved result still replays the whole scope after the prompt views.
    assert tools.recall_active()['total_matches'] == 1


def test_short_program_scopes_are_shown_unchanged(tools):
    tools.execute('query', dict(programs=['A', 'B'], table='calls'))
    assert reference_context(tools.memory)['result']['recipe']['args']['programs'] == ['A', 'B']
    assert tools.context()['active_subject']['programs'] == ['A', 'B']
    long_scope = [f'P{i:03d}' for i in range(MAX_PROMPT_PROGRAMS)]
    tools.execute('query', dict(programs=long_scope, table='calls'))
    assert reference_context(tools.memory)['result']['recipe']['args']['programs'] == long_scope


# 2. Several comparison results may together answer one comparison request.

COMPARISON = dict(resolved_question='Compare A and B: shared and exclusive calls and copybooks',
                  output='list', scope='corpus', limit=None, offset=0, collection_semantics='set_comparison')


def comparison_answer(tools, text):
    results = [tools.execute('compare_programs', dict(table=table, left_value=left, right_value=right,
                                                      operation=operation))
               for table in ('calls', 'copybooks')
               for left, right, operation in (('A', 'B', 'intersection'), ('A', 'B', 'difference'),
                                              ('B', 'A', 'difference'))]
    ids = [r['collection_evidence_id'] for r in results]
    return dict(answer=text + ' ' + ' '.join(f'[{i}]' for i in ids), mode='technical', status='complete',
                evidence_ids=ids, collection_output='list')


def test_several_comparison_results_are_accepted_together(tools):
    candidate = comparison_answer(tools, 'Shared call: C. Only A calls B; only B calls D. '
                                         'Shared copybook: CPY2. Only A: CPY1. Only B: CPY3.')
    errors = answer_checks(COMPARISON['resolved_question'], candidate, tools, [], COMPARISON)
    assert not [e for e in errors if e.startswith('Multiple input collections')]
    assert not [e for e in errors if e.startswith('Requested list omits returned members')]


def test_comparison_results_must_still_list_their_members(tools):
    candidate = comparison_answer(tools, 'Shared call: C. Only A calls B; only B calls D. '
                                         'Shared copybook: CPY2. Only A: CPY1.')
    errors = answer_checks(COMPARISON['resolved_question'], candidate, tools, [], COMPARISON)
    omitted = [e for e in errors if e.startswith('Requested list omits returned members')]
    assert omitted and 'CPY3' in omitted[0]


def test_citing_the_input_collections_is_still_rejected(tools):
    left = tools.execute('query', dict(programs=['A'], table='calls'))
    right = tools.execute('query', dict(programs=['B'], table='calls'))
    ids = [left['collection_evidence_id'], right['collection_evidence_id']]
    candidate = dict(answer=f'Shared: C. [{ids[0]}] [{ids[1]}]', mode='technical', status='complete',
                     evidence_ids=ids, collection_output='list')
    errors = answer_checks('Which calls do A and B share?', candidate, tools, [], COMPARISON)
    assert [e for e in errors if e.startswith('Multiple input collections')]


# 3. A request restricted to one call target does not need the other calls.

def target_request(targets=None):
    relation = dict(direction='outgoing', callers=['A'])
    if targets:
        relation['targets'] = targets
    return dict(resolved_question='Which paragraph in A calls C?', output='list', scope='corpus',
                limit=None, offset=0, call_relation=relation)


def test_answer_limited_to_the_requested_target_is_not_incomplete(tools):
    result = tools.execute('query', dict(programs=['A'], table='calls'))
    eid = result['collection_evidence_id']
    candidate = dict(answer=f'Paragraph P2 calls C. [{eid}]', mode='technical', status='complete',
                     evidence_ids=[eid], collection_output='list')
    errors = answer_checks('Which paragraph in A calls C?', candidate, tools, [], target_request(['C']))
    assert not [e for e in errors if e.startswith('Requested list omits returned members')]
    # Without a target restriction, leaving out B is still an incomplete list.
    errors = answer_checks('Which programs does A call?', candidate, tools, [], target_request())
    assert [e for e in errors if e.startswith('Requested list omits returned members')]


def test_a_call_target_named_as_a_searched_program_gets_a_specific_error(tools):
    with pytest.raises(ToolError) as raised:
        tools.execute('query', dict(programs=['A', 'XTARGET'], table='calls',
                                    where=[dict(field='target', op='eq', value='XTARGET')]))
    message = str(raised.value)
    assert 'XTARGET is not in the analyzed program registry' in message
    assert 'CALLERS' in message and 'where target eq' in message and 'describe' in message
    # Other tables keep the general registry error.
    with pytest.raises(ToolError) as raised:
        tools.execute('query', dict(programs=['XTARGET'], table='copybooks'))
    assert 'CALLERS' not in str(raised.value)


# 4. An unknown evidence reference says what is wrong and what is valid.

def test_unknown_evidence_guidance_names_bad_and_valid_ids(tools):
    tools.execute('query', dict(programs=['A'], table='calls'))
    text = unknown_evidence_guidance(dict(evidence_ids=['E1', 'E99', 'd1e2edaa']), tools)
    assert 'E99' in text and 'd1e2edaa' in text and 'Valid evidence IDs now: E1, E2, E3' in text
    assert 'not evidence IDs' in text
    assert 'JSON list' in unknown_evidence_guidance(dict(evidence_ids='E1'), tools)


class CapturingBudget(FakeBudget):
    maximum = 8

    def __init__(self, responses):
        super().__init__(responses)
        self.payloads = []

    def call(self, instructions, payload=None, *args, **kwargs):
        self.payloads.append(payload)
        return super().call(instructions, payload, *args, **kwargs)


def test_the_retry_prompt_carries_the_guidance(tools):
    budget = CapturingBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='calls'))]),
        dict(action='final', mode='technical', status='complete', answer='A calls B and C.',
             evidence_ids=['E77']),
        dict(action='final', mode='technical', status='complete', answer='A calls B and C. [E1]',
             evidence_ids=['E1']),
        dict(passed=True, issues=[]),
        dict(passed=True, issues=[]),
    ])
    investigate('Which programs does A call?', AppConfig(), budget=budget)
    retry = json.dumps(budget.payloads[2])
    assert 'unknown_evidence_reference' in retry
    assert 'E77' in retry and 'Valid evidence IDs now: E1' in retry
