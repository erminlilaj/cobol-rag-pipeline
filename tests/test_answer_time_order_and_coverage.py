"""Repairs from the 14 December run on the Mac mini. Synthetic evidence, no LLM.

1. A source question used its 480 s investigating; the partial answer was reviewed
   (5 of 6 claims supported) and its one repair started with 15 s left and timed out.
2. A ranking by line count was accepted with a smaller program above a larger one.
3. "Shared and exclusive calls and copybooks" was answered with calls only, calling
   copybooks unverified although their comparison could be computed.
4. A review wrote about 1,400 tokens (about 26 s) to check one answer.
5. "Rank those 10 programs by source lines" failed: the model wrote order_by as
   "source_lines desc" and "-physical_source_lines desc"; every sort was refused.
"""
import os
import time
from dataclasses import replace

import pytest

from cobol_rag.config import AppConfig, InvestigationConfig, _apply_env_overrides
from cobol_rag.investigation import (Budget, answer_checks, comparison_coverage_errors, investigate,
                                     ranking_order_errors, review_answer)
from cobol_rag.investigation_tools import ToolError
from test_investigation import evidence  # noqa: F401
from test_memory_and_check_repairs import COMPARISON, comparison_answer, tools  # noqa: F401


def with_extension(seconds, config=None):
    config = config or AppConfig()
    return replace(config, investigation=replace(config.investigation, answer_extension_seconds=seconds))


# 1. ------------------------------------------------------------------------

def test_the_extension_starts_from_now_and_never_exceeds_timeout_plus_extension():
    budget = Budget(with_extension(300))
    now = time.monotonic()
    budget.deadline = now + 110                       # investigating stopped with 110 s left
    budget.extend_for_answer()
    assert now + 299 < budget.deadline < now + 302     # the answer gets its 300 s
    budget.deadline = now + 5
    budget.extend_for_answer()                        # only once per question
    assert budget.deadline == now + 5

    late = Budget(with_extension(300))
    late.deadline = time.monotonic() - 20             # past the deadline already
    before = late.deadline
    late.extend_for_answer()
    assert abs(late.deadline - (before + 300)) < 0.01  # capped at timeout + extension

    early = Budget(with_extension(300))
    before = early.deadline                           # 240 s left: nothing is added
    early.extend_for_answer()
    assert before <= early.deadline < before + 61

    off = Budget(with_extension(0))
    before = off.deadline - 300
    off.deadline = before
    off.extend_for_answer()
    assert off.deadline == before


def test_large_profile_and_environment_set_the_extension(monkeypatch):
    monkeypatch.setenv('COBOL_RAG_INVESTIGATION_PROFILE', 'large')
    assert _apply_env_overrides({})['investigation']['answer_extension_seconds'] == 300
    monkeypatch.setenv('COBOL_RAG_ANSWER_EXTENSION_SECONDS', '0')
    assert _apply_env_overrides({})['investigation']['answer_extension_seconds'] == 0
    assert InvestigationConfig().answer_extension_seconds == 120
    with pytest.raises(ValueError):
        InvestigationConfig(answer_extension_seconds=601)


class ClockBudget(Budget):
    """Each model call uses up time by moving the deadline closer, as on the Mac mini."""
    SPEND = {'decision': 40, 'partial_synthesis': 45, 'review': 45}

    def __init__(self, config, responses):
        super().__init__(config)
        self.responses = {phase: iter(items) for phase, items in responses.items()}
        self.deadline = time.monotonic() + 100
        self.phases = []

    def call(self, system, payload=None, output_schema=None, reserve=0, phase='decision'):
        if time.monotonic() >= self.deadline:
            raise ToolError('Investigation budget exhausted.')
        self.calls += 1
        self.phases.append(phase)
        self.deadline -= self.SPEND.get(phase, 40)
        result = next(self.responses[phase])
        if isinstance(result, Exception):
            raise result
        return result


def stalled_then_reviewed():
    invalid = ToolError("Invalid decision at ['action']: 'final' was expected; received tools")
    partial = dict(action='final', mode='technical', status='partial', evidence_ids=['E1'],
                   answer='A records V1 and V2 [E1]. Its conversion rule is not established.')
    return {
        'decision': [dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='variables'))]),
                     invalid, invalid, invalid, invalid],
        'partial_synthesis': [dict(partial, answer=partial['answer'] + ' V1 is converted to V2.'), partial],
        'review': [dict(passed=False, issues=['The conversion claim is not supported by the cited lines.'],
                        repair='answer'),
                   dict(passed=True, issues=[])],
    }


def run(config):
    question = 'Explain A variables and conversion behavior.'
    budget = ClockBudget(config, stalled_then_reviewed())
    result = investigate(question, config, budget=budget,
                         resolved_request=dict(resolved_question=question, output='other', limit=None, scope='corpus'))
    return budget, result


def test_the_rejected_partial_answer_gets_its_repair_with_the_extension(evidence):  # noqa: F811
    budget, result = run(with_extension(240))
    assert result['status'] == 'partial'
    assert budget.phases[-4:] == ['partial_synthesis', 'review', 'partial_synthesis', 'review']
    assert 'converted' not in result['answer']


def test_without_the_extension_the_answer_is_lost_as_on_14_december(evidence):  # noqa: F811
    budget, result = run(with_extension(0))
    assert result['status'] == 'failed'
    assert budget.phases.count('partial_synthesis') < 2      # no time for the repair


# 2. ------------------------------------------------------------------------

RANKED = ('Listed by their recorded line counts from highest to lowest:\n\n'
          '1. P1.CBL (3,100 lines)\n2. P2.CBL (2,050 lines)\n3. P3.CBL (800 lines)\n'
          '4. P4.CBL (60 lines)\n5. P5.CBL (240 lines)\n6. P6.CBL (150 lines)')


def test_an_out_of_order_ranking_is_rejected_with_the_first_misplaced_item():
    errors = ranking_order_errors(('Rank these files by line count',), RANKED)
    assert len(errors) == 1
    assert 'P4.CBL (60 lines) is listed before P5.CBL (240 lines)' in errors[0]
    assert 'descending' in errors[0]


def test_correct_rankings_and_non_rankings_pass():
    fixed = RANKED.replace('4. P4.CBL (60 lines)\n5. P5.CBL (240 lines)\n6. P6.CBL (150 lines)',
                           '4. P5.CBL (240 lines)\n5. P6.CBL (150 lines)\n6. P4.CBL (60 lines)')
    assert ranking_order_errors(('Rank these files by line count',), fixed) == []
    ascending = '1. A (5 paragraphs)\n2. B (9 paragraphs)\n3. C (9 paragraphs)\n4. D (40 paragraphs)'
    assert ranking_order_errors(('Sort them by paragraphs, ascending',), ascending) == []
    assert ranking_order_errors(('Sort them by paragraphs, descending',), ascending)
    # Not a ranking request and no ranking wording: an unordered list is fine.
    assert ranking_order_errors(('List the programs and their sizes',),
                                '- A (10 lines)\n- B (300 lines)\n- C (20 lines)') == []
    # A requested numeric order_by makes it a ranking without the words.
    assert ranking_order_errors(('List the programs',), '- A (10 lines)\n- B (300 lines)\n- C (20 lines)',
                                order_by='-lines')
    # Fewer than three valued items, or items without values, are not judged.
    assert ranking_order_errors(('Rank them',), '1. A (10 lines)\n2. B (300 lines)') == []
    assert ranking_order_errors(('Rank them',), '1. ZZ24.CBL\n2. ZZ23.CBL\n3. ZZ22.CBL') == []


def test_program_names_with_digits_are_not_read_as_values():
    answer = '1. ZZ305.CBL (900 lines)\n2. ZZ1ER.CBL (500 lines)\n3. ZZ24X.CBL (100 lines)'
    assert ranking_order_errors(('Rank by line count',), answer) == []


def test_answer_checks_report_the_misordered_ranking(evidence):  # noqa: F811
    candidate = dict(answer=RANKED, mode='conversational', status='complete', evidence_ids=[])
    reasons = answer_checks('Rank these files by line count', candidate, evidence, [], None)
    assert [r for r in reasons if r.startswith('Ranked list is out of order')]


# 3. ------------------------------------------------------------------------

def calls_only(tools):  # noqa: F811
    results = [tools.execute('compare_programs', dict(table='calls', left_value=left, right_value=right,
                                                      operation=operation))
               for left, right, operation in (('A', 'B', 'intersection'), ('A', 'B', 'difference'),
                                              ('B', 'A', 'difference'))]
    ids = [r['collection_evidence_id'] for r in results]
    return dict(answer='Shared call: C. Only A calls B; only B calls D. Copybook dependencies remain unverified. '
                + ' '.join(f'[{i}]' for i in ids), mode='technical', status='complete', evidence_ids=ids,
                collection_output='list')


def test_a_comparison_that_leaves_out_a_requested_table_is_rejected(tools):  # noqa: F811
    errors = comparison_coverage_errors((COMPARISON['resolved_question'],), calls_only(tools), tools, COMPARISON)
    assert len(errors) == 1 and 'cites no comparison for copybooks' in errors[0]
    assert 'compare_programs with table=copybooks' in errors[0]
    reasons = answer_checks(COMPARISON['resolved_question'], calls_only(tools), tools, [], COMPARISON)
    assert [r for r in reasons if 'cites no comparison for copybooks' in r]


def test_an_uncited_computed_comparison_is_named_for_citation(tools):  # noqa: F811
    tools.execute('compare_programs', dict(table='copybooks', left_value='A', right_value='B', operation='intersection'))
    errors = comparison_coverage_errors((COMPARISON['resolved_question'],), calls_only(tools), tools, COMPARISON)
    assert 'already computed; cite its collection_evidence_id' in errors[0]


def test_a_comparison_covering_every_requested_table_passes(tools):  # noqa: F811
    candidate = comparison_answer(tools, 'Shared call: C. Only A calls B; only B calls D. '
                                         'Shared copybook: CPY2. Only A: CPY1. Only B: CPY3.')
    assert comparison_coverage_errors((COMPARISON['resolved_question'],), candidate, tools, COMPARISON) == []


def test_a_single_table_comparison_does_not_demand_other_tables(tools):  # noqa: F811
    result = tools.execute('compare_programs', dict(table='copybooks', left_value='A', right_value='B',
                                                    operation='intersection'))
    eid = result['collection_evidence_id']
    candidate = dict(answer=f'A and B share CPY2. [{eid}]', mode='technical', status='complete',
                     evidence_ids=[eid], collection_output='list')
    for question in ('Which copybooks do A and B share?',
                     'Which copybooks are shared by the programs that call X, A and B?'):
        assert comparison_coverage_errors((question,), candidate, tools, COMPARISON) == []


# 4. ------------------------------------------------------------------------

class InstructionBudget:
    maximum, output_reserve = 6, 0

    def __init__(self, responses):
        self.responses, self.calls, self.instructions = iter(responses), 0, []
        self.deadline = time.monotonic() + 30

    def call(self, instructions, payload=None, *args, **kwargs):
        self.calls += 1
        self.instructions.append(instructions)
        return next(self.responses)


def test_the_reviewer_is_asked_for_short_fields_and_a_long_review_still_counts():
    long_reason = 'This reason is far longer than the requested fifteen words ' * 4
    budget = InstructionBudget([dict(passed=True, issues=[], source_claim_checks=[
        dict(check='condition_scope', claim='The IF guards the MOVE.', supported=True, reason=long_reason)])])
    payload = {'original_question': 'Explain the conditions.', 'candidate': {}, 'evidence_contracts': [],
               'resolved_request': {'analysis_checks': ['condition_scope']}}
    review = review_answer(budget, 'Review.', payload, [])
    assert 'Be brief' in budget.instructions[0] and 'at most 15 words' in budget.instructions[0]
    assert review['passed'] is True and budget.calls == 1          # guidance, never a re-request


# 5. ------------------------------------------------------------------------

from copy import deepcopy  # noqa: E402

from cobol_rag.investigation import canonical_order, normalize_decision, same_order  # noqa: E402
from cobol_rag.investigation_tools import EvidenceTools  # noqa: E402

SIZES = {'A': (300, 250), 'B': (1200, 1000), 'C': (50, 40), 'D': (700, 600)}


@pytest.fixture
def metrics(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: tuple(SIZES))

    def rows(self, program, table):
        if table != 'metrics':
            return []
        lines, loc = SIZES[program]
        return [dict(physical_source_lines=lines, mapa_loc=loc, program=program, _artifact=table,
                     _row_id=f'{program}:{table}:0')]

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def test_sort_directions_written_as_words_are_normalized():
    assert canonical_order('source_lines desc') == '-source_lines'
    assert canonical_order('-physical_source_lines desc') == '-physical_source_lines'
    assert canonical_order('mapa_loc DESCENDING') == '-mapa_loc'
    assert canonical_order('name asc') == 'name' and canonical_order('name desc') == '-name'
    assert canonical_order('alphabetical') == 'name' and canonical_order('-name') == '-name'
    assert canonical_order('-name asc') == '-name asc'                    # contradictory: left for validation


def ordered(tools, order_by):
    call = normalize_decision(dict(action='tools', calls=[dict(tool='query', args=dict(
        programs=list(SIZES), table='metrics', order_by=order_by))]), tools)['calls'][0]
    return [r['program'] for r in tools.execute(call['tool'], call['args'])['rows']]


def test_metrics_sort_by_the_names_the_model_used(metrics):
    for order_by in ('source_lines desc', '-physical_source_lines desc', '-lines', 'line_count DESC'):
        assert ordered(metrics, order_by) == ['B', 'D', 'A', 'C'], order_by
    assert ordered(metrics, 'source_lines asc') == ['C', 'A', 'D', 'B']
    assert ordered(metrics, '-loc') == ['B', 'D', 'A', 'C']               # loc is the analyzer's count


def test_an_unknown_sort_field_lists_the_fields_that_exist(metrics):
    with pytest.raises(ToolError) as raised:
        ordered(metrics, '-complexity')
    message = str(raised.value)
    assert 'Field complexity is unavailable in these rows' in message
    assert 'physical_source_lines' in message and 'mapa_loc' in message and '-physical_source_lines' in message


def test_the_corrected_name_is_saved_and_reported(metrics):
    call = normalize_decision(dict(action='tools', calls=[dict(tool='query', args=dict(
        programs=list(SIZES), table='metrics', order_by='source_lines desc'))]), metrics)['calls'][0]
    result = metrics.execute(call['tool'], call['args'])
    assert result['field_corrections']['source_lines'] == 'physical_source_lines'
    assert metrics.memory['collections'][result['result_id']]['recipe']['args']['order_by'] == '-physical_source_lines'
    assert 'field_corrections' not in metrics.execute('query', dict(programs=list(SIZES), table='metrics',
                                                                    order_by='-mapa_loc'))


def test_requested_and_executed_orderings_match_through_field_words():
    assert same_order('-physical_source_lines', 'source_lines desc')
    assert same_order('-physical_source_lines', '-lines')
    assert same_order('-mapa_loc', '-loc')
    assert not same_order('physical_source_lines', 'source_lines desc')    # direction differs
    assert not same_order('-physical_source_lines', '-loc')                # different measurements
    assert same_order('name', 'name asc') and not same_order('name', '-name')


CALL_ROWS = {'A': [dict(name='X', call_type='CALL', target='X'), dict(name='Y', call_type='CICS LINK', target='Y')],
             'B': [dict(name='X', call_type='CALL', target='X')]}


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B'))

    def rows(self, program, table):
        data = CALL_ROWS.get(program, []) if table == 'calls' else []
        if table == 'metrics':
            data = [dict(mapa_paragraphs=10, source_procedure_paragraphs=12)]
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(data))]

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def test_a_filter_field_is_resolved_and_an_unknown_one_lists_the_fields(calls):
    result = calls.execute('query', dict(programs=['A'], table='calls', where=[dict(field='type', op='eq', value='CALL')]))
    assert [r['name'] for r in result['rows']] == ['X'] and result['field_corrections']['type'] == 'call_type'
    with pytest.raises(ToolError) as raised:
        calls.execute('query', dict(programs=['A'], table='calls', where=[dict(field='zzz', op='eq', value='1')]))
    assert 'Field zzz is unavailable' in str(raised.value) and 'call_type' in str(raised.value)


def test_an_ambiguous_name_is_refused_with_its_choices(calls):
    with pytest.raises(ToolError) as raised:
        calls.execute('query', dict(programs=['A'], table='metrics', order_by='-paragraphs'))
    assert 'It could mean mapa_paragraphs, source_procedure_paragraphs' in str(raised.value)


def test_optional_fields_are_never_corrected(calls):
    result = calls.execute('query', dict(programs=['A'], table='calls',
                                         where=[dict(field='target_kind', op='eq', value='resolved_variable')]))
    assert result['total_matches'] == 0 and 'field_corrections' not in result


def test_a_comparison_field_is_resolved(calls):
    result = calls.execute('compare_programs', dict(table='calls', left_value='A', right_value='B',
                                                    operation='intersection', field='targets'))
    assert [r['name'] for r in result['rows']] == ['X'] and result['field_corrections']['targets'] == 'target'


# --- 14 Dec, 15:01 run ------------------------------------------------------------------

def test_an_early_extension_that_adds_nothing_is_not_used_up():
    budget = Budget(with_extension(300))
    budget.deadline = first = time.monotonic() + 400   # first review with 400 s of the 480 left
    budget.extend_for_answer()                          # nothing added
    assert budget.deadline == first and budget.answer_extended is False
    budget.deadline = time.monotonic() - 1         # investigating ran past the deadline
    before = budget.deadline
    budget.extend_for_answer()
    assert budget.deadline > before + 290 and budget.answer_extended is True


def test_the_reviewer_lists_only_problems_and_claim_checks_only_when_asked():
    plain = InstructionBudget([dict(passed=True, issues=[])])
    review_answer(plain, 'Review.', {'original_question': 'Summarize A.', 'candidate': {}, 'evidence_contracts': []}, [])
    assert 'never list supported or correct claims' in plain.instructions[0]
    assert 'source_claim_checks' not in plain.instructions[0]
    checked = InstructionBudget([dict(passed=True, issues=[], source_claim_checks=[
        dict(check='condition_scope', claim='c', supported=True, reason='r')])])
    review_answer(checked, 'Review.', {'original_question': 'Explain.', 'candidate': {}, 'evidence_contracts': [],
                                       'resolved_request': {'analysis_checks': ['condition_scope']}}, [])
    assert 'In source_claim_checks give one entry per' in checked.instructions[0]


def test_a_list_answer_is_joined_and_outline_words_are_normalized():
    tools_stub = type('T', (), {'evidence': {}})()
    final = normalize_decision(dict(action='final', mode='technical', status='complete', evidence_ids=[],
                                    answer=['A.CBL', 'B.CBL', '3. C.CBL']), tools_stub)
    assert final['answer'] == '- A.CBL\n- B.CBL\n3. C.CBL'
    call = normalize_decision(dict(action='tools', calls=[dict(tool='source_outline', args=dict(
        program='A', verbs=['move', 'exec cics', 'GOTO', 'MOVE']))]), tools_stub)['calls'][0]
    assert call['args']['verbs'] == ['MOVE', 'EXEC']
    call = normalize_decision(dict(action='tools', calls=[dict(tool='source_outline', args=dict(
        program='A', verbs=['GOTO']))]), tools_stub)['calls'][0]
    assert 'verbs' not in call['args']
