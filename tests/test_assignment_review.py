"""Branch scope, validator boundaries and bounded recovery without a live model."""
from types import SimpleNamespace

import pytest

from cobol_rag.investigation_recovery import RetryProgress
from cobol_rag.investigation_review import review_answer, ReviewProtocolError
from cobol_rag.source_review import assignment_paths
from test_investigation import FakeBudget


def sample():
    rows = [
        ('PRICE', "IF OPTION-CODE = 'a'"),
        ('PRICE', 'GO TO FINISH'),
        ('PRICE', 'MOVE 150 TO TOTAL'),
        ('PRICE', 'COMPUTE TOTAL = BASE + TAX'),
        ('FINISH', 'FINISH.'),
    ]
    return SimpleNamespace(evidence={
        f'E{i}': dict(program='DEMO', source_file='X.CBL', paragraph=paragraph, line=i, text=text)
        for i, (paragraph, text) in enumerate(rows, 1)})


def test_forward_jump_proof_links_the_condition_assignment_and_possible_overwrite():
    tools = sample()
    path, = assignment_paths(tools, ['E3'])
    assert path['condition'] == "IF OPTION-CODE = 'a'"
    assert path['jump_id'] == 'E2' and path['destination_id'] == 'E5'
    assert path['assignment_id'] == 'E3' and path['later_write']['evidence_id'] == 'E4'
    assert not assignment_paths(tools, ['E1'])


@pytest.mark.parametrize('eid,change', [('E2', dict(is_comment=True)), ('E5', dict(source_file='Y.CBL')),
                                        ('E3', dict(program='SECOND')), ('E1', dict(line=10)),
                                        ('E5', dict(line=0)), ('E2', dict(text='GO TO A B DEPENDING ON X'))])
def test_unrelated_or_incomplete_rows_cannot_establish_a_bypass(eid, change):
    tools = sample()
    tools.evidence[eid].update(change)
    assert not assignment_paths(tools, ['E3'])


@pytest.mark.parametrize('supported', [True, False])
def test_review_supplements_only_the_missing_guard(supported):
    payload = dict(evidence_contracts=[], assignment_paths=assignment_paths(sample(), ['E3']))
    check = dict(check='condition_scope', supported=True, claim='Conditional assignment', reason='Assignment E3.')
    extra = dict(check, condition_id='E1', supported=supported, reason='Checked bypass.')
    budget = FakeBudget([dict(passed=True, issues=[], source_claim_checks=[check]),
                         dict(source_claim_checks=[extra])])
    result = review_answer(budget, 'Review', payload, [])
    assert budget.calls == 2 and result['passed'] is supported
    assert supported or result['repair'] == 'answer'


def test_repeated_missing_guard_is_a_protocol_failure():
    payload = dict(evidence_contracts=[], assignment_paths=assignment_paths(sample(), ['E3']))
    check = dict(check='condition_scope', supported=True, claim='Conditional assignment', reason='E1 mentioned.')
    budget = FakeBudget([dict(passed=True, issues=[], source_claim_checks=[check]),
                         dict(source_claim_checks=[check])])
    with pytest.raises(ReviewProtocolError, match='Missing bypass'):
        review_answer(budget, 'Review', payload, [])


def test_rejection_can_be_repaired_without_collection_metadata_but_approval_cannot():
    payload = dict(evidence_contracts=[], verified_collections=[{}, {}], resolved_request=dict(output='list'))
    reject = dict(passed=False, issues=['Missing second group.'])
    assert review_answer(FakeBudget([reject]), 'Review', payload, [])['passed'] is False
    with pytest.raises(ReviewProtocolError):
        review_answer(FakeBudget([dict(passed=True, issues=[])] * 2), 'Review', payload, [])


def test_retry_limit_applies_to_paraphrases_and_resets_with_new_evidence():
    retry = RetryProgress()
    assert not retry.repeated_rejection(dict(answer='One'), ['a', 'b'], 2)
    assert not retry.repeated_rejection(dict(answer='Two'), ['b', 'a'], 2)
    assert retry.repeated_rejection(dict(answer='Three'), ['a', 'b'], 2)
    retry.evidence_advanced()
    assert not retry.repeated_rejection(dict(answer='Three'), ['a', 'b'], 3)


def test_operation_scan_keeps_embedded_sql_and_cics_verbs_out_of_file_io():
    from cobol_rag.investigation_tools import source_operations
    source = ['EXEC', 'SQL', 'DELETE FROM T', 'END-EXEC.', 'EXEC CICS', 'READ FILE(X)',
              'END-EXEC', 'EXEC SQL INCLUDE HOST END-EXEC.', 'OPEN INPUT INPUT-FILE',
              'READ INPUT-FILE', 'WRITE DISABLED', 'DISPLAY "EXEC CICS"', 'FILE STATUS IS IO-CODE.']
    rows = [dict(source_file='A.CBL', line=i, text=text, is_comment=i == 11)
            for i, text in enumerate(source, 1)]
    found = list(source_operations(rows))
    assert [(row['operation'], row['line'], row['line_end']) for row in found] == [
        ('EXEC SQL', 1, 2), ('EXEC CICS', 5, 5), ('EXEC SQL INCLUDE', 8, 8),
        ('OPEN', 9, 9), ('READ', 10, 10), ('FILE STATUS', 13, 13)]


def test_failure_reports_observed_stop_and_recovery_without_raw_errors():
    from cobol_rag.investigation_delivery import failure_summary
    trace = [{'status': 'stopped_deadline'}, {'status': 'partial_synthesis_rejected', 'error': 'private'}]
    text = failure_summary(trace, 4, 2, 8)
    assert 'time limit' in text and 'partial answer' in text and 'private' not in text
    assert 'records collected: 8' in text
    assert 'time limit' not in failure_summary([], 1, 0, 0)
