"""16 December run: five answers died as review_protocol_invalid. Synthetic data, no LLM.

1. The reviewer added a field nobody asked for (an "evidence" note) beside a valid verdict.
2. A rejection came back with stated issues but without (or with empty) claim checks.
A rejection with issues is a complete verdict; only approval needs per-claim checks.
"""
from copy import deepcopy

import pytest

from cobol_rag.investigation import review_answer
from cobol_rag.investigation_protocol import drop_unknown_fields
from test_investigation import FakeBudget

CHECKED = {'original_question': 'Explain the conditions.', 'candidate': {}, 'evidence_contracts': [],
           'resolved_request': {'analysis_checks': ['condition_scope']}}
PLAIN = {'original_question': 'What does PROGA do?', 'candidate': {}, 'evidence_contracts': []}


def claim(supported, **extra):
    return dict(check='condition_scope', claim='a claim', supported=supported, reason='line 10', **extra)


def test_an_extra_top_level_field_is_dropped_and_the_verdict_kept():
    budget = FakeBudget([dict(passed=True, issues=[], evidence='E1 shows it',
                              source_claim_checks=[claim(True)])])
    trace = []
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), trace)
    assert budget.calls == 1
    assert review['passed'] is True and 'evidence' not in review
    assert {'reviewer_unknown_fields_dropped': ['evidence']} in trace


def test_an_extra_field_inside_a_claim_check_is_dropped():
    budget = FakeBudget([dict(passed=False, issues=['Wrong polarity.'],
                              source_claim_checks=[claim(False, evidence='E2')])])
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), [])
    assert budget.calls == 1
    assert review['passed'] is False and 'Wrong polarity.' in review['issues']


def test_an_extra_field_without_analysis_checks_is_dropped():
    budget = FakeBudget([dict(passed=False, issues=['Overclaims.'], repair='answer', notes='x')])
    review = review_answer(budget, 'Review.', deepcopy(PLAIN), [])
    assert budget.calls == 1 and review['issues'] == ['Overclaims.']


@pytest.mark.parametrize('checks', [None, []])
def test_a_rejection_without_claim_checks_is_still_a_rejection(checks):
    reply = dict(passed=False, issues=['The answer claims a loop the source does not show.'], repair='answer')
    if checks is not None:
        reply['source_claim_checks'] = checks
    budget = FakeBudget([reply])
    trace = []
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), trace)
    assert budget.calls == 1                                    # no protocol repair call
    assert review['passed'] is False and review['repair'] == 'answer'
    assert {'reviewer_rejection_without_claim_checks': True} in trace


def test_an_approval_still_needs_claim_checks():
    budget = FakeBudget([dict(passed=True, issues=[]),
                         dict(passed=True, issues=[], source_claim_checks=[claim(True)])])
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), [])
    assert budget.calls == 2 and review['passed'] is True


def test_a_rejection_with_no_stated_issue_still_needs_checks():
    budget = FakeBudget([dict(passed=False, issues=['  ']),
                         dict(passed=False, issues=['Unsupported.'], source_claim_checks=[claim(False)])])
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), [])
    assert budget.calls == 2 and review['passed'] is False


def test_drop_unknown_fields_leaves_open_schemas_alone():
    schema = {'type': 'object', 'properties': {'a': {'type': 'object'}}, 'additionalProperties': False}
    value, dropped = drop_unknown_fields({'a': {'free': 1}, 'b': 2}, schema)
    assert value == {'a': {'free': 1}} and dropped == ['b']
