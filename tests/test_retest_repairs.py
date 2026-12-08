"""Repairs from the 4 December retests on the Mac mini. Synthetic evidence, no LLM.

1. The callers result listed all analyzed programs in its relation (43,000-character prompts).
2. The reviewer swapped caller and target for "Which programs call PD1ER?" and a correct,
   approved answer was rejected by the direction check.
3. "How many is that?" about review-flagged copybooks had to list every name, not the total.
4. A reviewer check category nobody requested invalidated the whole review.
5. The source the model and reviewer could see was capped at 10,000 characters even with
   a 32k-token context.
"""
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import (anchor_reviewed_relation, answer_checks, call_review_errors,
                                     question_named_endpoints, review_answer, tool_view)
from cobol_rag.investigation_recovery import cited_source_context, source_preview_chars
from cobol_rag.investigation_tools import EvidenceTools
from test_investigation import FakeBudget
from test_review_candidates_and_step_name import FLAGGED, candidate_for, copybooks, flagged_query  # noqa: F401

PROGRAMS = tuple(f'P{i:03d}' for i in range(60))
CALLS = {'P007': [dict(name='TGT', caller='P007', target='TGT')],
         'P021': [dict(name='TGT', caller='P021', target='TGT')]}


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('TGT', *PROGRAMS))

    def rows(self, program, table):
        data = CALLS.get(program, []) if table == 'calls' else []
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(data))]

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def callers_contracts(tools, result):
    return [{'evidence_id': row['evidence_id'], 'relation': tools.evidence[row['evidence_id']]['relation']}
            for row in result['rows']]


# 1. ------------------------------------------------------------------------

def test_the_model_sees_a_bounded_caller_scope_and_checks_keep_the_full_one(corpus):
    result = corpus.execute('callers', dict(target='TGT'))
    view = tool_view(result, 18000)
    assert len(view['relation']['caller_scope']) == 16
    assert view['relation']['caller_scope_scope']['total'] == 61
    assert len(result['relation']['caller_scope']) == 61                  # the executor result is unchanged
    assert len(corpus.evidence[result['rows'][0]['evidence_id']]['relation']['caller_scope']) == 61


# 2. ------------------------------------------------------------------------

def test_a_swapped_reviewer_relation_is_anchored_to_the_program_the_question_names(corpus):
    result = corpus.execute('callers', dict(target='TGT'))
    contracts = callers_contracts(corpus, result)
    payload = {'original_question': 'Which programs call TGT?', 'evidence_contracts': contracts}
    named = question_named_endpoints(payload)
    assert named['incoming'] == {'TGT'} and named['outgoing'] == set()   # whole-corpus scope names no caller

    swapped = {'direction': 'incoming', 'targets': ['P007', 'P021']}
    assert call_review_errors({'requested_call_relation': swapped}, contracts)   # the 4 Dec rejection
    anchored, replaced = anchor_reviewed_relation(swapped, named)
    assert anchored == {'direction': 'incoming', 'targets': ['TGT']} and replaced == ['P007', 'P021']
    assert call_review_errors({'requested_call_relation': anchored}, contracts) == []


def test_anchoring_never_overrides_a_reviewer_that_names_the_question_entity(corpus):
    result = corpus.execute('callers', dict(target='TGT'))
    named = question_named_endpoints({'original_question': 'Which programs call TGT?',
                                      'evidence_contracts': callers_contracts(corpus, result)})
    outgoing = {'direction': 'outgoing', 'callers': ['TGT']}             # wrong direction, but named
    assert anchor_reviewed_relation(outgoing, named) == (outgoing, None)
    correct = {'direction': 'incoming', 'targets': ['TGT']}
    assert anchor_reviewed_relation(correct, named) == (correct, None)
    two = {'incoming': {'TGT', 'OTHER'}, 'outgoing': set()}              # ambiguous: leave it to the check
    swapped = {'direction': 'incoming', 'targets': ['P007']}
    assert anchor_reviewed_relation(swapped, two) == (swapped, None)


def test_review_answer_returns_the_anchored_relation_and_traces_it(corpus):
    result = corpus.execute('callers', dict(target='TGT'))
    contracts = callers_contracts(corpus, result)
    budget = FakeBudget([dict(passed=True, issues=[],
                              requested_call_relation={'direction': 'incoming', 'targets': ['P007', 'P021']})])
    trace = []
    review = review_answer(budget, 'Review.', {'original_question': 'Which programs call TGT?',
                                               'candidate': {}, 'evidence_contracts': contracts}, trace)
    assert review['requested_call_relation'] == {'direction': 'incoming', 'targets': ['TGT']}
    assert {'reviewer_relation_anchored': {'direction': 'incoming', 'reviewer_subjects': ['P007', 'P021']}} in trace


# 3. ------------------------------------------------------------------------

COUNT = dict(output='count', scope='corpus')


def test_a_count_of_review_flags_needs_the_full_total_not_every_name(copybooks):  # noqa: F811
    result = flagged_query(copybooks)
    total = f'The review artifact flags {len(FLAGGED)} copybooks for PDB305; 12 are not direct inclusions.'
    reasons = answer_checks('How many is that?', candidate_for(result, total), copybooks, [], COUNT)
    assert not [r for r in reasons if r.startswith('Review candidates that are not direct inclusions')]

    words = 'Fourteen copybooks are flagged for PDB305.'
    reasons = answer_checks('How many is that?', candidate_for(result, words), copybooks, [], COUNT)
    assert not [r for r in reasons if r.startswith('Review candidates that are not direct inclusions')]

    subset = 'PDB305 has 2 flagged copybooks.'
    reasons = answer_checks('How many is that?', candidate_for(result, subset), copybooks, [], COUNT)
    flagged = [r for r in reasons if r.startswith('Review candidates that are not direct inclusions')]
    assert flagged and 'state the full total 14' in flagged[0]


def test_a_list_of_review_flags_still_needs_every_name(copybooks):  # noqa: F811
    result = flagged_query(copybooks)
    reasons = answer_checks('Which are flagged?', candidate_for(result, 'The review flags 14 copybooks.'),
                            copybooks, [], dict(output='list', scope='corpus'))
    assert [r for r in reasons if r.startswith('Review candidates that are not direct inclusions')]


# 4. ------------------------------------------------------------------------

CHECKED = {'original_question': 'Explain the conditions.', 'candidate': {}, 'evidence_contracts': [],
           'resolved_request': {'analysis_checks': ['condition_scope']}}


def claim(check, supported):
    return dict(check=check, claim=f'{check} claim', supported=supported, reason=f'{check} reason')


def test_an_unrequested_check_category_does_not_invalidate_the_review():
    budget = FakeBudget([dict(passed=True, issues=[], source_claim_checks=[
        claim('condition_scope', True), claim('storage_effects', False)])])
    trace = []
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), trace)
    assert budget.calls == 1                                              # no second, repair review
    assert review['passed'] is False and 'storage_effects reason' in review['issues']
    assert [c['check'] for c in review['source_claim_checks']] == ['condition_scope']
    assert trace[0] == {'reviewer_extra_checks_dropped': ['storage_effects'], 'unsupported_kept_as_issues': 1}


def test_a_supported_extra_check_is_dropped_without_changing_the_verdict():
    budget = FakeBudget([dict(passed=True, issues=[], source_claim_checks=[
        claim('condition_scope', True), claim('storage_effects', True)])])
    review = review_answer(budget, 'Review.', deepcopy(CHECKED), [])
    assert review['passed'] is True and review['issues'] == []


# 5. ------------------------------------------------------------------------

def test_large_contexts_get_larger_source_windows():
    assert source_preview_chars(32768, 10000, 32000) == 32000
    assert source_preview_chars(16384, 8192, 32000) == 8192


def test_the_reviewer_gets_the_lines_around_each_cited_line():
    tools = EvidenceTools.__new__(EvidenceTools)
    tools.evidence, tools._ids = {}, {}
    ids = {}
    for line in range(1, 201):
        row = dict(program='A', source_file='A.CBL', paragraph='CALC', line=line,
                   text="IF CODE = '1752'" if line == 120 else f'MOVE {line} TO AMOUNT')
        eid = f'E{line}'
        tools.evidence[eid] = row
        ids[line] = eid
    context = cited_source_context(tools, [ids[121]], 10000)
    assert [r['line'] for r in context['rows']] == list(range(115, 128))
    assert any(r['text'] == "IF CODE = '1752'" for r in context['rows'])   # the enclosing condition
    assert context['rows'][0]['evidence_id'] == 'E115' and not context['truncated']
    small = cited_source_context(tools, [ids[121], ids[30]], 600)
    assert small['truncated'] and len(small['rows']) < 26
