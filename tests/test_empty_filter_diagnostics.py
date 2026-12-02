"""An empty filtered result must say whether the filters or the data emptied it.

A model that filters on a bare name ("PDHADR00") when the corpus records the
qualified form ("PDADDRE1.PDHADR00") gets zero rows and, without a hint, can
only conclude that nothing exists. These tests use small synthetic evidence and
no LLM.
"""
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import answer_checks, collection_contracts, investigate, tool_view
from cobol_rag.investigation_delivery import exact_collections, render_collection
from cobol_rag.investigation_tools import EvidenceTools
from test_investigation import FakeBudget

QUALIFIED = [
    dict(job='PDADDRE1', step='PDADDRE1.PDHADR00', program='PDHADR00', source_file='PDADDRE1.JCL'),
    dict(job='PDADDRE1', step='PDADDRE1.PDHADR01', program='PDHADR00', source_file='PDADDRE1.JCL'),
]
BARE_STEP_FILTERS = [dict(field='job', op='eq', value='PDADDRE1'),
                     dict(field='step', op='eq', value='PDHADR00')]


@pytest.fixture
def jcl(monkeypatch):
    """Return a factory building EvidenceTools over the given linked JCL steps."""
    def make(steps):
        monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('PDHADR00',))
        rows = [dict(step, name=f"{step['job']}/{step['step']}", _artifact='jcl.file_io.json', _row_id=f'R{i}')
                for i, step in enumerate(deepcopy(steps))]
        monkeypatch.setattr(EvidenceTools, 'rows', lambda self, program, table: deepcopy(rows))
        monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {
            'content': {'known_jobs': ['PDADDRE1'] if steps else [], 'matching_steps': deepcopy(rows)}})
        return EvidenceTools(AppConfig())
    return make


def query(tools, where):
    return tools.execute('query', dict(programs=['PDHADR00'], table='jcl_steps', where=where))


def test_unmatched_filter_value_reports_the_recorded_spelling(jcl):
    tools = jcl(QUALIFIED)
    result = query(tools, BARE_STEP_FILTERS)
    assert result['total_matches'] == 0
    diagnostics = result['filter_diagnostics']
    assert diagnostics['unfiltered_total'] == 2
    assert [(f['field'], f['matching_rows']) for f in diagnostics['filters']] == [('job', 2), ('step', 0)]
    assert diagnostics['unmatched_filters'] == [
        dict(field='step', value='PDHADR00', similar_values=['PDADDRE1.PDHADR00'])]
    # The reviewer and the answer checks read the registered collection evidence.
    assert tools.evidence[result['collection_evidence_id']]['filter_diagnostics'] == diagnostics


def test_genuinely_absent_value_offers_no_similar_values(jcl):
    result = query(jcl(QUALIFIED), [dict(field='step', op='eq', value='NOSUCH')])
    assert result['total_matches'] == 0
    assert result['filter_diagnostics']['unfiltered_total'] == 2
    assert result['filter_diagnostics']['unmatched_filters'] == []


def test_empty_table_says_the_filters_did_not_cause_the_empty_result(jcl):
    result = query(jcl([]), BARE_STEP_FILTERS)
    assert result['total_matches'] == 0
    assert result['filter_diagnostics']['unfiltered_total'] == 0
    assert 'did not cause' in result['filter_diagnostics']['conclusion']


def test_nonempty_and_unfiltered_results_carry_no_diagnostics(jcl):
    tools = jcl(QUALIFIED)
    assert 'filter_diagnostics' not in query(tools, [dict(field='step', op='eq', value='PDADDRE1.PDHADR00')])
    assert 'filter_diagnostics' not in tools.execute('query', dict(programs=['PDHADR00'], table='jcl_steps'))


def test_model_facing_preview_keeps_the_diagnostics(jcl):
    result = query(jcl(QUALIFIED), BARE_STEP_FILTERS)
    assert tool_view(result)['filter_diagnostics']['unmatched_filters']


def test_reviewer_sees_the_diagnostics_in_the_collection_contract(jcl):
    tools = jcl(QUALIFIED)
    result = query(tools, BARE_STEP_FILTERS)
    contract = collection_contracts(tools, [result['collection_evidence_id']])[0]
    assert contract['filter_diagnostics']['unmatched_filters'][0]['similar_values'] == ['PDADDRE1.PDHADR00']


def candidate_for(result, answer, status='partial'):
    return dict(answer=answer, mode='technical', status=status, evidence_ids=[result['collection_evidence_id']])


MISSING_REASON = 'Empty result may reflect a mis-specified filter'


def test_missing_evidence_claim_is_rejected_when_a_recorded_spelling_exists(jcl):
    tools = jcl(QUALIFIED)
    result = query(tools, BARE_STEP_FILTERS)
    for status in ('partial', 'complete'):
        reasons = answer_checks('Which dataset is on DD PDSM101 in step PDHADR00?',
                                candidate_for(result, 'The evidence does not contain that DD statement.', status),
                                tools, [], dict(output='summary'))
        assert any(reason.startswith(MISSING_REASON) for reason in reasons), (status, reasons)


def test_answer_that_names_the_recorded_spelling_is_accepted(jcl):
    tools = jcl(QUALIFIED)
    result = query(tools, BARE_STEP_FILTERS)
    answer = 'No step named PDHADR00 matched exactly; the recorded step is PDADDRE1.PDHADR00 and was not inspected.'
    reasons = answer_checks('Which dataset is on DD PDSM101 in step PDHADR00?',
                            candidate_for(result, answer), tools, [], dict(output='summary'))
    assert not any(reason.startswith(MISSING_REASON) for reason in reasons), reasons


def test_legitimate_absence_is_not_rejected(jcl):
    tools = jcl(QUALIFIED)
    result = query(tools, [dict(field='step', op='eq', value='NOSUCH')])
    reasons = answer_checks('Is step NOSUCH recorded?', candidate_for(result, 'No step NOSUCH is recorded.'),
                            tools, [], dict(output='summary'))
    assert not any(reason.startswith(MISSING_REASON) for reason in reasons), reasons


def test_exact_empty_collection_names_the_recorded_spelling(jcl):
    tools = jcl(QUALIFIED)
    query(tools, BARE_STEP_FILTERS)
    request = dict(resolved_question='List steps.', scope='corpus', output='list', limit=None,
                   collection_semantics='inventory')
    [selection] = exact_collections(request, tools, set())
    rendered = render_collection(selection, 'list')
    assert 'PDADDRE1.PDHADR00' in rendered and 'matched no row exactly' in rendered


class RecordingBudget(FakeBudget):
    maximum = 8

    def __init__(self, responses):
        super().__init__(responses)
        self.instructions = []

    def call(self, system, *args, **kwargs):
        self.instructions.append(system)
        return super().call(system, *args, **kwargs)


def test_rejected_missing_claim_forces_a_fresh_retrieval_that_succeeds(jcl):
    jcl(QUALIFIED)  # Patches the evidence tables that investigate() builds its own tools over.
    wrong = dict(tool='query', args=dict(programs=['PDHADR00'], table='jcl_steps', where=BARE_STEP_FILTERS))
    right = dict(tool='query', args=dict(programs=['PDHADR00'], table='jcl_steps',
                                        where=[dict(field='job', op='eq', value='PDADDRE1')]))
    budget = RecordingBudget([
        dict(action='tools', calls=[wrong]),
        dict(action='final', answer='The evidence does not contain that DD statement. [E1]',
             mode='technical', status='partial', evidence_ids=['E1']),
        dict(action='tools', calls=[right]),
        dict(action='final', answer='Step PDADDRE1.PDHADR00 of job PDADDRE1 is recorded [E3].',
             mode='technical', status='complete', evidence_ids=['E2', 'E3']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('Which step PDHADR00 runs in job PDADDRE1?', AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question='Which step PDHADR00 runs in job PDADDRE1?',
                                               output='other', limit=None))
    assert result['status'] == 'complete', result['trace']
    assert any(MISSING_REASON in ' '.join(step.get('validation_errors', [])) for step in result['trace'])
    assert 'RECOVERY: The answer failed evidence review' in budget.instructions[2]
