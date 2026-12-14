"""Step 3 (14 Dec): the system writes rankings and two-program comparisons from the executed
results; the model only checks the scope. Synthetic programs, no LLM."""
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import investigate, ranking_order_errors
from cobol_rag.investigation_tools import EvidenceTools
from test_investigation import FakeBudget

DATA = {
    ('PRGALPHA', 'calls'): [dict(name='SUBX', caller='PRGALPHA', target='SUBX'),
                            dict(name='SUBY', caller='PRGALPHA', target='SUBY')],
    ('PRGBETA', 'calls'): [dict(name='SUBY', caller='PRGBETA', target='SUBY'),
                           dict(name='SUBZ', caller='PRGBETA', target='SUBZ')],
    ('PRGALPHA', 'copybooks'): [dict(name='CPYONE', copybook='CPYONE'), dict(name='CPYTWO', copybook='CPYTWO')],
    ('PRGBETA', 'copybooks'): [dict(name='CPYTWO', copybook='CPYTWO'), dict(name='CPYTRE', copybook='CPYTRE')],
}
SIZES = {'PRGALPHA': 300, 'PRGBETA': 1200, 'PRGGAMMA': 50, 'PRGDELTA': 700}


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: tuple(SIZES))

    def rows(self, program, table):
        data = DATA.get((program, table), [])
        if table == 'metrics':
            data = [dict(physical_source_lines=SIZES[program], mapa_loc=SIZES[program] - 20)]
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(data))]

    monkeypatch.setattr(EvidenceTools, 'rows', rows)


class PhaseBudget(FakeBudget):
    maximum = 12

    def __init__(self, responses):
        super().__init__(responses)
        self.phases = []

    def call(self, system, payload=None, *args, phase='decision', **kwargs):
        self.phases.append(phase)
        return super().call(system, payload, *args, phase=phase, **kwargs)


COMPARE = 'Compare PRGALPHA and PRGBETA: shared and exclusive calls and copybooks.'


def comparison_request(question=COMPARE):
    return dict(resolved_question=question, output='list', scope='corpus', limit=None, offset=0,
                collection_semantics='set_comparison')


def test_a_comparison_is_written_by_the_system_without_an_investigation_call(corpus):
    budget = PhaseBudget([dict(passed=True, issues=[])])
    result = investigate(COMPARE, AppConfig(), budget=budget, resolved_request=comparison_request())
    assert result['status'] == 'complete' and budget.phases == ['collection_scope_review']
    answer = result['answer']
    calls, copybooks = answer.split('Copybooks')
    assert '- Shared (1): SUBY' in calls and '- Only in PRGALPHA (1): SUBX' in calls and '- Only in PRGBETA (1): SUBZ' in calls
    assert '- Shared (1): CPYTWO' in copybooks and 'Only in PRGALPHA (1): CPYONE' in copybooks
    assert 'Only in PRGBETA (1): CPYTRE' in copybooks
    assert len(result['evidence_ids']) == 6
    assert any(s.get('structured') == 'comparison' for s in result['trace'])
    assert sum(1 for s in result['trace'] if s.get('by') == 'structured_answer') == 6


def test_a_rejected_scope_falls_back_to_the_model(corpus):
    budget = PhaseBudget([dict(passed=False, issues=['The user also asked for an explanation.']),
                          dict(action='final', mode='clarification', status='failed', answer='Unclear.',
                               evidence_ids=[])])
    investigate(COMPARE, AppConfig(), budget=budget, resolved_request=comparison_request())
    assert budget.phases[:2] == ['collection_scope_review', 'decision']


def test_a_shared_only_question_is_not_turned_into_a_full_comparison(corpus):
    question = 'Which copybooks appear in both PRGALPHA and PRGBETA?'
    budget = PhaseBudget([dict(action='final', mode='clarification', status='failed', answer='x', evidence_ids=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=comparison_request(question))
    assert budget.phases[0] == 'decision'
    assert not any(s.get('by') == 'structured_answer' for s in result['trace'])


RANK = 'Rank PRGALPHA, PRGBETA, PRGGAMMA and PRGDELTA by number of source lines, highest first.'


def test_a_ranking_is_written_in_order_from_the_sorted_result(corpus):
    query = dict(tool='query', args=dict(programs=list(SIZES), table='metrics', order_by='source_lines desc'))
    budget = PhaseBudget([dict(action='tools', calls=[query]), dict(passed=True, issues=[])])
    request = dict(resolved_question=RANK, output='list', scope='corpus', limit=None, offset=0,
                   order_by='source_lines desc')
    result = investigate(RANK, AppConfig(), budget=budget, resolved_request=request)
    assert result['status'] == 'complete' and budget.phases == ['decision', 'collection_scope_review']
    lines = [line for line in result['answer'].splitlines() if line[:1].isdigit()]
    assert lines == ['1. PRGBETA — 1,200 physical source lines', '2. PRGDELTA — 700 physical source lines',
                     '3. PRGALPHA — 300 physical source lines', '4. PRGGAMMA — 50 physical source lines']
    assert 'All 4, ranked by physical source lines, highest first' in result['answer']
    assert ranking_order_errors((RANK,), result['answer']) == []
    assert any(s.get('structured') == 'ranking' for s in result['trace'])


def test_an_unsorted_result_is_not_presented_as_a_ranking(corpus):
    query = dict(tool='query', args=dict(programs=list(SIZES), table='metrics'))
    budget = PhaseBudget([dict(action='tools', calls=[query]),
                          dict(action='final', mode='clarification', status='failed', answer='x', evidence_ids=[])])
    request = dict(resolved_question=RANK, output='list', scope='corpus', limit=None, offset=0,
                   order_by='source_lines desc')
    result = investigate(RANK, AppConfig(), budget=budget, resolved_request=request)
    assert 'collection_scope_review' not in budget.phases
    assert not any(s.get('structured') for s in result['trace'])
