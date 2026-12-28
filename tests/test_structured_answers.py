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
ORDER = ['1. PRGBETA — 1,200 physical source lines', '2. PRGDELTA — 700 physical source lines',
         '3. PRGALPHA — 300 physical source lines', '4. PRGGAMMA — 50 physical source lines']


def rank_request(question=RANK, **extra):
    return dict(resolved_question=question, output='list', scope='corpus', limit=None, offset=0,
                order_by='source_lines desc', **extra)


def ranked_lines(answer):
    return [line for line in answer.splitlines() if line[:1].isdigit()]


def test_a_ranking_runs_its_sorted_query_and_is_written_in_order(corpus):
    budget = PhaseBudget([dict(passed=True, issues=[])])
    result = investigate(RANK, AppConfig(), budget=budget, resolved_request=rank_request())
    assert result['status'] == 'complete' and budget.phases == ['collection_scope_review']   # no exploration
    assert ranked_lines(result['answer']) == ORDER
    assert 'All 4, ranked by physical source lines, highest first' in result['answer']
    assert ranking_order_errors((RANK,), result['answer']) == []
    assert any(s.get('structured') == 'ranking' for s in result['trace'])
    assert [s['tool'] for s in result['trace'] if s.get('by') == 'structured_answer'] == ['query']


def test_a_follow_up_ranks_the_programs_its_resolved_question_names(corpus):
    budget = PhaseBudget([dict(passed=True, issues=[])])
    result = investigate('Rank those by source lines, highest first.', AppConfig(), budget=budget,
                         resolved_request=rank_request())
    assert budget.phases == ['collection_scope_review'] and ranked_lines(result['answer']) == ORDER


def test_a_corpus_top_n_ranks_every_program(corpus):
    question = 'Which 2 programs have the most source lines?'
    budget = PhaseBudget([dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), budget=budget,
                         resolved_request=rank_request(question) | {'limit': 2})
    assert ranked_lines(result['answer']) == ORDER[:2] and 'Top 2 of 4' in result['answer']


def test_an_ambiguous_sort_field_is_left_to_the_model(corpus):
    question = 'Rank PRGALPHA and PRGBETA by paragraphs.'
    request = rank_request(question) | {'order_by': '-paragraphs'}
    budget = PhaseBudget([dict(action='final', mode='clarification', status='failed', answer='x', evidence_ids=[])])

    def rows(self, program, table):
        return [dict(mapa_paragraphs=10, source_procedure_paragraphs=12, program=program, _artifact=table,
                     _row_id=f'{program}:{table}:0')]
    import cobol_rag.investigation_tools as tools_module
    original = tools_module.EvidenceTools.rows
    tools_module.EvidenceTools.rows = rows
    try:
        result = investigate(question, AppConfig(), budget=budget, resolved_request=request)
    finally:
        tools_module.EvidenceTools.rows = original
    assert budget.phases[0] == 'decision'
    errors = [s for s in result['trace'] if s.get('by') == 'structured_answer' and s['status'] == 'error']
    assert errors and 'It could mean mapa_paragraphs, source_procedure_paragraphs' in errors[0]['error']


def test_a_rejected_ranking_is_not_run_again(corpus):
    budget = PhaseBudget([dict(passed=False, issues=['wrong scope']),
                          dict(action='final', mode='clarification', status='failed', answer='x', evidence_ids=[])])
    result = investigate(RANK, AppConfig(), budget=budget, resolved_request=rank_request())
    assert budget.phases[:2] == ['collection_scope_review', 'decision']
    assert sum(1 for s in result['trace'] if s.get('by') == 'structured_answer') == 1


def test_an_unsorted_result_is_not_presented_as_a_ranking(corpus):
    question = 'Rank PRGALPHA by source lines.'                     # one program: nothing to run first
    query = dict(tool='query', args=dict(programs=list(SIZES), table='metrics'))
    budget = PhaseBudget([dict(action='tools', calls=[query]),
                          dict(action='final', mode='clarification', status='failed', answer='x', evidence_ids=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=rank_request(question))
    assert 'collection_scope_review' not in budget.phases
    assert not any(s.get('structured') for s in result['trace'])


# --- 14 Dec, 15:01 run ------------------------------------------------------------------

def test_a_follow_up_listing_files_ranks_those_programs_not_the_corpus(corpus):
    question = 'Rank those 3 programs by number of source lines, highest first.'
    resolved = 'Rank PRGALPHA.CBL, PRGGAMMA.CBL and PRGDELTA.CBL by number of source lines, highest first.'
    budget = PhaseBudget([dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), budget=budget,
                         resolved_request=rank_request(resolved) | {'limit': 3})
    assert ranked_lines(result['answer']) == ['1. PRGDELTA — 700 physical source lines',
                                              '2. PRGALPHA — 300 physical source lines',
                                              '3. PRGGAMMA — 50 physical source lines']


def test_files_without_program_names_are_never_a_corpus_top_n(corpus):
    from cobol_rag.investigation_delivery import ranking_programs
    from cobol_rag.investigation_tools import EvidenceTools
    tools = EvidenceTools(AppConfig())
    request = rank_request('Rank NOTHERE.CBL and GONE.CBL by source lines') | {'limit': 10}
    assert ranking_programs(request, 'Rank those 10', tools) is None
    assert ranking_programs(rank_request('Top programs by source lines') | {'limit': 2}, 'x', tools) == list(SIZES)


def test_a_rejected_ranking_does_not_block_the_models_correct_one(corpus):
    question = 'Rank PRGALPHA and PRGBETA by source lines, highest first.'
    query = dict(tool='query', args=dict(programs=['PRGALPHA', 'PRGBETA'], table='metrics',
                                         order_by='-physical_source_lines', where=[dict(field='program', op='in',
                                                                                         value=['PRGALPHA', 'PRGBETA'])]))
    budget = PhaseBudget([dict(passed=False, issues=['wrong scope']), dict(action='tools', calls=[query]),
                          dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=rank_request(question))
    assert budget.phases == ['collection_scope_review', 'decision', 'collection_scope_review']
    assert result['status'] == 'complete'
    assert ranked_lines(result['answer']) == ['1. PRGBETA — 1,200 physical source lines',
                                              '2. PRGALPHA — 300 physical source lines']


def test_program_names_are_recognized_in_file_names(corpus):
    from cobol_rag.investigation_tools import EvidenceTools
    names = {e['name'] for e in EvidenceTools(AppConfig()).mentioned_entities('Compare PRGALPHA.CBL with PRGBETA.cbl.')
             if e['entity_type'] == 'program'}
    assert names == {'PRGALPHA', 'PRGBETA'}


# 16 Dec: "Which of them has the fewest lines?" ranked the whole corpus.

def previous_turn(programs):
    from types import SimpleNamespace
    tools = EvidenceTools(AppConfig())
    tools.execute('query', {'programs': programs, 'table': 'metrics', 'order_by': 'program'})
    return SimpleNamespace(investigation_memory=tools.memory)


def test_which_of_them_ranks_the_previous_answers_programs(corpus):
    state = previous_turn(['PRGALPHA', 'PRGGAMMA', 'PRGDELTA'])
    question = 'Which of them has the fewest source lines?'
    budget = PhaseBudget([dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), state=state, budget=budget,
                         resolved_request=rank_request(question) | {'limit': 1, 'order_by': 'source_lines asc'})
    assert ranked_lines(result['answer']) == ['1. PRGGAMMA — 50 physical source lines']
    assert 'PRGBETA' not in result['answer']


def test_a_back_reference_without_a_previous_list_never_ranks_the_corpus(corpus):
    from cobol_rag.investigation_delivery import ranking_programs
    tools = EvidenceTools(AppConfig())
    request = rank_request('Which of them is largest?') | {'limit': 1}
    assert ranking_programs(request, 'Which of them is largest?', tools) is None


def measure(question, field, operation='value', scope='named'):
    request = dict(resolved_question=question, scope='corpus', output='count', limit=None,
                   measure=field, aggregation=operation, measurement_scope=scope)
    return investigate(question, AppConfig(), budget=PhaseBudget([dict(passed=True, issues=[])]),
                       resolved_request=request)


@pytest.mark.parametrize('size', [0, 1, 9781])
def test_measure_reads_the_field_instead_of_counting_rows(corpus, monkeypatch, size):
    monkeypatch.setitem(SIZES, 'PRGALPHA', size)
    result = measure('What is the line count of PRGALPHA?', 'physical_source_lines')
    assert result['status'] == 'complete', result['trace']
    assert f'{size:,} physical source lines' in result['answer']


def test_measure_sums_all_programs_and_preserves_the_unit(corpus):
    result = measure('Total MAPA LOC in the whole corpus?', 'mapa_loc', 'sum', 'whole_corpus')
    assert '2,170 MAPA LOC' in result['answer']


def test_call_site_maximum_excludes_links_and_keeps_ties(corpus, monkeypatch):
    for program, types in [('PRGALPHA', ['CALL', 'CICSLINK', 'CICSLINK']), ('PRGBETA', ['CALL'])]:
        monkeypatch.setitem(DATA, (program, 'calls'),
                            [dict(call_type=kind, line_start=i + 1) for i, kind in enumerate(types)])
    result = measure('Which has the most CALL statements, PRGALPHA or PRGBETA?', 'CALL', 'maximum')
    assert 'PRGALPHA, PRGBETA — 1 COBOL CALL' in result['answer'], result['trace']


def test_intersection_delivers_only_shared_call_targets(corpus):
    question = 'Which programs are called by both PRGALPHA and PRGBETA?'
    call = dict(tool='compare_programs', args=dict(table='calls', left_value='PRGALPHA',
                                                  right_value='PRGBETA', operation='intersection'))
    budget = PhaseBudget([dict(action='tools', calls=[call]), dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=comparison_request(question))
    assert result['status'] == 'complete', result['trace']
    assert 'SUBY' in result['answer'] and 'SUBX' not in result['answer'] and 'SUBZ' not in result['answer']


def test_cross_program_membership_and_next_page(corpus):
    tools = EvidenceTools(AppConfig())
    first = tools.execute('query', dict(table='copybooks', programs=['PRGALPHA'], limit=1))
    rid = first['result_id']
    shown = tools.execute('shared_elsewhere', dict(result_id=rid, basis='displayed'))
    assert shown['total_matches'] == 0
    shared = tools.execute('shared_elsewhere', dict(result_id=rid, basis='collection'))
    assert [row['name'] for row in shared['rows']] == ['CPYTWO']
    assert {m['program'] for m in shared['rows'][0]['members']} == {'PRGALPHA', 'PRGBETA'}
    second = tools.execute('select', dict(result_id=rid, basis='displayed', offset=1))
    assert [row['name'] for row in second['rows']] == ['CPYTWO']


def test_bare_measurement_has_computed_evidence(corpus):
    result = measure('How many lines does PRGBETA have? Only the count.', 'physical_source_lines')
    assert result['answer'] == '1200', result['trace']


def test_missing_metric_does_not_become_a_zero_or_row_count(corpus):
    from cobol_rag.investigation_delivery import exact_collections, measurement_answer
    tools = EvidenceTools(AppConfig())
    question = 'Number of paragraphs in PRGALPHA?'
    request = dict(resolved_question=question, scope='corpus', output='count', limit=None)
    tools.execute('query', dict(table='metrics', programs=['PRGALPHA'], order_by='program'))
    assert not exact_collections(request, tools, {'PRGALPHA'})
    request.update(measure='source_procedure_paragraphs', aggregation='value', measurement_scope='named')
    assert measurement_answer(question, request, tools, set(), False) is None


def test_rejected_measurement_falls_back_to_investigation(corpus):
    question = 'What is the size of PRGALPHA?'
    budget = PhaseBudget([dict(passed=False, issues=['Ambiguous unit']),
                          dict(action='final', mode='clarification', status='failed',
                               answer='Which size metric?', evidence_ids=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=dict(
        resolved_question=question, scope='corpus', output='count', limit=None,
        measure='physical_source_lines', aggregation='value', measurement_scope='named'))
    assert budget.phases[:2] == ['collection_scope_review', 'decision']
    assert not any(step.get('status') == 'exact_collection_delivered' for step in result['trace'])


def test_followup_intersection_uses_previous_result_in_chat(corpus):
    from types import SimpleNamespace
    tools = EvidenceTools(AppConfig())
    previous = tools.execute('query', dict(table='copybooks', programs=['PRGALPHA']))
    question = 'Which of those copybooks are used elsewhere?'
    call = dict(tool='shared_elsewhere', args=dict(result_id=previous['result_id'], basis='displayed'))
    budget = PhaseBudget([dict(action='tools', calls=[call]), dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), state=SimpleNamespace(investigation_memory=tools.memory),
                         budget=budget, resolved_request=comparison_request(
                             'Which PRGALPHA copybooks are also used by other programs?'))
    assert result['status'] == 'complete', result['trace']
    assert 'CPYTWO' in result['answer'] and 'CPYONE' not in result['answer']


def test_owner_filter_cannot_turn_a_measurement_into_a_record_count(corpus):
    from cobol_rag.investigation_delivery import supports_record_count
    owner = dict(field='program', op='eq', value='PRGALPHA')
    query = dict(tool='query', args=dict(table='metrics', where=[owner]))
    assert not supports_record_count(query)
    assert not supports_record_count(dict(tool='select', args=dict(parent=query)))
    query['args']['where'].append(dict(field='physical_source_lines', op='gt', value=25))
    assert supports_record_count(query)


def test_measurement_cannot_be_substituted_with_another_unit_or_scope(corpus):
    from cobol_rag.investigation import answer_checks
    question = 'What is the line count of PRGALPHA?'
    result = measure(question, 'physical_source_lines')
    request = dict(output='count', measure='physical_source_lines', aggregation='value', measurement_scope='named')
    for wrong in ['PRGALPHA — 300 paragraphs. [E1]', 'Entire corpus — 300 physical source lines. [E1]']:
        changed = dict(result, answer=wrong)
        errors = answer_checks(question, changed, result['tools'], [], request)
        assert any('computed value' in error for error in errors)
