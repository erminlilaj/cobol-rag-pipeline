"""Cross-turn scope probes. Approving model responses deliberately provide no safety net."""
from types import SimpleNamespace
import json

import pytest

from cobol_rag.answer_key import AMBIGUOUS, Expectation, check_answer
from cobol_rag.chat_benchmark import resume_plan
from cobol_rag.config import AppConfig
from cobol_rag.investigation import investigate
from cobol_rag.investigation_tools import EvidenceTools
from cobol_rag.program_focus import previous_programs, resolve_focus, scope_errors
from test_structured_answers import corpus, DATA, PhaseBudget, previous_turn, rank_request, SIZES

PAIR = ['PRGALPHA', 'PRGGAMMA']
OTHER = ['PRGBETA', 'PRGDELTA']
YES = dict(passed=True, issues=[])


def measure(state, question='Which one has the most lines?', names=(), op='maximum'):
    request = dict(scope='corpus', output='count', resolved_question=question+' '+' '.join(names),
                   measure='physical_source_lines', aggregation=op, measurement_scope='named')
    return investigate(question, AppConfig(), state=state, budget=PhaseBudget([YES]), resolved_request=request)


def next_state(result):
    assert result['status'] == 'complete', result['trace']
    return SimpleNamespace(investigation_memory=result['tools'].memory)


def test_outgoing_uses_targets_not_owner(corpus, monkeypatch):
    tools = EvidenceTools(AppConfig())
    monkeypatch.setitem(DATA, ('PRGALPHA','calls'), [
        dict(target=p, name=p, caller='PRGALPHA') for p in OTHER])
    tools.execute('query', dict(table='calls', programs=['PRGALPHA']))
    state = SimpleNamespace(investigation_memory=tools.memory)
    assert previous_programs(tools) == OTHER
    for names in ([], OTHER):
        result = measure(state, 'Which of them has the most lines?', names)
        assert result['status'] == 'complete' and 'PRGBETA' in result['answer']


def test_incoming_and_unresolved_targets(corpus, monkeypatch):
    tools = EvidenceTools(AppConfig())
    for name in PAIR:
        monkeypatch.setitem(DATA, (name, 'calls'), [dict(target='PRGBETA', name='PRGBETA', caller=name)])
    tools.execute('query', dict(table='calls', programs=PAIR, where=[dict(field='target', op='eq', value='PRGBETA')]))
    assert previous_programs(tools) == PAIR
    monkeypatch.setitem(DATA, ('PRGALPHA','calls'), [
        dict(target='PRGBETA', name='PRGBETA', caller='PRGALPHA', target_kind='unresolved_variable')])
    tools.execute('query', dict(table='calls', programs=['PRGALPHA']))
    assert previous_programs(tools) is None


def test_failed_turn_blocks_inheritance_but_explicit_names_change_topic(corpus):
    state = previous_turn(PAIR)
    state.investigation_memory['unresolved_turn'] = dict(question='Compare PRGBETA and PRGDELTA')
    for names in ([], PAIR, OTHER):
        result = measure(state, names=names)
        assert result['status'] == 'failed' and not result['evidence_ids']
    explicit = measure(state, 'Which of these programs is biggest: PRGBETA, PRGDELTA?')
    assert explicit['status'] == 'complete' and 'PRGBETA' in explicit['answer']


def test_singular_detour_preserves_only_a_related_plural_scope(corpus):
    state = next_state(measure(previous_turn(PAIR), 'Lines of PRGALPHA?', op='value'))
    assert previous_programs(EvidenceTools(AppConfig(),state.investigation_memory)) == PAIR
    assert 'PRGGAMMA' in measure(state, 'Which of them has the fewest lines?', PAIR, 'minimum')['answer']
    different = next_state(measure(state, 'Lines of PRGBETA?', op='value'))
    assert previous_programs(EvidenceTools(AppConfig(),different.investigation_memory)) == ['PRGBETA']


@pytest.mark.parametrize('wording', ['Which one has the most lines?', 'Which of them is biggest?'])
def test_resolver_cannot_swap_programs(corpus, wording):
    assert measure(previous_turn(PAIR), wording, OTHER)['status'] != 'complete'


@pytest.mark.parametrize('programs', [OTHER, list(SIZES), PAIR[:1]])
def test_reviewer_cannot_approve_wrong_ranking_retry(corpus, programs):
    query = dict(tool='query', args=dict(programs=programs, table='metrics', order_by='-physical_source_lines'))
    budget = PhaseBudget([dict(passed=False,issues=['retry']),dict(action='tools',calls=[query]),YES])
    result = investigate('Rank them by lines', AppConfig(), state=previous_turn(PAIR), budget=budget,
                         resolved_request=rank_request('Rank PRGALPHA and PRGGAMMA by lines'))
    assert result['status'] != 'complete'
    assert budget.phases.count('collection_scope_review') == 1


def test_partial_support_must_stay_inside_subjects(corpus):
    tools = EvidenceTools(AppConfig(), previous_turn(PAIR).investigation_memory)
    request = rank_request('Rank PRGALPHA and PRGGAMMA')
    tools.program_focus = resolve_focus(tools, 'Rank those', request)
    candidate = dict(mode='technical',status='partial',answer='Partial findings')
    assert scope_errors(tools,candidate,[dict(program='PRGBETA')],request)
    assert not scope_errors(tools,candidate,[dict(program='PRGALPHA')],request)


@pytest.mark.parametrize('answer', ['There is no evidence that NOPGM exists in the corpus',
                                   'NOPGM is in neither the registry nor the corpus'])
def test_uncertain_absence_is_manual(answer):
    assert check_answer(Expectation(absent='NOPGM'), answer) == [AMBIGUOUS]


def test_resume_checks_model(tmp_path):
    case = dict(id='1', session=1, question='Q', turn=1)
    report = tmp_path / 'old'
    report.write_text(json.dumps(dict(case, status='complete', elapsed_ms=1, running_commit='abc', model='old')))
    with pytest.raises(ValueError,match='model'):
        resume_plan([case],report,'abc','new')


def test_resume_preserves_known_http_errors_but_never_unknown_outcomes(tmp_path):
    case = dict(id='1', session=1, question='Q', turn=1)
    report = tmp_path / 'old'
    error = dict(case, status='failed', elapsed_ms=None, http_status=400, run_commit='abc', run_model='test')
    report.write_text(json.dumps(error))
    assert resume_plan([case],report,'abc','test') == ([error],[])
    report.write_text(json.dumps(dict(error,status='unresolved')))
    assert resume_plan([case],report,'abc','test') == ([],[case])


def test_count_snapshots_all_rows_even_if_evidence_preview_is_short(corpus):
    q = 'How many programs have more than 100 lines?'
    call = dict(tool='query', args=dict(programs=list(SIZES), table='metrics', limit=2, order_by='program',
                where=[dict(field='physical_source_lines', op='gt', value=100)]))
    result = investigate(q, AppConfig(), budget=PhaseBudget([dict(action='tools', calls=[call]), YES]),
                         resolved_request=dict(resolved_question=q, scope='corpus', output='count'))
    state = next_state(result)
    assert previous_programs(EvidenceTools(AppConfig(), state.investigation_memory)) == [
        'PRGALPHA', 'PRGBETA', 'PRGDELTA']


def test_singular_pronoun_after_description_winner_and_detour(corpus):
    from cobol_rag.program_focus import remember_programs
    tools = EvidenceTools(AppConfig())
    exchange = remember_programs(tools, dict(status='complete'), 'What does PRGALPHA do?')
    state = SimpleNamespace(investigation_memory={'last_exchange': exchange})
    winner = next_state(measure(previous_turn(PAIR), names=PAIR))
    for source in (state, winner):
        reply = measure(source, 'How many lines does it have?', ['PRGALPHA'], 'value')
        assert reply['status'] == 'complete' and '300' in reply['answer']
        assert measure(source, 'How many lines does it have?', ['PRGBETA'], 'value')['status'] != 'complete'
    first = measure(previous_turn(PAIR), 'How many lines does the first have?', ['PRGALPHA'], 'value')
    assert first['status'] == 'complete' and '300' in first['answer']


def test_both_features_are_not_two_programs(corpus):
    q = 'Which program using both CICS and SQL has the most lines?'
    state = previous_turn(PAIR)
    assert measure(state, q)['status'] != 'complete'
    result = investigate(q, AppConfig(), state=state, budget=PhaseBudget([YES]),
                         resolved_request=rank_request(q) | {'limit': 1})
    assert result['status'] != 'complete'


def test_multiple_outgoing_results_retain_targets(corpus, monkeypatch):
    from cobol_rag.program_focus import remember_programs
    tools = EvidenceTools(AppConfig())
    ids = []
    for owner in PAIR:
        monkeypatch.setitem(DATA, (owner, 'calls'), [dict(target=name, name=name, caller=owner) for name in OTHER])
        ids.append(tools.execute('query', dict(table='calls',programs=[owner]))['collection_evidence_id'])
    exchange = remember_programs(tools, dict(status='complete', evidence_ids=ids), 'Who do PRGALPHA and PRGGAMMA call?')
    assert exchange['plural_programs'] == OTHER
    state = SimpleNamespace(investigation_memory={'last_exchange': exchange})
    assert 'PRGBETA' in measure(state, 'Which of them has the most lines?')['answer']


def test_reference_type_and_explicit_addition(corpus):
    state = previous_turn(PAIR)
    tools = EvidenceTools(AppConfig(),state.investigation_memory)
    request = dict(output='list',order_by='name')
    q = 'Which of those copybooks are used elsewhere?'
    tools.memory['unresolved_turn'] = dict(question='unrelated')
    assert not resolve_focus(tools, q, request).blocked
    q = 'Rank them together with PRGBETA by lines'
    result = investigate(q, AppConfig(), state=state, budget=PhaseBudget([YES]),
                         resolved_request=rank_request('Rank PRGALPHA, PRGGAMMA and PRGBETA by lines'))
    assert result['status'] == 'complete'
    assert all(name in result['answer'] for name in PAIR + ['PRGBETA'])
    assert 'PRGDELTA' not in result['answer']


def test_non_metric_owner_swap_is_rejected(corpus):
    tools = EvidenceTools(AppConfig(), previous_turn(PAIR).investigation_memory)
    request = dict(output='list',resolved_question='What copybooks does PRGBETA use?')
    tools.program_focus = resolve_focus(tools,'What copybooks do those programs use?',request)
    candidate = dict(mode='technical',status='complete',answer='Books')
    assert scope_errors(tools,candidate,[dict(programs=OTHER)],request)
    assert not scope_errors(tools,candidate,[dict(programs=PAIR)],request)


def test_target_filter_can_have_named_callers_outside_target(corpus):
    tools = EvidenceTools(AppConfig(), previous_turn(PAIR).investigation_memory)
    request = dict(output='list', call_relation={'direction': 'outgoing'})
    tools.program_focus = resolve_focus(tools, 'Which of them calls PRGBETA?', request)
    assert tools.program_focus.names == tuple(PAIR)
    answer = dict(mode='technical',status='complete',answer='They both call PRGBETA')
    relation = dict(direction='incoming_to_target',caller_scope=PAIR,
                    target_filters=[dict(field='target',op='eq',value='PRGBETA')])
    assert not scope_errors(tools,answer,[dict(relation=relation)],request)
    assert scope_errors(tools,answer,[dict(relation=dict(relation,caller_scope=OTHER))],request)


def test_copybook_list_preserves_singular_owner_for_measurement(corpus):
    q = 'Which copybooks does PRGALPHA use?'
    call = dict(tool='query', args=dict(programs=['PRGALPHA'], table='copybooks'))
    result = investigate(q, AppConfig(), budget=PhaseBudget([dict(action='tools', calls=[call]), YES]),
                         resolved_request=dict(resolved_question=q, scope='corpus', output='list',
                                               collection_semantics='inventory'))
    state = next_state(result)
    assert previous_programs(EvidenceTools(AppConfig(),state.investigation_memory)) is None
    reply = measure(state, 'How many lines does it have?', ['PRGALPHA'], 'value')
    assert reply['status'] == 'complete' and '300 physical source lines' in reply['answer']


def test_combined_operations_require_evidence_for_same_program(corpus):
    tools = EvidenceTools(AppConfig())
    q = 'Which program using both CICS and SQL has the most lines?'
    tools.program_focus = resolve_focus(tools, q, {})
    rows = [dict(_artifact='verified_measurement',values={'PRGALPHA':300}),
            dict(program='PRGALPHA',operation='EXEC CICS'),dict(program='PRGBETA',operation='EXEC SQL')]
    candidate = dict(mode='technical',status='complete')
    assert scope_errors(tools,candidate,rows,{})
    rows.append(dict(program='PRGALPHA',operation='EXEC SQL'))
    assert not scope_errors(tools,candidate,rows,{})
