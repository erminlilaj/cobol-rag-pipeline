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
