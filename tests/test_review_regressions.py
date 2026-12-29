"""Independent review regressions with synthetic programs and reviewer responses."""
import pytest
from test_structured_answers import corpus, previous_turn, PhaseBudget
from cobol_rag.investigation import investigate
from cobol_rag.config import AppConfig
from cobol_rag.answer_key import check_answer, Expectation


def test_previous_subset_cannot_be_expanded_by_bad_resolution(corpus):
    q = 'Which of them has the most lines?'
    result = investigate(q, AppConfig(), state=previous_turn(['PRGALPHA', 'PRGGAMMA']),
                         budget=PhaseBudget([dict(passed=True, issues=[])]),
                         resolved_request=dict(resolved_question=q, scope='corpus', output='count',
                                               measure='physical_source_lines', aggregation='maximum',
                                               measurement_scope='whole_corpus'))
    assert result['status'] != 'complete' or 'PRGBETA' not in result['answer']


def test_registry_negation_must_refer_to_existence():
    assert check_answer(Expectation(absent='UNKNOWNPROG'), 'UNKNOWNPROG exists. It has no calls.')


def test_measure_belongs_to_requested_program():
    expected = Expectation(include=frozenset({'DEMO'}), count=5, unit='physical source lines')
    assert check_answer(expected, 'DEMO has 40 lines. OTHER has 5 physical source lines.')


def test_exact_copybooks_reject_extra_names():
    from types import SimpleNamespace
    from cobol_rag.answer_key import copybook_set
    expected = copybook_set(SimpleNamespace(rows=lambda *args: [{'copybook':'COPY1'}]), 'DEMO')
    assert check_answer(expected, 'The complete copybook list is COPY1 and MADEUP.')


@pytest.mark.parametrize('operation', ['shared_elsewhere', 'compare_programs'])
def test_unresolved_variable_is_not_a_shared_program(corpus, monkeypatch, operation):
    from test_structured_answers import DATA, EvidenceTools
    for program in ['PRGALPHA', 'PRGBETA']:
        monkeypatch.setitem(DATA, (program, 'calls'), [dict(name='WS-PGM', target='WS-PGM',
                            caller=program, target_kind='unresolved_variable')])
    tools = EvidenceTools(AppConfig())
    if operation == 'shared_elsewhere':
        rid = tools.execute('query', dict(table='calls', programs=['PRGALPHA']))['result_id']
        result = tools.execute(operation, dict(result_id=rid, basis='collection'))
    else:
        result = tools.execute(operation, dict(table='calls', left_value='PRGALPHA',
                              right_value='PRGBETA', operation='intersection'))
    assert 'unresolved call sites excluded' in result['evidence_scope']
    assert 'WS-PGM' not in [row['name'] for row in result['rows']]


def test_missing_review_id_is_not_an_answer_defect():
    from test_assignment_review import sample, assignment_paths, FakeBudget, review_answer
    payload = dict(evidence_contracts=[], assignment_paths=assignment_paths(sample(), ['E3']))
    check = dict(check='condition_scope', supported=True, claim='Conditional assignment',
                 reason="The OPTION-CODE = 'a' bypass is correctly stated.")
    budget = FakeBudget([dict(passed=True, issues=[], source_claim_checks=[check]),
                         dict(source_claim_checks=[dict(check, condition_id='E1')])])
    result = review_answer(budget, 'Review', payload, [])
    assert result['passed'] and budget.calls == 2


def test_second_page_membership_uses_only_the_page(corpus):
    from test_structured_answers import EvidenceTools
    tools = EvidenceTools(AppConfig())
    first = tools.execute('query', dict(table='copybooks', programs=['PRGALPHA'], limit=1))
    second = tools.execute('select', dict(result_id=first['result_id'], basis='displayed', offset=1))
    shared = tools.execute('shared_elsewhere', dict(result_id=second['result_id'], basis='displayed'))
    assert [row['name'] for row in shared['rows']] == ['CPYTWO']


def test_previous_program_selection_uses_displayed_page(corpus):
    from test_structured_answers import EvidenceTools
    from cobol_rag.investigation_delivery import previous_programs, measurement_answer
    tools = EvidenceTools(AppConfig())
    tools.execute('query', dict(table='metrics', programs=['PRGALPHA', 'PRGBETA'], order_by='program', offset=1, limit=1))
    assert previous_programs(tools) == ['PRGBETA']
    q = 'Which program has more lines than PRGALPHA?'
    request = dict(scope='corpus', output='count', resolved_question=q, measure='physical_source_lines',
                   aggregation='maximum', measurement_scope='named')
    assert measurement_answer(q, request, tools, set(), False) is None


def test_exact_grades_require_asserted_membership():
    from types import SimpleNamespace
    from test_chat_benchmark import reply, score
    tools = SimpleNamespace(programs=['A', 'B'], rows=lambda p, t: [
        dict(copybook=n) for n in (['ONE', 'TWO'] if p == 'A' else ['TWO'])])
    case = dict(oracle='copybook_set', args=dict(program='A', operation='shared_elsewhere'))
    assert score(case, reply('Shared copybooks [E1]\n- TWO · A, B'), tools)[0] == 'checks_passed'
    assert score(case, reply('A copybooks: ONE, TWO'), tools)[0] == 'check_failed'
    assert score(case, reply('ONE and TWO do not qualify.'), tools)[0] == 'manual'


@pytest.mark.parametrize('code', [400, 422, 500, None])
def test_replay_isolates_unknown_requests_and_can_resume_by_session(tmp_path, code):
    from urllib.error import HTTPError
    import json
    from test_chat_benchmark import reply, replay
    from cobol_rag.chat_benchmark import resume_plan
    cases = [dict(id=str(n), session=group, turn=turn, question=str(n))
             for n, (group, turn) in enumerate([(1, 1), (1, 2), (1, 3), (2, 1)])]

    def post(question, request):
        if question == '1':
            if code:
                raise HTTPError('url', code, 'error', {}, None)
            raise TimeoutError()
        return reply()

    results = list(replay(cases, None, '', lambda *_: post, lambda *_: lambda _: None))
    assert [r['status'] for r in results] == [
        'complete', 'failed' if code else 'unresolved', 'complete' if code else 'skipped', 'complete']
    report = tmp_path / 'old.jsonl'
    report.write_text('\n'.join(map(json.dumps, results)))
    assert resume_plan(cases, report, 'test')[1] == cases[:3]


def test_valid_previous_measurement_and_mixed_targets(corpus, monkeypatch):
    from test_structured_answers import DATA, EvidenceTools
    from cobol_rag.investigation_delivery import exact_collections
    q = 'Which of them has the most lines?'
    request = dict(resolved_question='Compare PRGALPHA and PRGGAMMA', scope='corpus', output='count',
                   measure='physical_source_lines', aggregation='maximum', measurement_scope='named')
    result = investigate(q, AppConfig(), state=previous_turn(['PRGALPHA', 'PRGGAMMA']),
                         budget=PhaseBudget([dict(passed=True, issues=[])]), resolved_request=request)
    assert result['status'] == 'complete' and 'PRGALPHA' in result['answer']
    for program in ['PRGALPHA', 'PRGBETA']:
        monkeypatch.setitem(DATA, (program, 'calls'), [
            dict(name='WS-PGM', target='WS-PGM', caller=program, target_kind='unresolved_variable'),
            dict(name='ACTUAL', target='ACTUAL', caller=program, target_kind='resolved_variable')])
    tools = EvidenceTools(AppConfig())
    result = tools.execute('compare_programs', dict(table='calls', left_value='PRGALPHA',
                           right_value='PRGBETA', operation='intersection'))
    assert [row['name'] for row in result['rows']] == ['ACTUAL']
    assert {m['target_kind'] for m in result['rows'][0]['members']} == {'resolved_variable'}
    request = dict(scope='corpus', output='list', collection_semantics='set_comparison')
    assert not exact_collections(request, tools, {'PRGALPHA', 'PRGBETA'})


def test_long_pagination_retains_displayed_membership(corpus, monkeypatch):
    from test_structured_answers import DATA, EvidenceTools
    tools = EvidenceTools(AppConfig())
    books = [dict(copybook=f'BOOK{i}', name=f'BOOK{i}') for i in range(10)]
    monkeypatch.setitem(DATA, ('PRGALPHA', 'copybooks'), books)
    monkeypatch.setitem(DATA, ('PRGBETA', 'copybooks'), books)
    page = tools.execute('query', dict(table='copybooks', programs=['PRGALPHA'], limit=1))
    for offset in range(1, 10):
        page = tools.execute('select', dict(result_id=page['result_id'], basis='displayed', offset=offset, limit=1))
    shared = tools.execute('shared_elsewhere', dict(result_id=page['result_id'], basis='displayed'))
    assert [row['name'] for row in shared['rows']] == ['BOOK9']


def test_chained_measurements_keep_input_scope_and_reject_swaps(corpus):
    from types import SimpleNamespace
    from cobol_rag.conversation_memory import reference_context
    names = ['PRGALPHA', 'PRGGAMMA']

    def ask(state, resolved, aggregation):
        q = 'Which of them has the ' + ('most' if aggregation == 'maximum' else 'fewest') + ' lines?'
        return investigate(q, AppConfig(), state=state, budget=PhaseBudget([dict(passed=True, issues=[])]),
                           resolved_request=dict(scope='corpus', output='count', resolved_question=resolved,
                                                 measure='physical_source_lines', aggregation=aggregation,
                                                 measurement_scope='named'))

    first = ask(previous_turn(names), 'Compare PRGALPHA and PRGGAMMA', 'maximum')
    memory = first['tools'].memory
    assert reference_context(memory)['subject']['programs'] == names
    state = SimpleNamespace(investigation_memory=memory)
    assert ask(state, 'Compare PRGBETA and PRGDELTA', 'minimum')['status'] != 'complete'
    next_result = ask(state, 'Which of them has the fewest lines?', 'minimum')
    assert next_result['status'] == 'complete' and 'PRGGAMMA' in next_result['answer']


def test_count_replays_filter_but_empty_page_stays_empty(corpus):
    from test_structured_answers import EvidenceTools
    from cobol_rag.investigation_delivery import previous_programs
    tools = EvidenceTools(AppConfig())
    args = dict(programs=['PRGALPHA', 'PRGBETA', 'PRGGAMMA', 'PRGDELTA'], table='metrics',
                order_by='program', where=[dict(field='physical_source_lines', op='gt', value=250)])
    tools.execute('query', dict(args, limit=0))
    assert previous_programs(tools) == ['PRGALPHA', 'PRGBETA', 'PRGDELTA']
    tools.execute('query', dict(args, limit=1, offset=3))
    assert previous_programs(tools) is None


def test_absence_uses_manual_for_ambiguous_language():
    from test_chat_benchmark import reply, score
    from types import SimpleNamespace
    case = dict(oracle='registry_absent', args=dict(name='NOPGM'))
    def grade(text):
        return score(case, reply(text), SimpleNamespace(programs=['OTHER']))[0]
    assert grade('No program named NOPGM was found in the corpus.') == 'checks_passed'
    assert grade('NOPGM does not appear in the corpus. [Source 2]') == 'checks_passed'
    assert grade('NOPGM exists. It has no calls.') == 'check_failed'
    assert grade('I could find nothing matching NOPGM.') == 'manual'
    assert grade('NOPGM is absent from the call registry but is present in the corpus.') == 'manual'


def test_resume_carries_sessions_and_checks_build_and_truncation(tmp_path):
    import json
    from cobol_rag.chat_benchmark import resume_plan
    cases = [dict(id=str(n), session=n, question='Q', turn=1) for n in range(3)]
    report = tmp_path / 'old'
    rows = [dict(c, status='complete', elapsed_ms=11, running_commit='abc') for c in cases]
    report.write_bytes(json.dumps(rows[0]).encode() + b'\n{"answer":"\xe2')
    kept, todo = resume_plan(cases, report, 'abc')
    assert kept == rows[:1] and todo == cases[1:]
    report.write_text('\n'.join(map(json.dumps, kept + rows[1:2])))
    assert resume_plan(cases, report, 'abc') == (rows[:2], cases[2:])
    with pytest.raises(ValueError, match='commit'):
        resume_plan(cases, report, 'def')
    report.write_text('broken\n' + json.dumps(rows[0]))
    with pytest.raises(json.JSONDecodeError):
        resume_plan(cases, report, 'abc')
