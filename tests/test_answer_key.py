"""The answer-key runner: oracles compute expectations from the corpus, the checker compares.

Synthetic corpus, scripted API, no LLM and no network.
"""
import inspect
import urllib.error
from copy import deepcopy

import pytest

from cobol_rag import answer_key as key
from cobol_rag.answer_key import Expectation, SkipCase, check_answer
from cobol_rag.config import AppConfig
from cobol_rag.investigation_tools import EvidenceTools, ToolError

PROGRAMS = ('PD1ER', 'PDACQMIS', 'PDB305', 'PDCBVC', 'PDHADR00', 'PDX001', 'PDX002', 'PDX003')
CALLS = {
    'PDB305': ['PD0GCODA', 'PD0UTI01', 'PD1AC', 'PD3SORT', 'PDPRED'],
    'PDCBVC': ['PD0UTI01', 'PD1FS00', 'PD1VOCI', 'PDPRED', 'PXRSEMAF'],
    'PDX001': ['PD1ER'], 'PDX002': ['PD1ER', 'PDPRED'], 'PDX003': ['PD1ER'],
}
COPYBOOKS = {'PDB305': ['PDSAVTW2', 'DFHAID', 'PD1AC', 'DFHBMSCA', 'PDIABEND', 'PDRTWA2', 'PDRUTI01'],
             'PDCBVC': ['DFHAID', 'DFHBMSCA', 'PDIABEND', 'PDRTWA2', 'PDRUTI01', 'PDSAVTW2', 'PDRTIP01']}
REVIEW = ['DFHBMSCA', 'P3IAC', 'PDRAL21', 'PDRTELR']


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: PROGRAMS)
    data = {
        'calls': {p: [dict(target=t, program=p, target_kind='literal') for t in targets] + (
            [dict(target='WNOMEPGM', program=p, target_kind='unresolved_variable')] if p == 'PDCBVC' else [])
            for p, targets in CALLS.items()},
        'copybooks': {p: [dict(copybook=n, program=p) for n in names] for p, names in COPYBOOKS.items()},
        'files': {'PDB305': [dict(name=f'F{i}') for i in range(19)]},
        'jcl_steps': {'PDACQMIS': [dict(job='PDACQMIS', step='PDACQMIS.PDACQ001', step_name='PDACQ001')]},
        'jcl_datasets': {'PDHADR00': [
            dict(job='PDADDRE1', step_name='PDHADR00', ddname='PDSM101', dsn='TEPDET.PDADDRE1.PDHADR00'),
            dict(job='PDADDRE1', step_name='PDHADR00', ddname='STAMPA', dsn='SYSOUT.STAMPA')]},
    }

    def rows(self, program, table):
        if program not in PROGRAMS:
            raise ToolError(f'{program} is not in the analyzed program registry')
        if table in {'jcl_steps', 'jcl_datasets'} and program not in data[table] and program in {'PD1ER'}:
            return []
        return deepcopy(data.get(table, {}).get(program, []))

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {
        'content': {'needs_review_copybooks': list(REVIEW)}} if program == 'PDB305' else {'content': {}})
    return EvidenceTools(AppConfig())


def test_oracles_derive_the_expected_facts_from_the_corpus(corpus):
    assert key.call_targets(corpus, ['PDCBVC']).include == {'PD0UTI01', 'PD1FS00', 'PD1VOCI', 'PDPRED', 'PXRSEMAF'}  # no WNOMEPGM
    assert key.shared_call_targets(corpus, ['PDB305', 'PDCBVC']).include == {'PD0UTI01', 'PDPRED'}
    assert key.exclusive_call_targets(corpus, ['PDCBVC', 'PDB305']).include == {'PD1FS00', 'PD1VOCI', 'PXRSEMAF'}
    callers = key.callers_of(corpus, 'PD1ER', limit=2)
    assert callers.include == {'PDX001', 'PDX002', 'PDX003'} and callers.minimum == 2
    assert callers.allowed_programs == {'PDX001', 'PDX002', 'PDX003', 'PD1ER'}
    assert key.shared_copybooks(corpus, ['PDB305', 'PDCBVC']).include == {
        'DFHAID', 'DFHBMSCA', 'PDIABEND', 'PDRTWA2', 'PDRUTI01', 'PDSAVTW2'}
    first = key.first_copybooks(corpus, 'PDB305', 3)
    assert first.ordered == ('DFHAID', 'DFHBMSCA', 'PD1AC')
    assert key.source_member_count(corpus, 'PDB305').count == 19
    assert key.needs_review_copybooks(corpus, 'PDB305').include == set(REVIEW)
    assert key.registry_absent(corpus, 'NO-SUCH-PROGRAM-93741').absent == 'NO-SUCH-PROGRAM-93741'
    assert key.jcl_job_and_step(corpus, 'PDACQMIS').include == {'PDACQMIS', 'PDACQ001'}
    assert key.jcl_dd_dataset(corpus, 'PDHADR00', 'PDSM101', job='PDADDRE1', step='PDHADR00').include_text == {
        'TEPDET.PDADDRE1.PDHADR00'}


@pytest.mark.parametrize('call', [
    lambda t: key.call_targets(t, ['NOPE']),                    # unknown program
    lambda t: key.registry_absent(t, 'PDB305'),                 # present, so not a negative control
    lambda t: key.jcl_job_and_step(t, 'PD1ER'),                 # analyzed but no linked JCL
    lambda t: key.jcl_dd_dataset(t, 'PDHADR00', 'NOSUCHDD'),    # no such DD
    lambda t: key.callers_of(t, 'NOBODY-CALLS-THIS'),           # nothing calls it
])
def test_a_corpus_that_lacks_the_data_skips_the_case_instead_of_failing_it(corpus, call):
    with pytest.raises(SkipCase):
        call(corpus)


PROGRAM_SET = frozenset(PROGRAMS)


def test_the_checker_requires_every_expected_identifier_as_a_whole_word():
    expected = Expectation(include=frozenset({'PD0UTI01', 'PDPRED'}))
    assert check_answer(expected, 'Both call **PD0UTI01** (CICSLINK) and PDPRED (XCTL).') == []
    assert check_answer(expected, 'Only PD0UTI01 is shared.')[0].startswith('omits 1 expected')
    assert check_answer(expected, 'They share PD0UTI012 and PDPREDX.')            # substrings do not count


def test_qualified_names_count_as_their_parts_and_datasets_must_appear_verbatim():
    expected = Expectation(include=frozenset({'PDADDRE1', 'PDHADR00'}), include_text=frozenset({'TEPDET.PDADDRE1.PDHADR00'}))
    assert check_answer(expected, 'Job PDADDRE1, step PDADDRE1.PDHADR00, dataset TEPDET.PDADDRE1.PDHADR00.') == []
    assert check_answer(expected, 'Job PDADDRE1, step PDHADR00, dataset TEPDET.SOMETHING.ELSE.') == ['does not state TEPDET.PDADDRE1.PDHADR00']


def test_order_precision_and_minimum_checks():
    ordered = Expectation(include=frozenset({'A1', 'B2', 'C3'}), ordered=('A1', 'B2', 'C3'))
    assert check_answer(ordered, 'A1, B2, C3') == []
    assert any('wrong order' in f for f in check_answer(ordered, 'C3, B2, A1'))
    callers = Expectation(include=frozenset({'PDX001', 'PDX002', 'PDX003'}), minimum=2,
                          allowed_programs=frozenset({'PDX001', 'PDX002', 'PDX003', 'PD1ER'}))
    assert check_answer(callers, 'PD1ER is called by PDX001 and PDX003.', PROGRAM_SET) == []
    assert check_answer(callers, 'PD1ER is called by PDX001.', PROGRAM_SET)                       # too few
    wrong = check_answer(callers, 'PDX001, PDX002 and PDB305 call PD1ER.', PROGRAM_SET)
    assert any('do not qualify' in f and 'PDB305' in f for f in wrong)


def test_count_must_be_a_standalone_number_and_absence_needs_a_negation():
    count = Expectation(count=19)
    assert check_answer(count, 'PDB305 has 19 recorded source members.') == []
    assert check_answer(count, 'PDB305 has 119 recorded source members.')
    assert check_answer(count, 'The list is on line 190.')
    absent = Expectation(absent='NO-SUCH-PROGRAM-93741')
    assert check_answer(absent, 'NO-SUCH-PROGRAM-93741 is not in the analyzed program registry.') == []
    assert check_answer(absent, 'The registry does not contain NO-SUCH-PROGRAM-93741.') == []
    assert check_answer(absent, 'NO-SUCH-PROGRAM-93741 is in the registry.')
    assert check_answer(absent, 'The investigation ended without a verified answer.')


def scripted(answer, status='accepted', tokens=(1000, 50)):
    return lambda question, request_id: {'answer': answer, 'debug': {'status': status},
                                         'runtime': {'duration_ms': 1500,
                                                     'token_usage': {'input_tokens': tokens[0], 'output_tokens': tokens[1]}}}


CASE = {'id': 'shared', 'question': 'Which targets do both call?', 'oracle': 'shared_call_targets',
        'args': {'programs': ['PDB305', 'PDCBVC']}}


def test_an_accepted_but_wrong_answer_is_called_out(corpus):
    wrong = key.run_case(CASE, corpus, scripted('Only PD0UTI01 is shared.'))
    assert wrong.status == 'fail' and wrong.validator == 'accepted' and wrong.accepted_but_wrong
    rejected = key.run_case(CASE, corpus, scripted('Only PD0UTI01.', status='rejected'))
    assert rejected.status == 'fail' and not rejected.accepted_but_wrong
    right = key.run_case(CASE, corpus, scripted('PD0UTI01 and PDPRED.'))
    assert right.status == 'pass' and not right.accepted_but_wrong
    assert (right.tokens_in, right.tokens_out, right.server_ms) == (1000, 50, 1500)


def test_a_skipped_case_never_calls_the_api(corpus):
    case = dict(CASE, oracle='registry_absent', args={'name': 'PDB305'})

    def forbidden(question, request_id):
        raise AssertionError('the API must not be called for a skipped case')

    assert key.run_case(case, corpus, forbidden).status == 'skipped'


def test_a_dropped_connection_is_recovered_or_reported(corpus):
    def dropped(question, request_id):
        raise urllib.error.URLError('connection reset')

    recovered = key.run_case(CASE, corpus, dropped, recover=lambda rid: {'answer': 'PD0UTI01 and PDPRED.', 'debug': {}})
    assert recovered.status == 'pass' and 'recovered' in recovered.note
    assert key.run_case(CASE, corpus, dropped, recover=lambda rid: None).status == 'error'
    assert key.run_case(CASE, corpus, dropped).status == 'error'


def test_summary_and_report_lead_with_accepted_but_wrong(corpus):
    results = [key.run_case(CASE, corpus, scripted('Only PD0UTI01 is shared.')),
               key.run_case(dict(CASE, id='ok'), corpus, scripted('PD0UTI01 and PDPRED.')),
               key.run_case(dict(CASE, id='skip', oracle='registry_absent', args={'name': 'PDB305'}), corpus, scripted(''))]
    summary = key.summarize(results)
    assert (summary['passed'], summary['failed'], summary['skipped']) == (1, 1, 1)
    assert summary['accuracy'] == 0.5 and summary['accepted_but_wrong'] == ['shared']
    report = key.render_markdown(results, summary)
    assert 'Accepted by the validator but wrong: [\'shared\']' in report and '| skip | skipped |' in report


def test_the_shipped_cases_are_valid_and_their_arguments_fit_their_oracles():
    cases = key.load_cases()
    assert len(cases) >= 10
    for case in cases:
        inspect.signature(key.ORACLES[case['oracle']]).bind(None, **case.get('args', {}))
