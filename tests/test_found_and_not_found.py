"""16 December run (20 questions about one program): three root causes of rejection.

1. "Which of those copybooks do other programs use" sent copybook in [] -- an empty
   list -- because copying 22 names from the previous result is error-prone. It
   matched nothing, and 0 rows read as "no other program uses them".
2. A made-up paragraph was correctly not found, but there was nothing to cite, so
   "it does not exist" was refused and the question failed.
3. Partial answers said things were absent after partial searches. Absence now
   goes in its own field and the system words it as scoped.
Synthetic corpus, no LLM.
"""
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import (NOT_FOUND_TITLE, add_not_found, synthesize_partial)
from cobol_rag.investigation_tools import EvidenceTools, ToolError

PROGRAMS = ('PROGA', 'PROGB', 'PROGC')
DATA = {
    ('PROGA', 'copybooks'): [dict(name='CPYONE', copybook='CPYONE'), dict(name='CPYTWO', copybook='CPYTWO')],
    ('PROGB', 'copybooks'): [dict(name='CPYONE', copybook='CPYONE')],
    ('PROGC', 'copybooks'): [dict(name='CPYTHREE', copybook='CPYTHREE')],
    ('PROGA', 'source'): [dict(line=1, source_file='PROGA.CBL', paragraph='MAIN-PARA', text='MAIN-PARA.'),
                          dict(line=2, source_file='PROGA.CBL', paragraph='MAIN-PARA', text='STOP RUN.')],
}


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: PROGRAMS)
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.find_final_scripts_root', lambda: '/synthetic')

    def read_rows(self, program, table):
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(DATA.get((program, table), [])))]

    monkeypatch.setattr(EvidenceTools, 'read_rows', read_rows)
    return EvidenceTools(AppConfig())


def test_an_empty_in_list_is_a_request_error_not_zero_rows(tools):
    with pytest.raises(ToolError, match='has no values'):
        tools.execute('query', {'table': 'copybooks', 'where': [{'field': 'copybook', 'op': 'in', 'value': []}]})


def test_a_filter_takes_its_values_from_an_earlier_result(tools):
    first = tools.execute('query', {'programs': ['PROGA'], 'table': 'copybooks'})
    shared = tools.execute('query', {'table': 'copybooks', 'where': [
        {'field': 'copybook', 'op': 'in', 'value': {'result_id': first['result_id'], 'field': 'copybook'}}]})
    owners = sorted((r['program'], r['copybook']) for r in shared['rows'])
    assert owners == [('PROGA', 'CPYONE'), ('PROGA', 'CPYTWO'), ('PROGB', 'CPYONE')]


def test_a_result_reference_with_an_unknown_field_names_the_fields(tools):
    first = tools.execute('query', {'programs': ['PROGA'], 'table': 'copybooks'})
    with pytest.raises(ToolError, match='its fields are'):
        tools.execute('query', {'table': 'copybooks', 'where': [
            {'field': 'copybook', 'op': 'in', 'value': {'result_id': first['result_id'], 'field': 'nothing'}}]})


def test_a_result_reference_needs_op_in(tools):
    first = tools.execute('query', {'programs': ['PROGA'], 'table': 'copybooks'})
    with pytest.raises(ToolError, match='needs op in'):
        tools.execute('query', {'table': 'copybooks', 'where': [
            {'field': 'copybook', 'op': 'contains', 'value': {'result_id': first['result_id'], 'field': 'copybook'}}]})


def test_a_missing_paragraph_gives_citable_proof_for_that_program_only(tools):
    result = tools.execute('source', {'program': 'PROGA', 'paragraph': 'NO-SUCH-PARA'})
    absence = result['absence']
    assert result['returned'] == 0 and absence['found'] is False and absence['paragraphs_checked'] == 1
    assert tools.evidence[absence['evidence_id']]['_artifact'] == 'paragraph_absence'
    assert 'nothing about other programs' in absence['scope']


def test_an_existing_paragraph_has_no_absence_record(tools):
    result = tools.execute('source', {'program': 'PROGA', 'paragraph': 'main-para'})
    assert result['returned'] == 2 and 'absence' not in result


def test_not_found_items_are_appended_in_one_scoped_wording(tools):
    first = tools.register({'_artifact': 'query', 'total_matches': 1})
    eid = tools.register({'_artifact': 'query', 'total_matches': 0})
    candidate = add_not_found({'answer': f'It reads the input file [{first}].', 'evidence_ids': [first]},
                              [{'what': 'error handling for write failures', 'searched': [eid, 'E999']},
                               {'what': 'uncited item', 'searched': ['E999']}], tools)
    assert NOT_FOUND_TITLE in candidate['answer']
    assert f'- error handling for write failures [{eid}]' in candidate['answer']
    assert '- uncited item\n' in candidate['answer'] + '\n'   # kept, without a made-up citation
    assert candidate['evidence_ids'] == [first, eid]


def test_partial_synthesis_offers_the_not_found_field_and_uses_it(tools, monkeypatch):
    found = tools.register({'_artifact': 'query', 'program': 'PROGA', 'total_matches': 1, 'name': 'CPYONE'})
    empty = tools.register({'_artifact': 'query', 'program': 'PROGA', 'total_matches': 0})
    seen, trace = {}, []

    class Budget:
        config = AppConfig()
        calls, maximum, output_reserve = 0, 40, 1
        deadline = float('inf')

        def call(self, instructions, payload, contract=None, *args, **kwargs):
            seen.setdefault('contracts', []).append(contract)
            if kwargs.get('phase') in {'partial_synthesis', 'focused_partial_synthesis'}:
                return {'action': 'final', 'answer': f'PROGA includes CPYONE [{found}].', 'mode': 'technical',
                        'status': 'partial', 'evidence_ids': [found],
                        'not_found': [{'what': 'SQL statements', 'searched': [empty]}]}
            return {'passed': True, 'issues': []}

    monkeypatch.setattr('cobol_rag.investigation.answer_checks', lambda *a, **k: [])
    candidate = synthesize_partial('What does PROGA include?', {'output': 'other', 'scope': 'corpus'},
                                   ['What does PROGA include?'], tools, [], [], Budget(), trace)
    assert 'not_found' in seen['contracts'][0]['properties']
    assert candidate is not None, trace
    assert f'- SQL statements [{empty}]' in candidate['answer']
    assert empty in candidate['evidence_ids']


@pytest.mark.parametrize('shape', [
    ['SQL statements'],                                   # plain strings (16 Dec run)
    'SQL statements',
    {'what': 'SQL statements', 'searched': ['E1']},       # one object, not a list
    [{'item': 'SQL statements', 'evidence_ids': ['E1']}],
    [{'SQL statements': ['E1']}],
])
def test_any_not_found_shape_is_accepted_and_never_rejects_the_answer(tools, shape):
    tools.register({'_artifact': 'query', 'total_matches': 0})
    candidate = add_not_found({'answer': 'It reads a file [E1].', 'evidence_ids': ['E1']}, shape, tools)
    assert '- SQL statements' in candidate['answer'] and candidate['evidence_ids'] == ['E1']


def test_the_not_found_field_has_no_shape_the_model_can_fail():
    from cobol_rag.investigation import NOT_FOUND_SCHEMA
    assert set(NOT_FOUND_SCHEMA) == {'description'}
