"""16 December run: list answers failed on members the system knew exactly. Synthetic, no LLM.

1. "Which ones are they?" cited a one-row summary result named after its table;
   the check demanded that label in the answer.
2. A complete result of 33 variables was answered with some of them; the answer was
   rejected twice and the question failed. The system now names the rest itself.
"""
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import OMITTED_MEMBERS, answer_checks, collection_names, complete_omitted_members
from cobol_rag.investigation_tools import EvidenceTools

VARIABLES = [dict(name=n) for n in ('WS-ALPHA', 'WS-BETA', 'WS-GAMMA', 'WS-DELTA')]
LIST = dict(resolved_question='List the WS variables of PROGA.', output='list', scope='program',
            limit=None, offset=0)


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('PROGA',))

    def rows(self, program, table):
        data = VARIABLES if table == 'variables' else [dict(name=table, needs_review_count=2)]
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(data))]
    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def answer(tools, text, table='variables'):
    result = tools.execute('query', {'programs': ['PROGA'], 'table': table})
    eid = result['collection_evidence_id']
    return dict(action='final', mode='technical', status='complete', collection_output='list',
                result_id=result['result_id'], evidence_ids=[eid], answer=text.format(eid=eid)), eid


def test_a_list_missing_members_is_completed_by_the_system(tools):
    candidate, eid = answer(tools, 'PROGA uses WS-ALPHA and WS-BETA. [{eid}]')
    errors = answer_checks(LIST['resolved_question'], candidate, tools, [], LIST)
    assert errors and errors[0].startswith(OMITTED_MEMBERS)
    completed = complete_omitted_members(LIST['resolved_question'], candidate, errors, tools, [], LIST)
    assert completed is not None
    assert 'WS-DELTA, WS-GAMMA' in completed['answer'] and completed['answer'].endswith(f'[{eid}]')
    assert answer_checks(LIST['resolved_question'], completed, tools, [], LIST) == []


def test_other_problems_are_left_to_the_model(tools):
    candidate, _ = answer(tools, 'PROGA uses WS-ALPHA. [{eid}]')
    assert complete_omitted_members('q', candidate, ['empty_answer', OMITTED_MEMBERS + ': X'], tools, [], LIST) is None


def test_a_summary_rows_table_label_is_not_a_member(tools):
    result = tools.execute('query', {'programs': ['PROGA'], 'table': 'copybook_review'})
    bundle = tools.evidence[result['collection_evidence_id']]
    assert collection_names(bundle) == set()


# 3. "List all programs": the model fetched one page; the system lists the whole set.

MANY = tuple(f'PRG{i:04d}' for i in range(130))


@pytest.fixture
def big_corpus(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: MANY)
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, program, table: [])


def test_list_all_programs_is_written_whole_by_the_system(big_corpus):
    from cobol_rag.investigation import investigate
    from test_structured_answers import PhaseBudget
    question = 'List all programs.'
    request = dict(resolved_question=question, output='list', scope='corpus', limit=None, offset=0)
    budget = PhaseBudget([dict(action='tools', calls=[dict(tool='inventory', args=dict(limit=25))]),
                          dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=request)
    assert result['status'] == 'complete', result.get('errors')
    assert budget.phases == ['decision', 'collection_scope_review']
    assert result['answer'].startswith('All 130 analyzed programs')
    assert all(name in result['answer'] for name in MANY)


def test_a_page_request_is_not_expanded(big_corpus):
    from cobol_rag.investigation_delivery import full_list
    tools = EvidenceTools(AppConfig())
    tools.execute('inventory', {'limit': 25})
    request = dict(output='list', scope='corpus', limit=25, offset=0)
    assert full_list('List all programs.', request, tools, [], set()) is None
    request = dict(output='list', scope='corpus', limit=None, offset=0)
    assert full_list('List some programs.', request, tools, [], set()) is None


def test_the_model_cannot_ask_for_more_than_100(big_corpus):
    from cobol_rag.investigation_tools import ToolError
    tools = EvidenceTools(AppConfig())
    with pytest.raises(ToolError):
        tools.execute('inventory', {'limit': 500})
