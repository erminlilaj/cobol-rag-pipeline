"""Offline questions with a real evidence executor and controlled model decisions."""
import re

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import investigate
from cobol_rag.investigation_tools import EvidenceTools
from test_investigation import FakeBudget


def query(owner, table, **args):
    return {'tool': 'query', 'args': {'programs': [owner], 'table': table, **args}}


def comparison(operation, programs=('DEMOA', 'DEMOB'), **args):
    return {'tool': 'compare_many', 'args': {'table': 'copybooks', 'programs': list(programs),
                                            'operation': operation, **args}}


def request(question, output, **metadata):
    defaults = {'collection_semantics': 'inventory'} if output == 'list' else {}
    return {'resolved_question': question, 'scope': 'corpus', 'output': output, 'limit': None,
            **defaults, **metadata}


def predicate(field, value):
    return [{'field': field, 'op': 'eq', 'value': value}]


@pytest.fixture
def corpus(monkeypatch):
    owners = ('DEMOA', 'DEMOB', 'DEMOC', 'EMPTY', 'UNKNOWN', 'NOJOBS')
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: owners)
    monkeypatch.setattr(EvidenceTools, 'mentioned_entities', lambda self, question: [
        {'entity_type': 'program', 'name': owner, 'program': owner}
        for owner in owners if re.search(rf'\b{owner}\b', question)])
    books = {'DEMOA': ('AAA', 'BBB', 'CCC'), 'DEMOB': ('BBB', 'CCC', 'DDD'), 'DEMOC': ('CCC', 'EEE')}

    def rows(self, owner, table):
        if table == 'copybooks':
            source = [{'name': name, 'source_file': owner + '.CBL', 'line': index + 10}
                      for index, name in enumerate(books.get(owner, []))]
        elif table == 'files':
            source = [{'name': name, 'source_file': name} for name in (owner + '.CBL', 'SHARED.CPY')]
        elif table == 'variables':
            source = [{'name': 'X', 'controls_flow': True}, {'name': 'Y', 'controls_flow': False}]
        elif table == 'jcl_steps' and owner == 'DEMOA':
            source = [{'name': 'JOB/S1', 'step': 'S1'}]
        else:
            source = []
        return [dict(row, program=owner, _artifact=table, _row_id=f'{owner}:{table}:{index}')
                for index, row in enumerate(source)]

    def load(self, owner, artifact):
        jobs = None if owner == 'UNKNOWN' else [] if owner == 'NOJOBS' else ['JOB', 'OTHER']
        return {'content': {'known_jobs': jobs, 'matching_steps': ['S1'] if owner == 'DEMOA' else []}}

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    monkeypatch.setattr(EvidenceTools, 'load', load)


CASES = [
    ('How many source members are recorded for DEMOA?', query('DEMOA', 'files', limit=0), 'count', {},
     ('2 source members',), ()),
    ('How many variables in DEMOA control execution?',
     query('DEMOA', 'variables', where=predicate('controls_flow', True), limit=0), 'count', {}, ('is 1', 'recorded variables'), ()),
    ('How many variables are recorded in DEMOA? Only the count.',
     query('DEMOA', 'variables', limit=0), 'count', {}, ('2',), ('source',)),
    ('How many source-member records cover DEMOA and DEMOB?',
     {'tool': 'files', 'args': {'programs': ['DEMOA', 'DEMOB'], 'limit': 0}}, 'count', {},
     ('4 source members', 'DEMOA', 'DEMOB'), ()),
    ('How many copies of ZZZ are recorded in DEMOA?',
     query('DEMOA', 'copybooks', where=predicate('name', 'ZZZ'), limit=0), 'count', {}, ('0 COPY inclusions',), ()),
    ('How many programs are analyzed?', {'tool': 'inventory', 'args': {'limit': 0}}, 'count', {},
     ('6 analyzed programs',), ()),
    ('List copybooks included in DEMOA.', query('DEMOA', 'copybooks'), 'list', {}, ('AAA', 'BBB', 'CCC'), ('DDD',)),
    ('List source members in DEMOA alphabetically.', query('DEMOA', 'files', order_by='name'), 'list',
     {'order_by': 'name'}, ('DEMOA.CBL', 'SHARED.CPY'), ()),
    ('List DEMOA copybooks in reverse alphabetical order.', query('DEMOA', 'copybooks', order_by='-name'), 'list',
     {'order_by': '-name'}, ('CCC', 'BBB', 'AAA'), ()),
    ('Give the first copybook in DEMOA alphabetically.', query('DEMOA', 'copybooks', limit=1), 'list',
     {'limit': 1, 'order_by': 'name'}, ('AAA',), ('BBB', 'CCC')),
    ('Give the second copybook in DEMOA alphabetically.', query('DEMOA', 'copybooks', offset=1, limit=1), 'list',
     {'offset': 1, 'limit': 1, 'order_by': 'name'}, ('BBB',), ('AAA', 'CCC')),
    ('Which copybooks appear in both DEMOA and DEMOB? Cite evidence from each.',
     comparison('intersection'), 'list', {'collection_semantics': 'set_comparison'},
     ('BBB', 'CCC', 'DEMOA.CBL:11', 'DEMOB.CBL:10'), ('AAA', 'DDD')),
    ('List the union of copybook names for DEMOA and DEMOB.',
     comparison('union'), 'list', {'collection_semantics': 'set_comparison'}, ('AAA', 'BBB', 'CCC', 'DDD'), ()),
    ('List copybooks in DEMOA that DEMOB does not include.',
     comparison('difference'), 'list', {'collection_semantics': 'set_comparison'}, ('AAA',), ('BBB', 'CCC', 'DDD')),
    ('Which copybooks appear in all three programs DEMOA, DEMOB and DEMOC?',
     comparison('intersection', ('DEMOA', 'DEMOB', 'DEMOC')), 'list', {'collection_semantics': 'set_comparison'},
     ('CCC', 'DEMOC.CBL:10'), ('BBB', 'EEE')),
    ('List recorded copybooks for EMPTY.', query('EMPTY', 'copybooks'), 'list', {}, ('No COPY inclusions',), ()),
    ('Which recorded JCL steps execute EMPTY?', query('EMPTY', 'jcl_steps'), 'list', {'jcl_scope': 'step'},
     ('2 known jobs', '0 linked steps for EMPTY'), ('associated with EMPTY',)),
    ('Which JCL steps execute NOJOBS?', query('NOJOBS', 'jcl_steps'), 'list', {'jcl_scope': 'step'},
     ('library contains no recorded jobs',), ('never runs',)),
    ('Which analyzed JCL steps execute UNKNOWN?', query('UNKNOWN', 'jcl_steps'), 'list', {'jcl_scope': 'step'},
     ('coverage for UNKNOWN is unknown',), ('never runs',)),
    ('Which recorded JCL steps named S9 execute DEMOA?', query('DEMOA', 'jcl_steps', where=predicate('step', 'S9')),
     'list', {'jcl_scope': 'step'}, ('No recorded JCL job steps matched', '1 linked step for DEMOA'), ('never runs',)),
]


@pytest.mark.parametrize('question,call,output,metadata,expected,excluded', CASES,
                         ids=[case[0] for case in CASES])
def test_questions_use_exact_collection_without_model_regeneration(
        corpus, question, call, output, metadata, expected, excluded):
    class ScopedBudget(FakeBudget):
        def call(self, system, payload, *args, phase, **kwargs):
            if phase == 'collection_scope_review':
                assert payload['original_question'] == question
                assert 'complete' not in payload['execution']
            return super().call(system, payload, *args, phase=phase, **kwargs)

    budget = ScopedBudget([dict(action='tools', calls=[call]), dict(passed=True, issues=[])])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=request(question, output, **metadata))
    assert result['status'] == 'complete', result['trace']
    assert budget.calls == 2
    assert any(step.get('status') == 'exact_collection_delivered' for step in result['trace'])
    assert len(result['evidence_ids']) == 1
    assert all(text in result['answer'] for text in expected)
    assert not any(text in result['answer'] for text in excluded)
    if metadata.get('order_by') == '-name':
        assert [result['answer'].index(text) for text in expected] == sorted(result['answer'].index(text) for text in expected)


@pytest.mark.parametrize('call,output,review_seen', [
    (query('DEMOB', 'files', limit=0), 'count', False),
    (query('DEMOA', 'files', offset=1), 'list', False),
    (query('DEMOA', 'variables', limit=0), 'count', True),
])
def test_unsafe_exact_delivery_needs_complete_page_and_independent_scope_review(corpus, call, output, review_seen):
    question = 'How many file records are available for DEMOA? Explain what each file contains.'
    phases = []

    class ScopeRejected(FakeBudget):
        def call(self, system, payload, *args, phase, **kwargs):
            phases.append(phase)
            if phase == 'collection_scope_review':
                return {'passed': False, 'issues': ['The result does not cover the question.']}
            return {'action': 'tools', 'calls': [call]}

    result = investigate(question, AppConfig(), budget=ScopeRejected([]),
                         resolved_request=request(question, output))
    assert ('collection_scope_review' in phases) == review_seen
    assert result['status'] == 'failed'
    assert not any(step.get('status') == 'exact_collection_delivered' for step in result['trace'])
