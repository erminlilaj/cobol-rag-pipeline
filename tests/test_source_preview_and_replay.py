"""The model must be able to see the source it found (4 December).

"How are accounting items 1752 and 1753 calculated in PDHVAL50 and PDHVAL51?"
read 578 source lines. The prompt keeps a 12,000-character preview of them,
which held the start of the first paragraph read and only 2 of the 19 lines
naming the items. The model re-ran the same outlines and searches, was told
they "already succeeded" although their results had left the prompt, and the
loop stopped for no progress. Small synthetic evidence, no LLM.
"""
import json
from copy import deepcopy

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import investigate
from cobol_rag.investigation_recovery import recovery_source_evidence
from cobol_rag.investigation_tools import EvidenceTools
from test_memory_and_check_repairs import CapturingBudget


def source_lines(program, count, hits):
    return [dict(program=program, source_file=f'{program}.CBL', paragraph='CALC', line=line,
                 division='PROCEDURE DIVISION',
                 text=hits.get(line, f'MOVE WS-FIELD-{line:04d} TO WS-OTHER-{line:04d}.'))
            for line in range(1, count + 1)]


DATA = {
    ('A', 'source'): source_lines('A', 300, {250: "IF ITEM-CODE = '1752'", 251: 'COMPUTE AMOUNT = BASE * RATE',
                                             270: "WHEN '1753'", 271: 'COMPUTE AMOUNT = BASE - DISCOUNT'}),
    ('B', 'source'): source_lines('B', 300, {}),
    ('A', 'calls'): [dict(name='X', caller='A', target='X')],
    ('A', 'copybooks'): [dict(name='CPY1')],
    ('A', 'variables'): [dict(name='V1')],
    ('A', 'files'): [dict(name='A.CBL', source_file='A.CBL')],
}


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B'))

    def rows(self, program, table):
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(DATA.get((program, table), [])))]

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def read_all_source(tools):
    for program in ('A', 'B'):
        for row in DATA[(program, 'source')]:
            tools.register(dict(row))


def test_search_records_its_text_for_the_preview(tools):
    result = tools.execute('search', dict(programs=['A'], text='1752', mode='literal'))
    assert result['returned'] == 1
    tools.execute('search', dict(programs=['A'], text='1752', mode='literal'))
    assert tools.search_terms == ['1752']


def test_preview_keeps_the_lines_that_match_the_search(tools):
    read_all_source(tools)
    without = recovery_source_evidence(tools, max_chars=4000)
    assert without['truncated']
    assert not {250, 270} & {r['line'] for r in without['rows'] if r['program'] == 'A'}

    tools.search_terms = ['1752', '1753']
    preview = recovery_source_evidence(tools, max_chars=4000)
    kept = {r['line'] for r in preview['rows'] if r['program'] == 'A'}
    assert {250, 270} <= kept                                         # every hit line first
    assert 251 in kept                                                # then context around the hits
    wider = recovery_source_evidence(tools, max_chars=8000)
    assert {250, 251, 270, 271} <= {r['line'] for r in wider['rows'] if r['program'] == 'A'}
    assert {r['program'] for r in preview['rows']} == {'A', 'B'}      # the other program keeps its share
    assert all(r['evidence_id'] in tools.evidence for r in preview['rows'])


def test_a_repeated_request_shows_its_earlier_result_again(tools):
    first = dict(tool='query', args=dict(programs=['A'], table='calls'))
    budget = CapturingBudget([
        dict(action='tools', calls=[first]),
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='copybooks'))]),
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='variables')),
                                    dict(tool='query', args=dict(programs=['A'], table='files'))]),
        dict(action='tools', calls=[first]),
        dict(action='final', mode='technical', status='complete', answer='A calls X. [E2]', evidence_ids=['E2']),
        dict(passed=True, issues=[]),
        dict(passed=True, issues=[]),
    ])
    budget.maximum = 12
    investigate('Which programs does A call?', AppConfig(), budget=budget)
    before = [o.get('call') for o in budget.payloads[3]['observations']]
    assert first not in before                                   # rotated out of the last three
    after = budget.payloads[4]
    assert first in [o.get('call') for o in after['observations']]
    assert 'shown again in observations' in json.dumps(after['feedback'])
