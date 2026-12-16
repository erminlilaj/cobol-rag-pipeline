"""16 December run: 6 of 9 JCL questions failed. Synthetic library, no LLM.

Every JCL question started with query(table=jcl_jobs) and no program, or passed a job
name as the program. JCL facts are stored per linked program, so the job library had
no way in. jcl_* tables now read the whole library when no analyzed program is named.
"""
from copy import deepcopy

import pytest

from cobol_rag import investigation_tools
from cobol_rag.investigation_protocol import TOOL_SCHEMAS
from cobol_rag.investigation_tools import EvidenceTools, ToolError
from cobol_rag.config import AppConfig

KNOWN = ['JOBA', 'JOBB', 'JOBC']
STEPS = {'PROGA': [dict(job='JOBA', step='JOBA.S1', program='PROGA')],
         'PROGB': [dict(job='JOBA', step='JOBA.S2', program='PROGB')],
         'PROGC': [dict(job='JOBC', step='JOBC.S1', program='PROGC')],
         'PROGD': []}


@pytest.fixture
def tools(monkeypatch):
    investigation_tools.CORPUS_JCL_CACHE.clear()
    loads = []
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: tuple(STEPS))
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.find_final_scripts_root', lambda: '/synthetic')

    def load(self, program, artifact):
        loads.append(program)
        steps = STEPS[program]
        return {'content': {'known_jobs': KNOWN, 'has_jcl_linkage': bool(steps),
                            'matching_jobs': [dict(job=s['job'], source=s['job'] + '.JCL') for s in steps],
                            'matching_steps': deepcopy(steps)}}

    def rows(self, program, table):
        return [dict(s, name=f"{s['job']}/{s['step']}", program=program, _artifact='jcl.file_io.json',
                     _row_id=f"{program}:{i}") for i, s in enumerate(deepcopy(STEPS[program]))]

    monkeypatch.setattr(EvidenceTools, 'load', load)
    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    made = EvidenceTools(AppConfig())
    made.loads = loads
    return made


def test_the_query_schema_lets_jcl_omit_programs():
    assert 'programs' not in TOOL_SCHEMAS['query'].get('required', [])


def test_jcl_jobs_without_programs_lists_the_whole_library(tools):
    result = tools.execute('query', {'table': 'jcl_jobs'})
    assert result['total_matches'] == 3
    by_job = {r['job']: r for r in result['rows']}
    assert by_job['JOBA']['linked_programs'] == ['PROGA', 'PROGB']
    assert by_job['JOBB']['linked_programs'] == []          # utilities or unanalyzed programs only
    assert by_job['JOBC']['linked_program_count'] == 1
    assert 'whole' in result['evidence_scope']


def test_steps_of_one_job_without_naming_a_program(tools):
    result = tools.execute('query', {'table': 'jcl_steps',
                                     'where': [{'field': 'job', 'op': 'eq', 'value': 'JOBA'}]})
    assert sorted(r['program'] for r in result['rows']) == ['PROGA', 'PROGB']


def test_a_job_name_passed_as_program_reads_that_job(tools):
    result = tools.execute('query', {'table': 'jcl_steps', 'programs': ['JOBC']})
    assert [r['job'] for r in result['rows']] == ['JOBC']


def test_a_non_program_word_as_program_reads_the_library(tools):
    result = tools.execute('query', {'table': 'jcl_jobs', 'programs': ['JCL']})
    assert result['total_matches'] == 3


def test_the_library_is_read_once_per_process(tools):
    tools.execute('query', {'table': 'jcl_jobs'})
    first = len(tools.loads)
    tools.execute('query', {'table': 'jcl_jobs', 'limit': 1})
    EvidenceTools(AppConfig()).execute('query', {'table': 'jcl_jobs'})
    assert len(tools.loads) == first


def test_other_tables_still_need_programs(tools):
    with pytest.raises(ToolError, match='may omit'):
        tools.execute('query', {'table': 'variables'})


def test_a_named_program_still_scopes_jcl(tools):
    result = tools.execute('query', {'table': 'jcl_steps', 'programs': ['PROGC']})
    assert [r['program'] for r in result['rows']] == ['PROGC']
