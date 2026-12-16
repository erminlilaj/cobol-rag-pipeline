"""16 December run: corpus scans took 36-76 s and were repeated. Synthetic corpus, no LLM.

describe(identifier) of a name that is not a program read five tables of every program;
callers and rankings read every program's calls or metrics; a select or compare on
their result read them all again. Rows of those tables and a name index are now built
once per process.
"""
from copy import deepcopy

import pytest

from cobol_rag import investigation_tools
from cobol_rag.config import AppConfig
from cobol_rag.investigation_tools import EvidenceTools, warm_corpus

PROGRAMS = ('PROGA', 'PROGB', 'PROGC')
DATA = {('PROGA', 'calls'): [dict(name='SUBX', caller='PROGA', target='SUBX')],
        ('PROGB', 'variables'): [dict(name='WS-SUBX-FLAG')],
        ('PROGC', 'copybooks'): [dict(name='SUBX', copybook='SUBX')]}


@pytest.fixture
def corpus(monkeypatch):
    reads = []
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: PROGRAMS)
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.find_final_scripts_root', lambda: '/synthetic')

    def read_rows(self, program, table):
        reads.append((program, table))
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(DATA.get((program, table), [])))]

    monkeypatch.setattr(EvidenceTools, 'read_rows', read_rows)
    return reads


def test_calls_rows_are_read_once_across_questions(corpus):
    first = EvidenceTools(AppConfig())
    first.execute('callers', {'target': 'SUBX'})
    count = len(corpus)
    second = EvidenceTools(AppConfig())                 # a later question
    result = second.execute('callers', {'target': 'SUBX'})
    assert len(corpus) == count and result['total_matches'] == 1


def test_cached_rows_cannot_be_changed_by_a_caller(corpus):
    tools = EvidenceTools(AppConfig())
    tools.rows('PROGA', 'calls')[0]['target'] = 'CHANGED'
    assert tools.rows('PROGA', 'calls')[0]['target'] == 'SUBX'


def test_variables_are_not_kept(corpus):
    tools = EvidenceTools(AppConfig())
    tools.rows('PROGB', 'variables')
    tools.rows('PROGB', 'variables')
    assert corpus.count(('PROGB', 'variables')) == 2


def test_describe_reads_only_programs_recording_the_name(corpus):
    tools = EvidenceTools(AppConfig())
    result = tools.execute('describe', {'identifier': 'SUBX'})
    assert sorted(r['program'] for r in result['rows']) == ['PROGA', 'PROGC']
    corpus.clear()
    again = EvidenceTools(AppConfig()).execute('describe', {'identifier': 'SUBX'})
    assert sorted(r['program'] for r in again['rows']) == ['PROGA', 'PROGC']
    assert corpus == []          # both matching tables are cached; no other program is read


def test_describe_of_an_unknown_name_reads_nothing_after_the_index(corpus):
    EvidenceTools(AppConfig()).name_index()
    corpus.clear()
    result = EvidenceTools(AppConfig()).execute('describe', {'identifier': 'NOSUCH'})
    assert corpus == []
    assert result['rows'][0]['in_analyzed_registry'] is False
    assert result['rows'][0]['searched_program_count'] == 3


def test_warm_up_builds_the_index_and_reports_ready(corpus, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'corpus_jcl_rows', lambda self, table: [])
    investigation_tools.WARM_STATUS.clear()
    warm_corpus(AppConfig())
    assert investigation_tools.WARM_STATUS['state'] == 'ready'
    assert investigation_tools.NAME_INDEX
    corpus.clear()
    EvidenceTools(AppConfig()).execute('callers', {'target': 'SUBX'})
    assert corpus == []


def test_a_new_corpus_generation_is_read_again(corpus, monkeypatch):
    EvidenceTools(AppConfig()).rows('PROGA', 'calls')
    monkeypatch.setattr(investigation_tools, 'corpus_generation', lambda: ('/synthetic', 2))
    corpus.clear()
    EvidenceTools(AppConfig()).rows('PROGA', 'calls')
    assert corpus == [('PROGA', 'calls')]
