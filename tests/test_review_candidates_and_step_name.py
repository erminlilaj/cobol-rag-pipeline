"""Two silent omissions found in the 25 Nov debug exports.

1. Filtering copybooks by needs_review returned the 2 direct inclusions while the review
   artifact flagged 14; the answer named 2 and the other 12 vanished without a trace.
2. A step requested as PDHADR00 matched nothing because the corpus records the JCL step
   as PDADDRE1.PDHADR00; there was no bare-name field to filter on.
Synthetic evidence, no LLM.
"""
from copy import deepcopy
from pathlib import Path

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import answer_checks, collection_contracts
from cobol_rag.investigation_tools import EvidenceTools

DIRECT = ['DFHBMSCA', 'PDRTELR', 'PDRTWA2', 'PDRUTI01']
FLAGGED = ['DFHBMSCA', 'P3IAC', 'PDRAL21', 'PDRDF', 'PDRDP01', 'PDRDP02', 'PDRDP03', 'PDRDP04',
           'PDRDP05', 'PDRDP06', 'PDRIPAVC', 'PDRREAD2', 'PDRSPALO', 'PDRTELR']
OTHERS = [name for name in FLAGGED if name not in DIRECT]


@pytest.fixture
def copybooks(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('PDB305',))
    rows = [dict(name=name, copybook=name, program='PDB305', _artifact='architecture.copybooks.json',
                 needs_review=name in FLAGGED, proven_unused=False, _row_id=f'c{i}')
            for i, name in enumerate(DIRECT)]
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, program, table: deepcopy(rows))
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {
        'content': {'needs_review_copybooks': list(FLAGGED), 'unused_copybooks_proven': [],
                    'copybooks_total': 24, 'needs_review_count': len(FLAGGED)}})
    return EvidenceTools(AppConfig())


def flagged_query(tools, field='needs_review'):
    return tools.execute('query', dict(programs=['PDB305'], table='copybooks',
                                       where=[dict(field=field, op='eq', value=True)]))


def test_the_query_reports_the_review_candidates_it_cannot_show(copybooks):
    result = flagged_query(copybooks)
    assert result['total_matches'] == 2          # only direct inclusions can match
    gap = result['review_candidates_without_inclusion']['PDB305']['needs_review']
    assert gap == dict(review_artifact_total=14, direct_inclusions_matched=2, not_direct_inclusions=sorted(OTHERS))
    stored = copybooks.evidence[result['collection_evidence_id']]
    assert stored['review_candidates_without_inclusion'] == result['review_candidates_without_inclusion']


def test_no_report_without_a_review_flag_filter_or_when_nothing_is_left_out(copybooks):
    plain = copybooks.execute('query', dict(programs=['PDB305'], table='copybooks'))
    assert 'review_candidates_without_inclusion' not in plain
    by_name = copybooks.execute('query', dict(programs=['PDB305'], table='copybooks',
                                              where=[dict(field='copybook', op='eq', value='PDRTWA2')]))
    assert 'review_candidates_without_inclusion' not in by_name
    proven = flagged_query(copybooks, 'proven_unused')       # the artifact lists none as proven
    assert 'review_candidates_without_inclusion' not in proven


def test_no_report_when_every_candidate_is_a_direct_inclusion(monkeypatch, copybooks):
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {
        'content': {'needs_review_copybooks': ['DFHBMSCA', 'PDRTELR'], 'unused_copybooks_proven': []}})
    assert 'review_candidates_without_inclusion' not in flagged_query(copybooks)


def candidate_for(result, answer):
    return dict(answer=answer, mode='technical', status='complete', evidence_ids=[result['collection_evidence_id']])


def test_naming_only_the_direct_subset_is_rejected_and_the_reviewer_sees_the_gap(copybooks):
    result = flagged_query(copybooks)
    subset = 'The flagged copybooks are DFHBMSCA and PDRTELR; 14 candidates were recorded.'
    reasons = answer_checks('Which PDB305 copybooks are flagged for review?', candidate_for(result, subset),
                            copybooks, [], dict(output='other'))
    [reason] = [r for r in reasons if r.startswith('Review candidates that are not direct inclusions are omitted')]
    assert 'P3IAC' in reason and '14 copybooks' in reason and 'only 2 direct inclusions' in reason
    contract = collection_contracts(copybooks, [result['collection_evidence_id']])[0]
    assert contract['review_candidates_without_inclusion']['PDB305']['needs_review']['review_artifact_total'] == 14


def test_listing_every_candidate_is_accepted(copybooks):
    result = flagged_query(copybooks)
    full = 'The review flags 14 copybooks: ' + ', '.join(FLAGGED) + '. None is proven unused.'
    reasons = answer_checks('Which PDB305 copybooks are flagged for review?', candidate_for(result, full),
                            copybooks, [], dict(output='other'))
    assert not any(r.startswith('Review candidates that are not direct inclusions are omitted') for r in reasons), reasons


@pytest.fixture
def jcl(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('PDHADR00',))
    monkeypatch.setattr(EvidenceTools, 'root', lambda self, program: Path('/tmp'))
    steps = [dict(job='PDADDRE1', step='PDADDRE1.PDHADR00', program='PDHADR00', source='/jcl/PDADDRE1.JCL'),
             dict(job='PDASCO01', step='RUN', program='PDHADR00', source='/jcl/PDASCO01.JCL')]
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {
        'content': {'known_jobs': ['PDADDRE1', 'PDASCO01'], 'matching_steps': deepcopy(steps), 'reads': [],
                    'writes': [dict(job='PDADDRE1', step='PDADDRE1.PDHADR00', ddname='PDSM101', dsn='A.B.C')],
                    'sysout': [], 'unknowns': [], 'deletes': []}})
    return EvidenceTools(AppConfig())


def steps(tools, where):
    return tools.execute('query', dict(programs=['PDHADR00'], table='jcl_steps', where=where))


def test_a_bare_step_name_matches_through_step_name_and_the_recorded_step_is_kept(jcl):
    exact = steps(jcl, [dict(field='step', op='eq', value='PDHADR00')])
    assert exact['total_matches'] == 0               # unchanged: `step` is the recorded value
    bare = steps(jcl, [dict(field='step_name', op='eq', value='PDHADR00')])
    assert bare['total_matches'] == 1
    row = bare['rows'][0]
    assert row['step'] == 'PDADDRE1.PDHADR00' and row['step_name'] == 'PDHADR00' and row['job'] == 'PDADDRE1'


def test_an_unqualified_step_is_its_own_step_name_and_datasets_get_it_too(jcl):
    run = steps(jcl, [dict(field='step_name', op='eq', value='RUN')])
    assert [r['step'] for r in run['rows']] == ['RUN']
    datasets = jcl.execute('query', dict(programs=['PDHADR00'], table='jcl_datasets',
                                         where=[dict(field='step_name', op='eq', value='PDHADR00')]))
    assert [r['ddname'] for r in datasets['rows']] == ['PDSM101']
