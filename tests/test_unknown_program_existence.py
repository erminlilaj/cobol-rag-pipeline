"""A question about a program that does not exist must end in a verified "no", not a failure.

A negative-control question ("does the registry contain NO-SUCH-PROGRAM?") ended
without an answer: every tool refused the unknown name, and the refusal was an
error, not citable evidence. The error now points at describe/inventory, whose
result is evidence. These tests use small synthetic evidence and no LLM.
"""
import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import answer_checks, investigate
from cobol_rag.investigation_tools import EvidenceTools, ToolError
from test_investigation import FakeBudget


@pytest.fixture
def corpus(monkeypatch):
    names = tuple(f'PROG{i:03d}' for i in range(120))
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: names)

    def rows(self, program, table):
        if str(program).upper() not in self.programs:
            self.root(program)  # the real rows() refuses an unknown program through root()
        return []

    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def test_unknown_program_error_points_at_a_citable_lookup_and_stays_short(corpus):
    with pytest.raises(ToolError) as raised:
        corpus.root('NO-SUCH-PROGRAM-93741')
    message = str(raised.value)
    assert 'not in the analyzed program registry' in message
    assert 'describe' in message and 'inventory' in message and 'not citable evidence' in message
    assert '120 analyzed programs in total' in message
    assert 'PROG024' in message and 'PROG025' not in message   # first 25 only, not the whole corpus
    assert len(message) < 700


def test_describe_of_an_unknown_name_registers_citable_evidence_of_absence(corpus):
    result = corpus.execute('describe', dict(identifier='NO-SUCH-PROGRAM-93741'))
    assert result['returned'] == 0
    lookup = corpus.evidence[result['lookup_evidence_id']]
    assert lookup['_artifact'] == 'verified_entity_lookup' and lookup['matched_roles'] == 0
    candidate = dict(answer='NO-SUCH-PROGRAM-93741 is not in the analyzed corpus registry. '
                            f'[{result["lookup_evidence_id"]}]',
                     mode='technical', status='complete', evidence_ids=[result['lookup_evidence_id']])
    assert answer_checks('Does the registry contain NO-SUCH-PROGRAM-93741?', candidate, corpus, [],
                         dict(output='other', scope='corpus')) == []


def test_loop_reaches_a_verified_negative_answer_after_the_refusal(corpus):
    question = 'Does the analyzed program registry contain NO-SUCH-PROGRAM-93741?'
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='callees', args=dict(programs=['NO-SUCH-PROGRAM-93741']))]),
        dict(action='tools', calls=[dict(tool='describe', args=dict(identifier='NO-SUCH-PROGRAM-93741'))]),
        dict(action='final', answer='NO-SUCH-PROGRAM-93741 is not in the analyzed program registry. [E1]',
             mode='technical', status='complete', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate(question, AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question=question, output='other', limit=None, scope='corpus'))
    assert result['status'] == 'complete', result['trace']
    assert any(step.get('status') == 'error' and 'not in the analyzed program registry' in step.get('error', '')
               for step in result['trace'])
    assert [step.get('tool') for step in result['trace'] if step.get('status') == 'ok'] == ['describe']
