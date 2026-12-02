"""Model output-format failures seen in the 25 Nov debug exports.

Three shapes kept costing calls without changing what the model meant: `source`
called with start/end, `source_range` called with spans, and a final answer cut
off at the output limit that the model only saw as "Unterminated string". The
first two are exact equivalents of valid calls and are repaired losslessly; the
third is now named so the model can act on it. Synthetic evidence, no LLM.
"""
import json
import sys
from types import SimpleNamespace

import pytest

from cobol_rag.config import AppConfig
from cobol_rag.investigation import Budget, OutputTruncated, investigate, normalize_decision
from cobol_rag.investigation_protocol import decision_schema, validate_tool
from cobol_rag.investigation_recovery import RetryProgress
from test_investigation import FakeBudget


def only_call(tool, args):
    decision = normalize_decision(dict(action='tools', calls=[dict(tool=tool, args=args)]), None)
    [call] = decision['calls']
    return call


def test_source_with_start_and_end_becomes_the_equivalent_spans_read():
    args = dict(program='PDHVAL50', source_file='PDHVAL50.CBL', start=3128, end=3279)
    with pytest.raises(ValueError):
        validate_tool('source', args)   # what the export shows being rejected
    call = only_call('source', args)
    assert call['tool'] == 'source'
    assert call['args'] == dict(program='PDHVAL50', source_file='PDHVAL50.CBL', spans=[[3128, 3279]])
    validate_tool(call['tool'], call['args'])


def test_source_range_with_one_span_becomes_start_and_end():
    args = dict(program='PDHVAL50', source_file='PDHVAL50.CBL', spans=[[10082, 10104]])
    with pytest.raises(ValueError):
        validate_tool('source_range', args)
    call = only_call('source_range', args)
    assert call['tool'] == 'source_range'
    assert call['args'] == dict(program='PDHVAL50', source_file='PDHVAL50.CBL', start=10082, end=10104)
    validate_tool(call['tool'], call['args'])


def test_source_range_with_a_flat_pair_or_several_spans_keeps_every_line_requested():
    flat = only_call('source_range', dict(program='A', spans=[5, 9]))
    assert flat['args'] == dict(program='A', start=5, end=9)
    several = only_call('source_range', dict(program='A', spans=[[1, 3], [10, 12]]))
    assert several['tool'] == 'source' and several['args'] == dict(program='A', spans=[[1, 3], [10, 12]])
    validate_tool(several['tool'], several['args'])


@pytest.mark.parametrize('tool,args', [
    ('source', dict(program='A', paragraph='MAIN', start=1, end=9)),            # a paragraph read is not a line range
    ('source', dict(program='A', start=1)),                                     # incomplete range: never guess the end
    ('source', dict(program='A', start='1', end='9')),                          # not integers
    ('source', dict(program='A', spans=[[1, 2]], start=5, end=9)),              # conflicting representations
    ('source_range', dict(program='A', start=1, end=3, spans=[[7, 8]])),        # conflicting representations
    ('source_range', dict(program='A', spans=[['1', '3']])),                    # not integers
])
def test_ambiguous_shapes_are_left_alone_for_normal_validation(tool, args):
    assert only_call(tool, dict(args))['args'] == args


class Reply(SimpleNamespace):
    pass


def install_model(monkeypatch, content, done_reason):
    monkeypatch.setitem(sys.modules, 'llama_index.core.llms', SimpleNamespace(ChatMessage=lambda **kw: kw))

    def build(*args, **kwargs):
        def chat(*args, **kwargs):
            return Reply(message=SimpleNamespace(content=content), raw={'done_reason': done_reason})
        return SimpleNamespace(chat=chat)

    monkeypatch.setitem(sys.modules, 'cobol_rag.index', SimpleNamespace(build_llm=build))


CUT_OFF = json.dumps(dict(action='final', answer='x' * 40, mode='technical', status='complete',
                          evidence_ids=['E1']))[:-30]


def test_a_response_cut_off_at_the_output_limit_is_reported_as_truncated(monkeypatch):
    install_model(monkeypatch, CUT_OFF, 'length')
    budget = Budget(AppConfig())
    with pytest.raises(OutputTruncated) as raised:
        budget.call('Investigate', {}, decision_schema())
    message = str(raised.value)
    assert 'output limit' in message and 'shorter' in message
    assert 'Unterminated' not in message
    assert budget.model_events[-1]['status'] == 'output_truncated'


def test_invalid_json_without_the_length_stop_reason_is_not_called_truncated(monkeypatch):
    install_model(monkeypatch, CUT_OFF, 'stop')
    budget = Budget(AppConfig())
    with pytest.raises(json.JSONDecodeError):
        budget.call('Investigate', {}, decision_schema())
    assert budget.model_events[-1]['status'] == 'invalid_json'


def test_two_truncations_in_a_row_stop_the_retrying_but_one_does_not():
    retries = RetryProgress()
    message = str(OutputTruncated('limit reached', 4096))
    assert retries.repeated_protocol_error(message) is False
    assert retries.repeated_protocol_error(message) is True
    assert retries.repeated_protocol_error('some other failure') is False
    assert retries.repeated_protocol_error(message) is False


class RecordingBudget(FakeBudget):
    maximum = 8

    def __init__(self, responses):
        super().__init__(responses)
        self.payloads = []

    def call(self, system, payload=None, *args, **kwargs):
        self.payloads.append(payload)
        return super().call(system, payload, *args, **kwargs)


def test_the_loop_tells_the_model_it_was_cut_off_and_recovers(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    truncated = OutputTruncated('limit reached', 4096)
    budget = RecordingBudget([
        dict(action='tools', calls=[dict(tool='inventory', args={})]),
        truncated,
        dict(action='final', answer='The corpus has program A. [E1]', mode='technical', status='complete',
             evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    monkeypatch.setattr(sys.modules['cobol_rag.investigation_tools'].EvidenceTools, 'rows',
                        lambda self, program, table: [dict(source_file='A.CBL', name='A.CBL', program=program,
                                                           _artifact='files', _row_id='r1')])
    result = investigate('Which programs are analyzed?', AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question='Which programs are analyzed?', output='other',
                                               limit=None))
    assert result['status'] == 'complete', result['trace']
    after_cut = budget.payloads[2]
    assert any('output limit' in str(item) for item in after_cut['feedback']), after_cut['feedback']
