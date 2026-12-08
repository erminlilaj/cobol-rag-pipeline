"""Live model thinking in the UI, opt-in with COBOL_RAG_STREAM_THINKING.

The activity events never carry model text (test_activity_context checks that). Thinking
goes to a separate, bounded, per-conversation channel that the UI polls next to the events.
No LLM: the model client is a scripted stream.
"""
import json
import sys
from types import SimpleNamespace

import pytest

from cobol_rag import progress
from cobol_rag.config import AppConfig, LlmConfig, load_config


@pytest.fixture(autouse=True)
def clean():
    progress._runs.clear()
    yield
    progress._runs.clear()


def test_thinking_goes_to_its_own_bounded_channel_never_into_events(monkeypatch):
    monkeypatch.setattr(progress, 'MAX_THOUGHT_CHARS', 50)
    with progress.track('owner', 'run-1'):
        progress.think('First I check the calls. ')
        first = progress.snapshot('owner', 'run-1')
        assert first['thought'] == {'text': 'First I check the calls. ', 'total': 25, 'truncated': False}
        progress.think('Then the copybooks, then I compare both programs.')
    later = progress.snapshot('owner', 'run-1', thought_after=25)
    assert later['thought']['total'] == 74
    assert later['thought']['text'] == 'Then the copybooks, then I compare both programs.'
    old = progress.snapshot('owner', 'run-1', thought_after=0)       # the start fell out of the bound
    assert old['thought']['truncated'] is True and len(old['thought']['text']) == 50
    assert 'copybooks' not in json.dumps(old['events'])


def test_no_thought_key_when_nothing_was_thought_and_no_op_outside_a_run():
    progress.think('outside any request')                            # must not raise
    with progress.track('owner', 'run-2'):
        pass
    assert 'thought' not in progress.snapshot('owner', 'run-2')


def scripted_stream(chunks, final_json, calls):
    def stream_chat(messages, **kwargs):
        calls.append(('stream_chat', kwargs))
        for text in chunks:
            yield SimpleNamespace(additional_kwargs={'thinking_delta': text}, raw={},
                                  message=SimpleNamespace(content=''))
        yield SimpleNamespace(additional_kwargs={'thinking_delta': None},
                              raw={'done_reason': 'stop', 'prompt_eval_count': 900, 'eval_count': 120},
                              message=SimpleNamespace(content=json.dumps(final_json)))

    def chat(*args, **kwargs):
        calls.append(('chat', kwargs))
        return SimpleNamespace(raw={}, message=SimpleNamespace(content=json.dumps(final_json)))
    return SimpleNamespace(stream_chat=stream_chat, chat=chat)


def budget_with(monkeypatch, stream, built):
    from cobol_rag.investigation import Budget

    def build_llm(config, **kwargs):
        built.append((config, kwargs))
        return stream
    monkeypatch.setitem(sys.modules, 'llama_index.core.llms', SimpleNamespace(ChatMessage=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, 'cobol_rag.index', SimpleNamespace(build_llm=build_llm))
    return Budget


FINAL = dict(action='final', mode='technical', status='complete', answer='A draft.', evidence_ids=['E1'])


def test_opted_in_calls_stream_thinking_and_still_parse_the_reply(monkeypatch):
    calls, built = [], []
    Budget = budget_with(monkeypatch, scripted_stream(['I need ', 'the call list.'], FINAL, calls), built)
    config = AppConfig(llm=LlmConfig(stream_thinking=True))
    with progress.track('owner', 'run-3'):
        budget = Budget(config)
        result = budget.call('SYSTEM', {'question': 'q'}, phase='decision')
    assert result['answer'] == 'A draft.'
    assert [name for name, _ in calls] == ['stream_chat']
    used_config, kwargs = built[0]
    assert used_config.llm.thinking is True
    assert kwargs['max_output_tokens'] > 2048                       # thinking has its own headroom
    assert budget.token_reports == [{'input_tokens': 900, 'output_tokens': 120}]
    snap = progress.snapshot('owner', 'run-3')
    assert 'I need the call list.' in snap['thought']['text']
    assert 'model call 1' in snap['thought']['text']                 # each call is labelled
    assert 'I need' not in json.dumps(snap['events'])


def test_default_calls_do_not_stream_or_think(monkeypatch):
    calls, built = [], []
    Budget = budget_with(monkeypatch, scripted_stream(['hidden'], FINAL, calls), built)
    with progress.track('owner', 'run-4'):
        Budget(AppConfig()).call('SYSTEM', {'question': 'q'}, phase='decision')
    assert [name for name, _ in calls] == ['chat']
    assert built[0][0].llm.thinking is False
    assert 'thought' not in progress.snapshot('owner', 'run-4')


def test_a_stream_past_the_investigation_deadline_is_stopped(monkeypatch):
    from cobol_rag.investigation_tools import ToolError
    calls, built = [], []
    Budget = budget_with(monkeypatch, scripted_stream(['a', 'b', 'c'], FINAL, calls), built)
    budget = Budget(AppConfig(llm=LlmConfig(stream_thinking=True)))
    ticks = []

    def clock():                       # on time until the stream starts, then far past the deadline
        ticks.append(1)
        return 0.0 if not any(name == 'stream_chat' for name, _ in calls) else 10_000.0
    budget.deadline = 1000.0              # well above thinking_min_remaining_seconds
    monkeypatch.setattr('cobol_rag.investigation.time.monotonic', clock)
    with pytest.raises(ToolError, match='budget'):
        budget.call('SYSTEM', {'question': 'q'}, phase='decision')


def test_the_switch_reads_from_the_environment(monkeypatch, tmp_path):
    path = tmp_path / 'c.yaml'
    path.write_text('llm: {model: m}\n')
    assert load_config(path).llm.stream_thinking is False
    monkeypatch.setenv('COBOL_RAG_STREAM_THINKING', 'true')
    assert load_config(path).llm.stream_thinking is True


def test_the_progress_endpoint_returns_thinking_after_an_offset(monkeypatch):
    from fastapi.testclient import TestClient
    from cobol_rag import api
    with progress.track('owner', 'run-5'):
        progress.think('Checking PD1ER callers.')
        client = TestClient(api.app)
        data = client.get('/api/chat/progress/run-5?after=0&thought_after=9', headers={'X-Session-ID': 'owner'}).json()
    assert data['thought'] == {'text': 'PD1ER callers.', 'total': 23, 'truncated': False}


# Thinking per step (8 Dec): routine steps answer directly, runaway thinking
# is stopped and the step is asked again, and thinking stops near the deadline.

def test_routine_steps_answer_without_thinking_but_are_labelled(monkeypatch):
    calls, built = [], []
    Budget = budget_with(monkeypatch, scripted_stream(['should not think'], {'resolved_question': 'q'}, calls), built)
    with progress.track('owner', 'run-6'):
        budget = Budget(AppConfig(llm=LlmConfig(stream_thinking=True, thinking=True)))
        budget.call('SYSTEM', {'question': 'q'}, phase='resolution')
        budget.call('SYSTEM', {'question': 'q'}, phase='review')
    assert [name for name, _ in calls] == ['chat', 'chat']
    assert all(config.llm.thinking is False for config, _ in built)    # explicitly off, even with LLM_THINKING
    assert all(kwargs['max_output_tokens'] == 2048 for _, kwargs in built)
    assert [e['thinking'] for e in budget.model_events] == ['off', 'off']
    text = progress.snapshot('owner', 'run-6')['thought']['text']
    assert 'resolution · no thinking (routine step)' in text and 'should not think' not in text


def test_runaway_thinking_is_stopped_and_the_step_is_asked_again(monkeypatch):
    calls, built = [], []
    Budget = budget_with(monkeypatch, scripted_stream(['x' * 400] * 20, FINAL, calls), built)
    with progress.track('owner', 'run-7'):
        budget = Budget(AppConfig(llm=LlmConfig(stream_thinking=True, thinking_token_cap=1000)))
        result = budget.call('SYSTEM', {'question': 'q'}, phase='decision')
    assert result['answer'] == 'A draft.'
    assert [name for name, _ in calls] == ['stream_chat', 'chat']
    assert built[0][0].llm.thinking is True and built[1][0].llm.thinking is False
    assert budget.model_events[0]['thinking'] == 'capped'
    text = progress.snapshot('owner', 'run-7')['thought']['text']
    assert 'thinking stopped at about 1000 tokens' in text
    assert text.count('x') <= 1000 * 4 + 400                            # stopped near the cap


def test_little_time_left_means_no_thinking(monkeypatch):
    calls, built = [], []
    Budget = budget_with(monkeypatch, scripted_stream(['late'], FINAL, calls), built)
    with progress.track('owner', 'run-8'):
        budget = Budget(AppConfig(llm=LlmConfig(stream_thinking=True)))
        budget.deadline = __import__('time').monotonic() + 60
        budget.call('SYSTEM', {'question': 'q'}, phase='decision')
    assert [name for name, _ in calls] == ['chat']
    assert 'no thinking (little time left)' in progress.snapshot('owner', 'run-8')['thought']['text']


def test_thinking_steps_and_cap_read_from_the_environment(monkeypatch, tmp_path):
    path = tmp_path / 'c.yaml'
    path.write_text('llm: {model: m}\n')
    assert 'resolution' not in load_config(path).llm.thinking_phases
    monkeypatch.setenv('COBOL_RAG_THINKING_PHASES', 'all')
    monkeypatch.setenv('COBOL_RAG_THINKING_TOKEN_CAP', '4000')
    config = load_config(path)
    assert config.llm.thinking_phases == ('all',) and config.llm.thinking_token_cap == 4000
