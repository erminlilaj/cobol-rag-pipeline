"""Live thinking can be switched on and off from the UI, for the next questions."""
from types import SimpleNamespace

import pytest

from cobol_rag import api, runtime_info
from cobol_rag.config import AppConfig


@pytest.fixture(autouse=True)
def reset_switch():
    runtime_info.set_live_thinking(None)
    yield
    runtime_info.set_live_thinking(None)


def test_the_switch_overrides_the_env_value_until_reset():
    config = AppConfig()
    assert runtime_info.apply_overrides(config) is config
    runtime_info.set_live_thinking(True)
    assert runtime_info.apply_overrides(config).llm.stream_thinking is True
    assert runtime_info.settings_info(runtime_info.apply_overrides(config))['live_thinking_source'] == 'ui'
    runtime_info.set_live_thinking(None)
    assert runtime_info.apply_overrides(config).llm.stream_thinking is False
    assert runtime_info.settings_info(config)['live_thinking_source'] == 'env'
    with pytest.raises(ValueError):
        runtime_info.set_live_thinking('yes')


def client(monkeypatch, seen):
    from fastapi.testclient import TestClient

    class Session:
        config = AppConfig()
        state = SimpleNamespace(as_dict=lambda: {})

        def is_busy(self):
            return False

        def context_snapshot(self):
            return {'memory_enabled': False}

        def ask(self, message, target_program=None):
            seen.append(self.config.llm.stream_thinking)
            raise api.QueryError('stop after recording the setting')

    session = Session()
    monkeypatch.setattr(api, 'get_chat_session', lambda *a: session)
    return TestClient(api.app)


def test_the_api_switch_reaches_health_and_the_next_question(monkeypatch):
    seen = []
    http = client(monkeypatch, seen)
    on = http.post('/api/settings/thinking', json={'enabled': True}).json()['settings']
    assert on['live_thinking'] is True and on['live_thinking_source'] == 'ui'
    assert http.get('/api/health').json()['settings']['live_thinking'] is True
    http.post('/api/chat', json={'message': 'Which programs call X?'}, headers={'X-Session-ID': 's1'})
    http.post('/api/settings/thinking', json={'enabled': False})
    http.post('/api/chat', json={'message': 'Which programs call X?'}, headers={'X-Session-ID': 's1'})
    reset = http.post('/api/settings/thinking', json={'enabled': None}).json()['settings']
    http.post('/api/chat', json={'message': 'Which programs call X?'}, headers={'X-Session-ID': 's1'})
    assert seen == [True, False, False]                     # .env default here is off
    assert reset['live_thinking_source'] == 'env'
    assert http.post('/api/settings/thinking', json={'enabled': 'maybe'}).status_code == 422
