"""A long answer that finishes after the browser stopped waiting must not be lost.

In the 25 Nov run two questions ended as "Connection error ... the server may still be
processing" although the server finished them. The finished answer is now kept briefly by
(conversation, request id) and can be fetched. Real API, synthetic session, no LLM.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from cobol_rag import progress


@pytest.fixture(autouse=True)
def clean():
    from cobol_rag import api
    progress._runs.clear()
    api._chat_results.clear()
    yield
    progress._runs.clear()
    api._chat_results.clear()


def client_with(monkeypatch, ask):
    from fastapi.testclient import TestClient
    from cobol_rag import api
    from cobol_rag.config import AppConfig

    class Session:
        config = AppConfig()
        state = SimpleNamespace(as_dict=lambda: {})

        def context_snapshot(self):
            return {'memory_enabled': False}

        def ask(self, message, target_program=None):
            return ask(message)

    monkeypatch.setattr(api, 'get_chat_session', lambda *a: Session())
    return TestClient(api.app)


def answer(message, text='Supported answer.'):
    from cobol_rag.query import QueryAnswer
    return QueryAnswer(question=message, answer=text, sources=[], debug={'status': 'accepted'})


OWNER = {'X-Session-ID': 'owner'}


def test_a_finished_answer_can_be_fetched_by_its_request_id(monkeypatch):
    client = client_with(monkeypatch, answer)
    sent = client.post('/api/chat', headers=OWNER, json={'message': 'Explain DEMO', 'request_id': 'run-1'})
    assert sent.status_code == 200
    fetched = client.get('/api/chat/result/run-1', headers=OWNER)
    assert fetched.status_code == 200
    assert fetched.json() == sent.json()
    assert fetched.json()['answer'] == 'Supported answer.'


def test_the_answer_is_private_to_its_conversation_and_unknown_ids_are_404(monkeypatch):
    client = client_with(monkeypatch, answer)
    client.post('/api/chat', headers=OWNER, json={'message': 'Explain DEMO', 'request_id': 'run-1'})
    assert client.get('/api/chat/result/run-1', headers={'X-Session-ID': 'other'}).status_code == 404
    assert client.get('/api/chat/result/run-1').status_code == 404            # no conversation id at all
    assert client.get('/api/chat/result/never-sent', headers=OWNER).status_code == 404
    assert client.get('/api/chat/result/bad id!', headers=OWNER).status_code == 400


def test_a_running_request_says_so_and_then_delivers_the_answer(monkeypatch):
    started, finish = Event(), Event()

    def slow(message):
        started.set()
        assert finish.wait(5)
        return answer(message, 'Finished late.')

    client = client_with(monkeypatch, slow)
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(client.post, '/api/chat', headers=OWNER,
                                json={'message': 'Explain DEMO', 'request_id': 'run-1'})
        try:
            assert started.wait(5)
            waiting = client.get('/api/chat/result/run-1', headers=OWNER)
            assert waiting.status_code == 202 and waiting.json() == {'status': 'running'}
        finally:
            finish.set()
        assert future.result(timeout=5).status_code == 200
    assert client.get('/api/chat/result/run-1', headers=OWNER).json()['answer'] == 'Finished late.'


def test_a_request_that_failed_leaves_nothing_to_recover(monkeypatch):
    from cobol_rag.query import QueryError

    def refuse(message):
        raise QueryError('cannot answer')

    client = client_with(monkeypatch, refuse)
    assert client.post('/api/chat', headers=OWNER,
                       json={'message': 'Explain DEMO', 'request_id': 'run-1'}).status_code == 400
    assert client.get('/api/chat/result/run-1', headers=OWNER).status_code == 404


def test_the_store_is_bounded_and_answers_expire(monkeypatch):
    from cobol_rag import api
    for index in range(api._MAX_CHAT_RESULTS + 4):
        api._remember_chat_result('owner', f'run-{index}', {'answer': str(index)})
    assert len(api._chat_results) == api._MAX_CHAT_RESULTS
    assert api._recall_chat_result('owner', 'run-0') is None                       # oldest evicted
    assert api._recall_chat_result('owner', f'run-{api._MAX_CHAT_RESULTS + 3}') == {'answer': str(api._MAX_CHAT_RESULTS + 3)}
    monkeypatch.setattr(api, '_CHAT_RESULT_TTL_SECONDS', 0)
    assert api._recall_chat_result('owner', f'run-{api._MAX_CHAT_RESULTS + 3}') is None
