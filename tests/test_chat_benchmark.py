"""Offline checks for independent grading and isolated conversation replay."""
from html import escape
import json
from types import SimpleNamespace

import pytest

from cobol_rag.chat_benchmark import export_cases, read_cases, replay, score


def reply(answer='OK', status='complete'):
    return dict(answer=answer, sources=[dict(source_file='source')],
                debug=dict(answer_status=status, status='accepted', session_context=dict(id='chat')),
                runtime=dict(duration_ms=30, memory_enabled=True, version=dict(running_commit='test')))


def test_overlapping_exports_keep_distinct_attempts_and_exclude_discarded_turns(tmp_path):
    def pair(trace):
        metadata = escape(json.dumps(dict(reply(), trace_id=trace)))
        return ('<section><h2>1. You</h2><div class="answer">A &amp; B?</div></section>'
                f'<section><h2>2. AI</h2><pre class="debug-raw">{metadata}</pre></section>')

    first, last = tmp_path / '1.html', tmp_path / '2.html'
    first.write_text(pair('one'))
    last.write_text(pair('one') + pair('two') + '<section><h2>3. You</h2><div class="answer">later</div></section>')
    cases = list(export_cases([last, first]))
    assert [(case['turn'], case['question']) for case in cases] == [(1, 'A & B?'), (2, 'A & B?')]
    manifest = tmp_path / 'cases.jsonl'
    manifest.write_text(json.dumps(cases[1]))
    with pytest.raises(ValueError, match='out-of-order'):
        read_cases(manifest)


def test_replay_preserves_sessions_and_recovers_the_same_request_once():
    sessions, pending = [], []

    def send(base, session):
        def post(question, request):
            sessions.append(session)
            if question == 'second':
                pending.append(request)
                raise TimeoutError()
            return reply()
        return post

    def recover(base, session):
        def lookup(request):
            assert session == sessions[0] and request == pending.pop()
            return reply()
        return lookup

    cases = [dict(session=n, question=q) for n, q in [(1, 'first'), (1, 'second'), (2, 'third')]]
    results = list(replay(cases, None, 'test', send, recover))
    assert sessions[0] == sessions[1] != sessions[2]
    assert not pending and [r['grade'] for r in results] == ['manual'] * 3


def test_measurement_checks_the_unit_value_source_and_status_independently():
    tools = SimpleNamespace(programs=['DEMO'], load=lambda p, f: dict(metrics=dict(total_lines=1234)))
    case = dict(oracle='program_measurement', args=dict(programs=['DEMO'], measure='total_lines'))
    valid = reply('DEMO — 1,234 physical source lines.')
    assert score(case, valid, tools)[0] == 'checks_passed'
    for wrong in [reply('DEMO — 1,234 metric records.'), reply('DEMO — 1 physical source lines.'),
                  dict(valid, sources=[]), reply(valid['answer'], 'partial')]:
        assert score(case, wrong, tools)[0] == 'check_failed'


def test_call_site_oracle_recomputes_winner_from_artifacts():
    types = {'LEFT': ['CALL', 'CICSLINK', 'CICSLINK'], 'RIGHT': ['CALL', 'CALL']}
    tools = SimpleNamespace(programs=list(types),
                            load=lambda p, f: dict(calls=[dict(call_type=t) for t in types[p]]))
    case = dict(oracle='program_measurement', args=dict(programs=list(types), measure='CALL', operation='maximum'))
    assert score(case, reply('RIGHT — 2 COBOL CALL sites.'), tools)[0] == 'checks_passed'
    assert score(case, reply('LEFT — 2 COBOL CALL sites.'), tools)[0] == 'check_failed'
