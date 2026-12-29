"""Replay a JSONL conversation benchmark in isolated API sessions, in order.

Run with --live on the machine with the indexed corpus. Without --live, validate
the manifest and summarize its baseline. Only questions are sent to the API.
"""
import argparse
from collections import Counter
import html
import inspect
import json
from pathlib import Path
import statistics
import uuid
from urllib.error import HTTPError

from cobol_rag import answer_key as key
from cobol_rag.export_summary import ANSWER, RAW, SECTION


def export_cases(paths):
    """Deduplicate overlapping snapshots by trace and preserve conversation boundaries."""
    seen, groups = set(), {}
    for path in sorted(paths):
        question = None
        for match in SECTION.finditer(path.read_text(encoding='utf-8')):
            body = match[3]
            if match[2] == 'You':
                text = ANSWER.search(body)
                question = html.unescape(text[1]).strip() if text else None
                continue
            raw = RAW.search(body)
            if not raw or not question:
                question = None
                continue
            data = json.loads(html.unescape(raw[1]))
            trace = data['trace_id']
            if trace in seen:
                question = None
                continue
            seen.add(trace)
            debug, runtime = data['debug'], data['runtime']
            session = (debug.get('session_context') or {}).get('id') or str(path)
            group = groups.setdefault(session, [])
            group.append(dict(question=question, baseline=debug['answer_status'],
                              baseline_ms=runtime['duration_ms'], build=runtime['version']['running_commit']))
            question = None
    for number, group in enumerate(groups.values(), 1):
        for turn, case in enumerate(group, 1):
            yield dict(id=f'chat{number:02d}-{turn:02d}', session=number, turn=turn, **case)


def read_cases(path):
    cases = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not cases or len({case['id'] for case in cases}) != len(cases):
        raise ValueError('Expected a non-empty benchmark with unique IDs.')
    turns = Counter()
    for case in cases:
        turns[case['session']] += 1
        if not case['question'].strip() or turns[case['session']] != case['turn']:
            raise ValueError(f"Missing question or out-of-order turn {case['id']}")
        if 'oracle' in case:
            if case['oracle'] not in key.ORACLES:
                raise ValueError(f"Unknown oracle for {case['id']}")
            inspect.signature(key.ORACLES[case['oracle']]).bind(None, **case.get('args', {}))
    return cases


def score(case, payload, tools):
    """Check selected facts independently. Unscored prose always needs human review."""
    debug = payload['debug']
    status = debug['answer_status']
    failures = []
    grade = 'manual'
    if 'oracle' in case:
        try:
            expected = key.expectation_for(case, tools)
        except key.SkipCase as skip:
            return 'manual', [str(skip)]
        if not (expected.include or expected.include_text or expected.absent or expected.count is not None):
            return 'manual', ['Empty expectation requires review of corpus coverage']
        failures = key.check_answer(expected, payload.get('answer', ''), frozenset(tools.programs))
        if failures == [key.AMBIGUOUS] and status == 'complete' and debug.get('status') == 'accepted' and payload.get('sources'):
            return 'manual', failures
        if not payload.get('sources'):
            failures.append('No supporting source')
        if status != 'complete' or debug.get('status') != 'accepted':
            failures.append('Incomplete or rejected answer')
        grade = 'check_failed' if failures else 'checks_passed'
    return grade, failures


def replay(cases, tools, base, send=key.make_post, recover=key.make_recover):
    run = uuid.uuid4().hex
    sessions = {}
    blocked = {}
    for case in cases:
        group = case['session']
        if group in blocked:
            yield dict(**case, status='skipped', grade='manual', elapsed_ms=None,
                       failures=[f"Unresolved prior request {blocked[group]} in this conversation"])
            continue
        if group not in sessions:
            session = f'bench-{run}-{group}'
            sessions[group] = send(base, session), recover(base, session)
        post, lookup = sessions[group]
        request = f"bench-{uuid.uuid4().hex}"
        try:
            data = post(case['question'], request)
        except OSError as exc:
            # Never resubmit a turn. A lost response can already have updated memory.
            data = lookup(request)
            if not data:
                definitive = isinstance(exc, HTTPError) and exc.code in {400, 422, 500}
                if not definitive:
                    blocked[group] = request
                yield dict(**case, status='failed' if definitive else 'unresolved',
                           request_id=request, grade='check_failed', elapsed_ms=None,
                           http_status=exc.code if isinstance(exc, HTTPError) else None,
                           failures=[f'HTTP {exc.code}' if isinstance(exc, HTTPError) else type(exc).__name__])
                continue
        grade, failures = score(case, data, tools)
        runtime = data['runtime']
        if not runtime.get('memory_enabled'):
            raise RuntimeError('Memory disabled during conversation benchmark.')
        yield dict(**case, status=data['debug']['answer_status'], elapsed_ms=runtime['duration_ms'],
                   running_commit=runtime['version']['running_commit'], trace=data.get('trace_id'),
                   model=runtime.get('llm'), thinking=runtime.get('settings', {}).get('live_thinking'),
                   model_calls=data['debug'].get('investigation', {}).get('model_calls'),
                   answer=data['answer'], sources=[s.get('source_file') for s in data.get('sources', [])],
                   grade=grade, failures=failures)


def summary(rows, status, duration):
    times = [row[duration] for row in rows if row[duration] is not None]
    return dict(turns=len(rows), sessions=len({row['session'] for row in rows}),
                outcomes=dict(Counter(row[status] for row in rows)),
                median_seconds=round(statistics.median(times) / 1000, 2) if times else None)


def resume_plan(cases, report, commit, model=None):
    """Reuse only whole sessions from this build. A crash may truncate the last write."""
    original = {case['id']: case for case in cases}
    done = {}
    seen = set()
    with report.open('rb') as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if not line.endswith(b'\n'):
                    break
                raise
            case = original.get(row['id'])
            if not case or row['id'] in seen or any(row.get(k) != case.get(k) for k in (
                    'question', 'session', 'turn', 'oracle', 'args')):
                raise ValueError('Resume report does not match the benchmark or repeats a turn.')
            seen.add(row['id'])
            if row.get('running_commit') and row['running_commit'] != commit:
                raise ValueError('Resume report uses a different running commit.')
            if model and row.get('model') and row['model'] != model:
                raise ValueError('Resume report uses a different model.')
            # Completed HTTP failures are results, not interruptions. Only carry
            # them forward with the build/model identity captured by this run.
            terminal_error = (row.get('status') == 'failed' and row.get('http_status') in {400, 422, 500}
                              and row.get('run_commit') == commit and row.get('run_model') == model)
            if terminal_error:
                done[row['id']] = row
            elif row.get('status') in {'complete', 'partial', 'failed'} and row.get('elapsed_ms') is not None:
                if model and not row.get('model'):
                    raise ValueError('Missing model identity in the prior report.')
                if not commit or row.get('running_commit') != commit:
                    raise ValueError('Cannot verify the build of a prior answer.')
                done[row['id']] = row
    pending = {case['session'] for case in cases if case['id'] not in done}
    return ([done[c['id']] for c in cases if c['session'] not in pending],
            [c for c in cases if c['session'] in pending])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('--prepare', type=Path, nargs='+', help='Create cases from local debug exports')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--url', default='http://localhost:8000')
    parser.add_argument('--config', type=Path, default=Path('config/default.yaml'))
    parser.add_argument('--report', type=Path)
    parser.add_argument('--resume', type=Path, help='Replay incomplete or interrupted sessions into a new report')
    args = parser.parse_args()
    if args.resume and not args.live:
        parser.error('--resume requires --live')
    if args.prepare:
        if args.live:
            parser.error('Prepare cases separately from live execution.')
        cases = list(export_cases(args.prepare))
        if not cases:
            parser.error('No question and debug pairs in the supplied files.')
        with args.cases.open('x', encoding='utf-8') as output:
            for case in cases:
                print(json.dumps(case, ensure_ascii=False), file=output)
    cases = read_cases(args.cases)
    print('Baseline', summary(cases, 'baseline', 'baseline_ms'))
    if not args.live:
        return 0
    if not args.report:
        parser.error('Provide a new --report JSONL path for live results.')
    from cobol_rag.config import load_config
    from cobol_rag.investigation_tools import EvidenceTools
    base = args.url.rstrip('/')
    health = key.http_json('GET', base + '/api/health', timeout=10)[1]
    if not health.get('memory_enabled') or health.get('version', {}).get('restart_needed'):
        parser.error('Conversation replay requires memory enabled and the running build in sync.')
    commit = health.get('version', {}).get('running_commit')
    if not commit:
        parser.error('Cannot identify the running commit.')
    rows = []
    if args.resume:
        rows, cases = resume_plan(cases, args.resume, commit, health.get('llm'))
        if not cases:
            print('No interrupted conversations.')
            return 0
    tools = EvidenceTools(load_config(args.config))
    if not tools.programs:
        parser.error('Run in the API environment with the benchmark corpus mounted.')
    with args.report.open('x', encoding='utf-8') as output:
        for prior in rows:
            print(json.dumps(prior, ensure_ascii=False), file=output, flush=True)
        for row in replay(cases, tools, base):
            if row.get('http_status'):
                row.update(run_commit=commit, run_model=health.get('llm'))
            if health.get('llm') and row.get('model', health['llm']) != health['llm']:
                raise RuntimeError('Model changed during replay. Stopping before mixing results.')
            if row.get('running_commit', commit) != commit:
                raise RuntimeError('Running commit changed during replay. Stopping before mixing builds.')
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
            print(row['id'], row['status'], row['grade'], row['elapsed_ms'], flush=True)
            rows.append(row)
    print('Replay', summary(rows, 'status', 'elapsed_ms'))
    print('Checks', dict(Counter(row['grade'] for row in rows)))
    return int(any(row['grade'] == 'check_failed' or row['status'] == 'failed' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
