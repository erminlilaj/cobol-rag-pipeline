"""Check answers against facts computed from the live corpus, not against the validator.

An accepted answer is not necessarily a correct one: in the 25 Nov run the validator
accepted an answer that said a JCL DD was missing (it is in the JCL) and one that named
2 of 14 flagged copybooks. Each case here names an oracle that derives the expected
identifiers from the same artifacts the system reads, at run time, so the same case file
works on any corpus. The runner asks the real API and compares. A case whose corpus lacks
the data is skipped, not failed.

    python -m cobol_rag.answer_key --url http://localhost:8000 --dry-run     # show expectations only
    python -m cobol_rag.answer_key --url http://localhost:8000               # ask the API and check

Run it where the corpus is mounted (for example inside the rag-api container).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

NEGATION = {'NOT', 'NO', 'NONE', 'ABSENT', 'NEITHER', 'CANNOT', 'NEVER'}
DEFAULT_CASES = Path(__file__).resolve().parents[2] / 'evals' / 'answer_key_cases.jsonl'


class SkipCase(Exception):
    """The corpus does not hold what this case needs, so it says nothing about the system."""


@dataclass
class Expectation:
    include: frozenset = frozenset()           # identifiers that must each appear as a whole token
    include_text: frozenset = frozenset()      # qualified strings (dataset names) that must appear verbatim
    ordered: tuple = ()                        # identifiers that must appear in this order
    allowed_programs: frozenset | None = None  # any analyzed program the answer names must be in this set
    minimum: int | None = None                 # at least this many of `include` (for "up to N" lists)
    count: int | None = None                   # a number that must appear as a standalone number
    absent: str | None = None                  # a name the answer must report as not present
    note: str = ''
    unit: str | None = None
    comparison_group: frozenset = frozenset()
    exact_set: bool = False


AMBIGUOUS = 'Manual review required for ambiguous membership or attribution'


def listed_names(answer):
    """Extract membership only from explicit lists. Other prose needs manual review."""
    clean = re.sub(r'\[(?:Sources?\s+|E)[E\d,\s–-]+\]|[*\x60]', '', answer)
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    bullet = r"^(?:[-•]|\d+[.)])\s+"
    label = ''
    if any(re.match(bullet, line) for line in lines):
        if not re.match(bullet, lines[0]):
            label = lines.pop(0)
        if not all(re.match(bullet, line) for line in lines):
            return None
        parts = [re.sub(bullet, "", line).split(" · ", 1)[0].strip() for line in lines]
    elif len(lines) == 1:
        label, _, body = lines[0].partition(":")
        if not body:
            body, label = label, ''
        parts = re.split(r"\s*(?:,\s*(?:and\s+)?|;|\s+and\s+)\s*", body.strip().rstrip("."), flags=re.I)
    else:
        return None
    if re.search(r"\b(?:not|except|excluded|unresolved|no|non)\b", label, re.I):
        return None
    if not all(re.fullmatch(r"[\w$#@-]+", part) for part in parts):
        return None
    return {part.upper() for part in parts}



def tokens(text: str) -> list[str]:
    return re.findall(r'[A-Z0-9_$#@-]+', text.upper())


def check_answer(expected: Expectation, answer: str, programs: frozenset = frozenset()) -> list[str]:
    """Return what the answer gets wrong; empty means it matches the oracle."""
    found, upper = tokens(answer), answer.upper()
    present = set(found)
    failures = []
    if expected.exact_set:
        members = listed_names(answer)
        if members is None:
            return [AMBIGUOUS]
        present = members
        if extra := sorted(members - expected.include):
            failures.append(f'Unexpected set members: {extra[:12]}')
    missing = sorted(name for name in expected.include if name not in present)
    if expected.minimum is not None:
        if len(expected.include) - len(missing) < expected.minimum:
            failures.append(f'names {len(expected.include) - len(missing)} of the required at least '
                            f'{expected.minimum} expected: {sorted(expected.include)[:12]}')
    elif missing:
        failures.append(f'omits {len(missing)} expected: {missing[:12]}{"..." if len(missing) > 12 else ""}')
    for text in sorted(expected.include_text):
        if text.upper() not in upper:
            failures.append(f'does not state {text}')
    if expected.ordered:
        positions = [found.index(name) if name in present else -1 for name in expected.ordered]
        if -1 in positions or positions != sorted(positions):
            failures.append(f'wrong order or missing; expected {list(expected.ordered)}')
    if expected.allowed_programs is not None:
        extra = sorted((present & programs) - expected.allowed_programs)
        if extra:
            failures.append(f'names programs that do not qualify: {extra[:12]}')
    if expected.count is not None:
        numbers = {number.replace(',', '') for number in re.findall(r'(?<![\w.])\d[\d,]*(?![\w])', answer)}
        if str(expected.count) not in numbers:
            failures.append(f'does not state the count {expected.count}')
    if expected.unit and expected.count is not None:
        text = re.sub(r'(?<=\d),(?=\d)', '', re.sub(r'[*\x60]', '', answer))
        pattern = rf'(?<![\w.]){expected.count}\s+{re.escape(expected.unit)}\b'
        if not re.search(pattern, text, re.I):
            failures.append(f'expected {expected.count} {expected.unit} together')
        elif expected.include:
            group = programs | expected.comparison_group | expected.include
            matching = [line for line in re.split(r'[.!?;\n]+', text) if re.search(pattern, line, re.I)]
            if not any(set(tokens(line)) & group == expected.include
                       and len(re.findall(r'\d+\s+' + re.escape(expected.unit) + r'\b', line, re.I)) == 1
                       and not re.search(r"\b(?:no|not|never|incorrect)\b", line, re.I)
                       for line in matching):
                failures.append('Expected programs must be linked to the measured value')
    if expected.absent is not None:
        name = expected.absent.upper()
        entity = rf'(?<![\w$#@-]){re.escape(name)}(?![\w$#@-])'
        registry = r'(?:the\s+)?(?:(?:analyzed|indexed|program|COBOL)\s+)*(?:registry|corpus|index|catalogue|catalog|programs?)'
        text = re.sub(r'\[(?:Sources?\s+|E)[E\d,\s–-]+\]|[*\x60]', '', upper, flags=re.I).strip().rstrip('.').strip()
        subject = rf'(?:program\s+)?{entity}'
        location = rf'(?:\s+(?:in|from)\s+{registry})?'
        negative = (rf"{subject}\s+(?:(?:is|was)\s+)?(?:not (?:found|present|recorded|listed|indexed)|"
                    rf"absent|missing|does not (?:exist|appear)){location}|"
                    rf"{subject}\s+(?:is|was)\s+not in\s+{registry}|"
                    rf"no program (?:named |called )?{entity}\s+(?:was|is)\s+found{location}|"
                    rf"{registry}\s+(?:does not (?:contain|include|list)|has no entry for)\s+{subject}|"
                    rf"(?:cannot find|could not find|no entry for)\s+{subject}{location}")
        if not re.fullmatch(negative, text, re.I):
            if re.search(entity, text, re.I) and re.search(r'\b(?:neither|no evidence|no indication|no record|not clear|unclear)\b', text, re.I):
                failures.append(AMBIGUOUS)
            elif not re.search(entity, text, re.I) or re.search(
                    rf"{subject}\s+(?:exists\b|is (?:present|listed|in)\b|was found\b)", text, re.I):
                failures.append(f'does not report {name} as not present')
            else:
                failures.append(AMBIGUOUS)
    return failures


# --- oracles: expected facts from the live corpus -------------------------------------

def _targets(tools, program: str) -> set[str]:
    try:
        rows = tools.rows(program, 'calls')
    except Exception as error:
        raise SkipCase(f'{program}: {error}') from error
    return {str(row['target']).upper() for row in rows
            if row.get('target') and row.get('target_kind') != 'unresolved_variable'}


def _copybooks(tools, program: str) -> list[str]:
    try:
        return sorted({str(row['copybook']).upper() for row in tools.rows(program, 'copybooks') if row.get('copybook')})
    except Exception as error:
        raise SkipCase(f'{program}: {error}') from error


def call_targets(tools, programs):
    [program] = programs
    return Expectation(exact_set=True, include=frozenset(_targets(tools, program)), note=f'{program} calls')


def shared_call_targets(tools, programs):
    first, second = programs
    return Expectation(exact_set=True, include=frozenset(_targets(tools, first) & _targets(tools, second)), note='shared call targets')


def exclusive_call_targets(tools, programs):
    first, second = programs
    return Expectation(exact_set=True, include=frozenset(_targets(tools, first) - _targets(tools, second)),
                       note=f'called by {first} and not by {second}')


def callers_of(tools, target, limit=None):
    callers = set()
    for program in tools.programs:
        try:
            if str(target).upper() in _targets(tools, program):
                callers.add(program)
        except SkipCase:
            continue
    if not callers:
        raise SkipCase(f'no analyzed program calls {target}')
    return Expectation(include=frozenset(callers), minimum=min(limit, len(callers)) if limit else None,
                       allowed_programs=frozenset(callers | {str(target).upper()}), note=f'callers of {target}')


def shared_copybooks(tools, programs):
    first, second = programs
    return Expectation(exact_set=True, include=frozenset(set(_copybooks(tools, first)) & set(_copybooks(tools, second))),
                       note='shared copybooks')


def first_copybooks(tools, program, count):
    names = _copybooks(tools, program)[:count]
    return Expectation(include=frozenset(names), ordered=tuple(names), note=f'first {count} copybooks of {program}')


def source_member_count(tools, program):
    try:
        return Expectation(count=len(tools.rows(program, 'files')), note=f'source members of {program}')
    except Exception as error:
        raise SkipCase(f'{program}: {error}') from error


def needs_review_copybooks(tools, program):
    try:
        content = tools.load(program, 'architecture.unused_copybooks.json').get('content', {})
    except Exception as error:
        raise SkipCase(f'{program}: {error}') from error
    names = content.get('needs_review_copybooks')
    if not isinstance(names, list) or not names:
        raise SkipCase(f'{program}: no review candidates recorded')
    return Expectation(include=frozenset(str(name).upper() for name in names), note=f'review candidates of {program}')


def registry_absent(tools, name):
    if str(name).upper() in tools.programs:
        raise SkipCase(f'{name} is in the registry, so it is not a negative control here')
    return Expectation(absent=str(name), note='absent from the registry')


def jcl_job_and_step(tools, program):
    try:
        rows = tools.rows(program, 'jcl_steps')
    except Exception as error:
        raise SkipCase(f'{program}: {error}') from error
    if not rows:
        raise SkipCase(f'{program}: no linked JCL steps recorded')
    names = {str(row[key]).upper() for row in rows for key in ('job', 'step_name') if row.get(key)}
    return Expectation(include=frozenset(names), note=f'JCL job and step of {program}')


def jcl_dd_dataset(tools, program, ddname, job=None, step=None):
    try:
        rows = tools.rows(program, 'jcl_datasets')
    except Exception as error:
        raise SkipCase(f'{program}: {error}') from error
    wanted = [row for row in rows if str(row.get('ddname', '')).upper() == ddname.upper()
              and (job is None or str(row.get('job', '')).upper() == job.upper())
              and (step is None or str(row.get('step_name', '')).upper() == step.upper())]
    datasets = {str(row['dsn']).upper() for row in wanted if row.get('dsn')}
    if not datasets:
        raise SkipCase(f'{program}: no dataset recorded for DD {ddname}')
    return Expectation(include_text=frozenset(datasets), note=f'dataset of DD {ddname}')


def program_measurement(tools, programs, measure, operation='value'):
    """Read the artifacts directly, independently of the RAG measurement executor."""
    units = {'total_lines': 'physical source lines', 'total_procedure_paragraphs': 'source procedure paragraphs',
             'CALL': 'COBOL CALL', 'CICSLINK': 'CICS LINK', 'CICSXCTL': 'CICS XCTL'}
    if measure not in units or not programs or operation not in {'value', 'maximum', 'minimum', 'sum'}:
        raise ValueError('Specify a supported measurement and aggregation.')
    if operation in {'maximum', 'minimum'} and len(set(programs)) < 2:
        raise ValueError('Comparisons need at least two distinct programs.')
    if operation == 'value' and len(programs) != 1:
        raise ValueError('A single value requires one program.')
    values = {}
    for program in programs:
        try:
            if measure.startswith('total_'):
                value = tools.load(program, 'program.comments.json')['metrics'][measure]
            else:
                records = tools.load(program, 'architecture.call_parameters.json')['calls']
                value = sum(record['call_type'] == measure for record in records)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise SkipCase(f'No independent {measure} measurement for {program}: {exc}') from exc
        if type(value) is not int:
            raise SkipCase(f'Missing {measure} for {program}')
        values[program] = value
    if operation in {'maximum', 'minimum'}:
        count = (max if operation == 'maximum' else min)(values.values())
        names = {p for p, value in values.items() if value == count}
    else:
        count, names = sum(values.values()), set(programs)
    return Expectation(include=frozenset(names), count=count, unit=units[measure],
                       comparison_group=frozenset(programs) if operation in {'maximum', 'minimum'} else frozenset(),
                       note=f'{operation} of {measure} across {len(values)} programs')


def copybook_set(tools, program, operation='all', other=None):
    names = set(_copybooks(tools, program))
    if operation == 'shared_elsewhere':
        others = set()
        for owner in tools.programs:
            if owner != program:
                others.update(_copybooks(tools, owner))
        names.intersection_update(others)
    elif operation == 'exclusive' and other:
        names.difference_update(_copybooks(tools, other))
    elif operation != 'all':
        raise ValueError('Specify all, shared_elsewhere or exclusive with a second program.')
    if not names:
        raise SkipCase('Review the empty set and its coverage manually.')
    return Expectation(exact_set=True, include=frozenset(names), note=f'{operation} copybooks of {program}')


ORACLES: dict[str, Callable[..., Expectation]] = {
    'program_measurement': program_measurement, 'copybook_set': copybook_set,
    'call_targets': call_targets, 'shared_call_targets': shared_call_targets,
    'exclusive_call_targets': exclusive_call_targets, 'callers_of': callers_of,
    'shared_copybooks': shared_copybooks, 'first_copybooks': first_copybooks,
    'source_member_count': source_member_count, 'needs_review_copybooks': needs_review_copybooks,
    'registry_absent': registry_absent, 'jcl_job_and_step': jcl_job_and_step, 'jcl_dd_dataset': jcl_dd_dataset,
}


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = [case['id'] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError('answer key case ids must be unique')
    for case in cases:
        if case.get('oracle') not in ORACLES or not case.get('question'):
            raise ValueError(f"invalid answer key case {case.get('id')!r}")
    return cases


# --- running ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    case_id: str
    status: str                       # pass | fail | skipped | error
    question: str = ''
    failures: list[str] = field(default_factory=list)
    note: str = ''
    seconds: float | None = None
    server_ms: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    validator: str = 'unknown'        # accepted | rejected | unknown
    accepted_but_wrong: bool = False
    answer: str = ''


def expectation_for(case: dict[str, Any], tools) -> Expectation:
    return ORACLES[case['oracle']](tools, **case.get('args', {}))


def run_case(case, tools, post, *, recover=None, clock=time.monotonic) -> CaseResult:
    result = CaseResult(case_id=case['id'], status='error', question=case['question'])
    try:
        expected = expectation_for(case, tools)
    except SkipCase as skip:
        result.status, result.note = 'skipped', str(skip)
        return result
    request_id = f"key-{uuid.uuid4().hex[:12]}"
    started = clock()
    try:
        payload = post(case['question'], request_id)
    except (OSError, urllib.error.URLError, TimeoutError) as error:
        payload = recover(request_id) if recover else None
        if payload is None:
            result.note = f'no answer received: {error}'
            return result
        result.note = 'answer recovered after the connection dropped'
    result.seconds = round(clock() - started, 1)
    answer = str(payload.get('answer', ''))
    runtime = payload.get('runtime') or {}
    usage = runtime.get('token_usage') or {}
    debug = payload.get('debug') or {}
    result.answer = answer[:600]
    result.server_ms = runtime.get('duration_ms')
    result.tokens_in, result.tokens_out = usage.get('input_tokens'), usage.get('output_tokens')
    status = debug.get('status')
    result.validator = 'accepted' if status == 'accepted' else 'rejected' if status == 'rejected' else 'unknown'
    result.failures = check_answer(expected, answer, frozenset(tools.programs))
    if expected.absent and result.failures == [AMBIGUOUS]:
        result.status, result.note = 'skipped', AMBIGUOUS
        return result
    result.status = 'pass' if not result.failures else 'fail'
    result.accepted_but_wrong = result.status == 'fail' and result.validator == 'accepted'
    result.note = (result.note + ' | ' if result.note else '') + expected.note
    return result


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    scored = [r for r in results if r.status in {'pass', 'fail'}]
    timed = [r.seconds for r in scored if r.seconds is not None]
    return {'cases': len(results), 'passed': sum(r.status == 'pass' for r in results),
            'failed': sum(r.status == 'fail' for r in results), 'skipped': sum(r.status == 'skipped' for r in results),
            'errors': sum(r.status == 'error' for r in results),
            'accuracy': round(sum(r.status == 'pass' for r in scored) / len(scored), 3) if scored else None,
            'accepted_but_wrong': [r.case_id for r in results if r.accepted_but_wrong],
            'median_seconds': round(statistics.median(timed), 1) if timed else None,
            'tokens_in': sum(r.tokens_in or 0 for r in scored), 'tokens_out': sum(r.tokens_out or 0 for r in scored)}


def render_markdown(results: list[CaseResult], summary: dict[str, Any]) -> str:
    lines = ['# Answer key report', '',
             f"{summary['passed']} passed, {summary['failed']} failed, {summary['skipped']} skipped, "
             f"{summary['errors']} errors; accuracy {summary['accuracy']}; median {summary['median_seconds']} s.", '',
             f"Accepted by the validator but wrong: {summary['accepted_but_wrong'] or 'none'}", '',
             '| Case | Result | Validator | Seconds | Problems |', '|---|---|---|---|---|']
    for r in results:
        problems = '; '.join(r.failures) if r.failures else r.note
        lines.append(f"| {r.case_id} | {r.status} | {r.validator} | {r.seconds if r.seconds is not None else ''} | "
                     f"{problems.replace('|', '/')[:200]} |")
    return '\n'.join(lines) + '\n'


# --- HTTP and command line ----------------------------------------------------------------

def http_json(method, url, body=None, session='answer-key', timeout=1200):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={'Content-Type': 'application/json', 'X-Session-ID': session})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode() or 'null')


def make_post(base, session):
    return lambda question, request_id: http_json('POST', f'{base}/api/chat',
                                                  {'message': question, 'request_id': request_id}, session)[1]


def make_recover(base, session, wait_seconds=1200, interval=5):
    def recover(request_id):
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            try:
                status, body = http_json('GET', f'{base}/api/chat/result/{request_id}', session=session, timeout=30)
            except urllib.error.HTTPError:
                return None
            except (OSError, urllib.error.URLError):
                body, status = None, 0
            if status == 200 and body:
                return body
            time.sleep(interval)
        return None
    return recover


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://localhost:8000')
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--config', type=Path, default=Path('config/default.yaml'),
                        help='runtime config of the corpus under test (default: config/default.yaml)')
    parser.add_argument('--only', help='comma-separated case ids')
    parser.add_argument('--dry-run', action='store_true', help='print the expected facts, ask nothing')
    parser.add_argument('--report-dir', type=Path, default=Path('data/eval'))
    args = parser.parse_args(argv)
    from cobol_rag.config import load_config
    from cobol_rag.investigation_tools import EvidenceTools
    tools = EvidenceTools(load_config(args.config))
    cases = load_cases(args.cases)
    if args.only:
        wanted = set(args.only.split(','))
        cases = [case for case in cases if case['id'] in wanted]
    if not tools.programs:
        print('No analyzed corpus found here; run this where the final_scripts corpus is mounted.', file=sys.stderr)
        return 2
    if args.dry_run:
        for case in cases:
            try:
                expected = expectation_for(case, tools)
                print(f"{case['id']}: {expected.note}: include={sorted(expected.include)[:10]} text={sorted(expected.include_text)} "
                      f"count={expected.count} absent={expected.absent}")
            except SkipCase as skip:
                print(f"{case['id']}: SKIPPED ({skip})")
        return 0
    session = f'answer-key-{uuid.uuid4().hex[:8]}'
    post, recover = make_post(args.url.rstrip('/'), session), make_recover(args.url.rstrip('/'), session)
    results = []
    for case in cases:
        outcome = run_case(case, tools, post, recover=recover)
        results.append(outcome)
        flag = ' ACCEPTED-BUT-WRONG' if outcome.accepted_but_wrong else ''
        print(f"{outcome.status.upper():7} {case['id']:28} {outcome.seconds if outcome.seconds is not None else '-':>7}s "
              f"{'; '.join(outcome.failures) or outcome.note}{flag}", flush=True)
    summary = summarize(results)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (args.report_dir / f'answer-key-{stamp}.json').write_text(
        json.dumps({'summary': summary, 'results': [r.__dict__ for r in results]}, indent=2, ensure_ascii=False) + '\n')
    (args.report_dir / f'answer-key-{stamp}.md').write_text(render_markdown(results, summary))
    print(f"\n{summary['passed']} passed, {summary['failed']} failed, {summary['skipped']} skipped, "
          f"{summary['errors']} errors; accepted but wrong: {summary['accepted_but_wrong'] or 'none'}")
    print(f"Reports: {args.report_dir}/answer-key-{stamp}.(json|md)")
    return 0 if summary['failed'] == 0 and summary['errors'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
