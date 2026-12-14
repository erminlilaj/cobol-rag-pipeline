"""Summarize a "Download + Debug" chat export as metadata only, safe to share.

The export keeps every answer's full diagnostics, which include source lines, evidence and
draft answers from the analyzed corpus. This reads only status, timing, token, model-call
and tool-name fields, and masks identifiers, literals and paths in validation reasons.
Answers, evidence, tool arguments and questions are never printed (questions only with
--with-questions).

Standard library only, Python 3.9+, so it runs directly on the machine holding the export:

    python3 src/cobol_rag/export_summary.py ~/Downloads/cobol-rag-chat.html
"""
import argparse
import html
import json
import re
import sys

SECTION = re.compile(r'<section><h2>(\d+)\. (You|AI)</h2>(.*?)</section>', re.S)
RAW = re.compile(r'<pre class="debug-raw">(.*?)</pre>', re.S)
ANSWER = re.compile(r'<div class="answer">(.*?)</div>', re.S)


def mask(text, limit=120):
    """Keep the kind of a reason, never the names, values or paths it quotes."""
    text = str(text)
    if ':' in text:
        text = text.split(':', 1)[0]
    text = re.sub(r"'[^']*'|\"[^\"]*\"", '<value>', text)
    text = re.sub(r'\S*/\S+', '<path>', text)
    text = re.sub(r'\b[A-Z][A-Z0-9_-]{3,}\b', '<name>', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:limit] + ('…' if len(text) > limit else '')


def _seconds(milliseconds):
    return round(milliseconds / 1000, 1) if isinstance(milliseconds, (int, float)) else None


def _turn(number, metadata):
    debug = metadata.get('debug') or {}
    runtime = metadata.get('runtime') or {}
    usage = runtime.get('token_usage') or {}
    investigation = debug.get('investigation') or {}
    validation = debug.get('validation') or {}
    evidence = (debug.get('retrieval') or {}).get('evidence') or []
    steps = investigation.get('steps') or (debug.get('plan') or {}).get('steps') or []
    session = debug.get('session_context') or metadata.get('session_context') or {}
    passed = validation.get('passed')
    memory = session.get('memory_enabled', runtime.get('memory_enabled'))
    return {
        'question': number,
        'status': str(debug.get('status') or 'unknown'),
        'validation': 'passed' if passed is True else 'failed' if passed is False else 'n/a',
        'route': str(investigation.get('route') or (debug.get('plan') or {}).get('route') or 'n/a'),
        'seconds': _seconds(runtime.get('duration_ms')),
        'tokens_in': usage.get('input_tokens'), 'tokens_out': usage.get('output_tokens'),
        'evidence': len(evidence), 'cited': sum(1 for item in evidence if item.get('cited') is True),
        'memory': ('on (revision %s)' % session.get('revision')) if memory is True else 'off' if memory is False else 'unknown',
        # System-written: commit, thinking and time limits (absent before 14 Dec exports).
        'runtime_label': runtime.get('label') if isinstance(runtime.get('label'), str) else None,
        'model_calls': [{'call': event.get('call'), 'phase': str(event.get('phase')), 'status': str(event.get('status')),
                         'seconds': _seconds(event.get('duration_ms')),
                         'tokens_in': (event.get('token_usage') or {}).get('input_tokens'),
                         'tokens_out': (event.get('token_usage') or {}).get('output_tokens'),
                         'stop': event.get('stop_reason'),
                         **({'thinking': str(event['thinking'])} if event.get('thinking') else {})}
                        for event in investigation.get('model_events') or []],
        'tools': [' '.join(str(part) for part in (step['tool'], step.get('status', '?'), step.get('returned'))
                           if part is not None)
                  for step in steps if isinstance(step, dict) and step.get('tool')],
        'stopped': [str(step['status']) for step in steps
                    if isinstance(step, dict) and str(step.get('status', '')).startswith('stopped')],
        'reasons': [mask(reason) for reason in validation.get('reasons') or []],
    }


def read_export(text):
    """One record per AI answer that carries diagnostics, numbered by the question before it."""
    turns, asked = [], 0
    for match in SECTION.finditer(text):
        if match.group(2) == 'You':
            asked += 1
            continue
        raw = RAW.search(match.group(3))
        if not raw:
            continue
        try:
            metadata = json.loads(html.unescape(raw.group(1)))
        except ValueError:
            continue
        turns.append(_turn(asked, metadata))
    return turns


def read_questions(text):
    questions, asked = {}, 0
    for match in SECTION.finditer(text):
        if match.group(2) == 'You':
            asked += 1
            body = ANSWER.search(match.group(3))
            questions[asked] = html.unescape(body.group(1)) if body else ''
    return questions


def _number(value):
    return '-' if value is None else ('{:,}'.format(value) if isinstance(value, int) else str(value))


def runtime_lines(turns):
    """Which code and settings answered, once per distinct setup."""
    groups = {}
    for t in turns:
        groups.setdefault(t.get('runtime_label') or 'code unknown (export from before 14 Dec)', []).append(t['question'])
    return ['Ran on: %s (Q%s)' % (label, ', Q'.join(str(q) for q in questions)) for label, questions in groups.items()]


def render(turns, questions=None):
    accepted = sum(1 for t in turns if t['status'] == 'accepted')
    seconds = sum(t['seconds'] or 0 for t in turns)
    tokens_in = sum(t['tokens_in'] or 0 for t in turns)
    tokens_out = sum(t['tokens_out'] or 0 for t in turns)
    lines = ['%d answers · %d accepted · %d not accepted · %.1f min · tokens in %s / out %s'
             % (len(turns), accepted, len(turns) - accepted, seconds / 60, _number(tokens_in), _number(tokens_out)),
             *runtime_lines(turns),
             '', '| Q | status | validation | route | seconds | tokens in/out | evidence (cited) | memory |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for t in turns:
        lines.append('| %s | %s | %s | %s | %s | %s / %s | %s (%s) | %s |' % (
            t['question'], t['status'], t['validation'], t['route'], _number(t['seconds']),
            _number(t['tokens_in']), _number(t['tokens_out']), t['evidence'], t['cited'], t['memory']))
    for t in turns:
        lines += ['', 'Q%s' % t['question'] + (': ' + questions.get(t['question'], '') if questions else '')]
        for call in t['model_calls']:
            lines.append('  call %s %s %s %ss in %s out %s stop=%s%s' % (
                call['call'], call['phase'], call['status'], _number(call['seconds']),
                _number(call['tokens_in']), _number(call['tokens_out']), call['stop'],
                ' thinking=' + call['thinking'] if call.get('thinking') else ''))
        if t['tools']:
            lines.append('  tools: ' + '; '.join(t['tools']))
        if t['stopped']:
            lines.append('  stopped: ' + ', '.join(t['stopped']))
        for reason in t['reasons']:
            lines.append('  reason: ' + reason)
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('export', help='the .html file saved by Download + Debug')
    parser.add_argument('--with-questions', action='store_true',
                        help='also print the question texts (they may name programs; off by default)')
    args = parser.parse_args(argv)
    with open(args.export, encoding='utf-8') as handle:
        text = handle.read()
    turns = read_export(text)
    if not turns:
        print('No answers with debug details found. Was the file saved with Download + Debug?', file=sys.stderr)
        return 1
    sys.stdout.write(render(turns, read_questions(text) if args.with_questions else None))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
