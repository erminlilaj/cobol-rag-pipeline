"""Bounded, evidence-driven recovery; no business-question routing or invented facts."""
from collections import defaultdict
from dataclasses import dataclass
import json
import re

from cobol_rag.investigation_tools import digest

# Start of the error the model sees when a response hit the output cap. It is also
# how a repeated truncation is recognised, so the retry guard needs no extra state.
OUTPUT_TRUNCATED = 'Output truncated at the model output limit'


@dataclass
class ExplorationProgress:
    """Stopping policy for evidence gathering, independent of model transport."""

    stagnant_rounds: int = 0
    scoped_search_round: int | None = None
    scoped_followup_rounds: int = 2
    outline_recovery_used: bool = False

    def observe(self, progressed):
        self.stagnant_rounds = 0 if progressed else self.stagnant_rounds + 1

    def record_scoped_search(self, attempt, *, all_searched, matches):
        self.scoped_search_round = attempt
        self.scoped_followup_rounds = 1 if all_searched and not matches else 2
        self.observe(True)

    def scoped_search_finished(self, attempt, *, source_only, can_synthesize):
        return (self.scoped_search_round is not None and source_only and can_synthesize
                and attempt >= self.scoped_search_round + self.scoped_followup_rounds)

    def should_open_outline(self, *, collection_request):
        return self.stagnant_rounds >= 2 and not self.outline_recovery_used and not collection_request

    def should_stop(self, *, has_source, can_synthesize, collection_request):
        limit = 2 if has_source and can_synthesize and not collection_request else 3
        return self.stagnant_rounds >= limit


@dataclass
class RetryProgress:
    """Track repeated failures while the loop owns execution and tracing."""

    previous_protocol_error: str | None = None
    repeated_requests: int = 0
    rejected_answer: tuple | None = None
    repeated_issues: int = 0

    def evidence_advanced(self):
        self.previous_protocol_error = None
        self.repeated_requests = 0
        self.rejected_answer = None
        self.repeated_issues = 0

    def repeated_rejection(self, candidate, issues, evidence_count):
        # Formatting edits and reordered issues should not buy a fresh retry budget.
        signature = (candidate.get('mode'), candidate.get('status'), tuple(sorted(set(issues))),
                     evidence_count, ' '.join(str(candidate.get('answer', '')).split()))
        if self.rejected_answer and signature[:-1] == self.rejected_answer[:-1]:
            self.repeated_issues += 1
        else:
            self.repeated_issues = 0
        repeated = self.rejected_answer == signature or self.repeated_issues >= 2
        self.rejected_answer = signature
        return repeated

    def repeated_protocol_error(self, error):
        current = error if error.startswith(('Invalid decision at ', OUTPUT_TRUNCATED)) else None
        repeated = current is not None and current == self.previous_protocol_error
        self.previous_protocol_error = current
        return repeated

    def repeated_request_limit_reached(self):
        self.repeated_requests += 1
        return self.repeated_requests >= 2


def source_row(row):
    return (row.get('_artifact') != 'source.outline' and row.get('source_file')
            and type(row.get('line')) is int and isinstance(row.get('text'), str))


def source_address(row):
    return (str(row.get('program') or '').upper(), str(row.get('source_file') or '').upper(), row['line'])


def source_window_already_read(call, visible_addresses):
    """Skip a range only if every requested line is in the current prompt."""
    if call['tool'] != 'source_range':
        return False
    args = call['args']
    if set(args) - {'program', 'source_file', 'start', 'end'} or not isinstance(args.get('program'), str):
        return False
    if 'source_file' in args and not isinstance(args['source_file'], str):
        return False
    first, last = args.get('start'), args.get('end')
    if type(first) is not int or type(last) is not int or not 1 <= first <= last or last - first >= 500:
        return False
    program = str(args.get('program', '')).upper()
    member = str(args.get('source_file') or program + '.CBL').upper()
    return all((program, member, line) in visible_addresses for line in range(first, last + 1))


def unresolved_source_searches(observations, evidence, programs, maximum=4):
    """Try a different lookup on scoped owners whose literal outlines found nothing."""
    inspected = {source_address(row)[0] for row in evidence.values() if source_row(row)}
    named = {program.upper() for program in programs}
    calls = []
    for observation in observations:
        call = observation.get('call', {})
        args = call.get('args', {})
        program = str(args.get('program', '')).upper()
        terms = args.get('terms') or []
        if (call.get('tool') != 'source_outline' or observation.get('result', {}).get('total_matches') != 0
                or program not in named or program in inspected or not terms):
            continue
        for term in terms[:2]:
            lookup = {'tool': 'search', 'args': {'programs': [program], 'text': term, 'mode': 'literal', 'limit': 6}}
            if term.strip() and lookup not in calls:
                calls.append(lookup)
                if len(calls) >= maximum:
                    return calls
    return calls


def evidence_progress(tools):
    """Measure facts rather than transport pages or freshly allocated handles."""
    keys = set()
    for row in tools.evidence.values():
        if row.get('_artifact') == 'source.outline':
            fact = {key: row.get(key) for key in ('program', 'source_file', 'name', 'first_line', 'last_line')}
        elif row.get('_artifact') == 'verified_collection_operation':
            def scope(recipe):
                if not isinstance(recipe, dict):
                    return recipe
                return {key: scope(value) if isinstance(value, dict) else value
                        for key, value in recipe.items() if key not in {'offset', 'limit', 'order_by'}}
            fact = {'recipe': scope(row.get('recipe', {})), 'total_matches': row.get('total_matches')}
        else:
            fact = {key: value for key, value in row.items()
                    if key not in {'evidence_id', 'result_id', '_row_id', 'citation'}}
        keys.add(digest(fact))
    return frozenset(keys)


LARGE_CONTEXT_TOKENS = 32768


def source_preview_chars(context_window, small_cap, large_cap):
    """Characters of source one prompt may show.

    With a 32k-token context the prompts used about 12k tokens while the
    source the model needed was cut to 10,000 characters (4 Dec: about 100 of
    578 inspected lines, and the reviewer saw 14,900 characters in all).
    Large contexts get the larger cap; smaller ones keep their limits.
    """
    return large_cap if context_window >= LARGE_CONTEXT_TOKENS else small_cap


def cited_source_context(tools, ids, max_chars, radius=6):
    """Registered source lines around each cited source line, for the reviewer.

    The reviewer judges claims against the lines an answer cites; the lines
    just before and after (the enclosing IF, the next MOVE) decide whether a
    condition or effect is stated correctly. Only already-registered evidence
    is shown, with its original evidence IDs.
    """
    by_member = defaultdict(dict)
    for eid, row in tools.evidence.items():
        if source_row(row):
            by_member[(row.get('program'), row.get('source_file'))].setdefault(row['line'], (eid, row))
    wanted = []
    for eid in ids:
        row = tools.evidence.get(eid)
        if not row or not source_row(row):
            continue
        member = by_member[(row.get('program'), row.get('source_file'))]
        wanted.extend(((row.get('program'), row.get('source_file')), line)
                      for line in range(row['line'] - radius, row['line'] + radius + 1) if line in member)
    rows, size = [], 0
    for key, line in dict.fromkeys(wanted):
        eid, row = by_member[key][line]
        item = {'evidence_id': eid, **{field: row[field] for field in
                ('program', 'source_file', 'line', 'paragraph', 'text', 'is_comment') if field in row}}
        cost = len(json.dumps(item, ensure_ascii=False))
        if size + cost > max_chars:
            return {'rows': rows, 'truncated': True}
        rows.append(item)
        size += cost
    return {'rows': rows, 'truncated': False}


SEARCH_CONTEXT_BEFORE = 3
SEARCH_CONTEXT_AFTER = 6
MAX_SEARCH_ANCHORS = 24


def recovery_source_evidence(tools, max_chars=20000):
    """Keep actual facts despite repeated empty lookups rotating observations.

    Round-robin across programs avoids one large source window crowding out a
    second program. IDs always refer to registered evidence, never summaries.
    The character cap may leave some registered lines out of this preview.

    Lines around literal search hits come first. On 4 Dec a 12,000-character
    preview of 578 inspected lines kept the start of the first paragraph read
    and only 2 of the 19 lines naming the searched accounting items, so the
    model could not see the code it had found and re-ran the same lookups.
    """
    groups = defaultdict(list)
    indexed = defaultdict(dict)
    for eid, row in tools.evidence.items():
        if source_row(row):
            key = (row.get('program'), row.get('source_file'))
            indexed[key].setdefault(row['line'], {'evidence_id': eid, **{field: row[field] for field in
                ('program', 'source_file', 'line', 'paragraph', 'text', 'is_comment') if field in row}})
    # Prefer the paragraph entry/bypass and contiguous context around actual
    # outline hits. Keep original line IDs; preview gaps remain explicit.
    entries, priority = defaultdict(list), defaultdict(list)
    for row in tools.evidence.values():
        if row.get('_artifact') != 'source.outline':
            continue
        key = (row.get('program'), row.get('source_file'))
        member = indexed.get(key, {})
        entry = row.get('first_line')
        anchors = [hit['line'] for hit in row.get('matches', []) if type(hit.get('line')) is int and hit['line'] in member]
        if type(entry) is int and entry in member and anchors:
            entries[key].append(range(entry, entry + 8))
            priority[key].extend(range(max(entry, line - 4), line + 13) for line in anchors[:2])
    terms = [str(term).casefold() for term in getattr(tools, 'search_terms', []) if str(term).strip()]
    searched = defaultdict(list)
    if terms:
        for key, member in indexed.items():
            hits = [line for line in sorted(member)
                    if any(term in str(member[line].get('text', '')).casefold() for term in terms)]
            hits = hits[:MAX_SEARCH_ANCHORS]
            # Every hit line first, then the context around each one.
            searched[key] = [hits] + [range(line - SEARCH_CONTEXT_BEFORE, line + SEARCH_CONTEXT_AFTER + 1)
                                      for line in hits]
    for key, member in indexed.items():
        order = list(dict.fromkeys([line for span in searched[key] + entries[key] + priority[key]
                                    for line in span if line in member] + list(member)))
        groups[key[0]].extend(member[line] for line in order)
    result, size = [], 0
    # At most this many lines per program; a larger character budget may show
    # more (a fixed 160 kept 164 of 578 lines even with 48,000 characters).
    per_program = max(160, max_chars // 120)
    for index in range(per_program):
        for rows in groups.values():
            if index >= len(rows):
                continue
            row = rows[index]
            cost = len(json.dumps(row, ensure_ascii=False))
            if size + cost > max_chars:
                return {'rows': result, 'truncated': True,
                        'limitation': 'Selected inspected source lines, not complete program coverage.'}
            result.append(row)
            size += cost
    return {'rows': result, 'truncated': any(len(rows) > per_program for rows in groups.values()),
            'limitation': 'Inspected source only; missing programs or lines remain unverified.'}


def outline_followups(tools, seen, maximum=2):
    """Read up to two uninspected hit contexts, never scan the entire corpus."""
    inspected = {(row.get('program'), row.get('source_file'), row.get('line'))
                 for row in tools.evidence.values() if source_row(row)}
    groups = defaultdict(list)
    for row in tools.evidence.values():
        if row.get('_artifact') == 'source.outline':
            groups[row.get('program')].append(row)
    def conditional_hits(row):
        # Exact comparisons are stronger navigation clues than a token in an OR
        # list or a paragraph header. The subsequent read still supplies proof.
        hits = row.get('matches', [])
        exact = sum(bool(re.search(r"(?:=|\bEQUAL(?:S|\s+TO)?\b)\s*['\"\w]",
                                   str(hit.get('text', '')), re.I)) for hit in hits)
        return (exact / max(1, len(hits)), exact)

    for outlines in groups.values():
        outlines.sort(key=conditional_hits, reverse=True)
    calls = []
    for index in range(max((len(rows) for rows in groups.values()), default=0)):
        for rows in groups.values():
            if index >= len(rows):
                continue
            row = rows[index]
            first, last = row.get('first_line'), row.get('last_line')
            if type(first) is not int or type(last) is not int:
                continue
            missing = [match['line'] for match in row.get('matches', [])
                       if type(match.get('line')) is int and
                       (row.get('program'), row.get('source_file'), match['line']) not in inspected]
            if not missing:
                continue
            anchor = missing[0]
            start = first if last - first < 120 else max(first, anchor - 35)
            end = min(last, start + 119)
            call = {'tool': 'source_range', 'args': {'program': row['program'],
                    'source_file': row['source_file'], 'start': start, 'end': end}}
            if digest(call) not in seen and call not in calls:
                calls.append(call)
                if len(calls) >= maximum:
                    return calls
    return calls


def generation_repeated(error):
    """Identify a provider's repetition guard without guessing from HTTP status."""
    return 'token repeat limit reached' in str(error).casefold()
