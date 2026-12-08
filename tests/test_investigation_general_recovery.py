"""Regression tests for navigation/protocol/recovery, independent of business codes."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import json
import sys

import pytest
from jsonschema import validate, ValidationError

from test_investigation import evidence, FakeBudget
from cobol_rag.config import AppConfig
from cobol_rag.investigation import (Budget, normalize_decision, investigate, answer_checks,
                                     synthesize_partial)
from cobol_rag.investigation_protocol import (REQUEST, TOOL_SCHEMAS, normalize_optional_nulls,
                                              decision_schema, tool_help)
from cobol_rag.investigation_recovery import (evidence_progress, recovery_source_evidence,
                                             outline_followups)
from cobol_rag.investigation_tools import EvidenceTools, digest


@pytest.mark.parametrize('question', ['Explain currency conversion in A',
    'Quali controlli esegue A?', 'Which files does A write?', 'Trace the amount through A'])
def test_irrelevant_empty_relation_does_not_break_resolution(question):
    request = dict(resolved_question=question, output='other', limit=None, call_relations=[],
                   jcl_scope=None, analysis_checks=[])
    fixed = normalize_optional_nulls(request, REQUEST)
    validate(fixed, REQUEST)
    assert 'call_relations' not in fixed and 'jcl_scope' not in fixed
    assert fixed['analysis_checks'] == [] and request['call_relations'] == []
    with pytest.raises(ValidationError):
        validate(normalize_optional_nulls({**request, 'call_relations': [{}]}, REQUEST), REQUEST)


@pytest.mark.parametrize('raw,expected', [('ITEM-A, ITEM-B', ['ITEM-A', 'ITEM-B']),
    ('9876, 5432', ['9876', '5432']), ('payment adjustment', ['payment adjustment']),
    ("'A,B'", ["'A,B'"]), ('MOVE A, B TO C', ['MOVE A, B TO C'])])
def test_outline_term_representation_repair(raw, expected):
    original = dict(action='tools', calls=[dict(tool='source_outline', args=dict(program='A', terms=raw))])
    fixed = normalize_decision(original, None)
    assert fixed['calls'][0]['args']['terms'] == expected
    validate(fixed, decision_schema())
    assert original['calls'][0]['args']['terms'] == raw


def test_help_exposes_types_and_depth_enum_without_guessing_numeric_mapping():
    help_text = tool_help()
    assert 'terms?:string[]' in help_text and 'depth?:brief|standard|detailed' in help_text
    bad = normalize_decision(dict(action='tools', calls=[dict(tool='describe',
        args=dict(identifier='A', depth=2))]), None)
    with pytest.raises(ValidationError):
        validate(bad, decision_schema())


@pytest.mark.parametrize('citation,expected', [('[E1-E3]', ['E1', 'E2', 'E3']),
    ('[E1, E3]', ['E1', 'E3']), ('[E1-E9]', ['E1', 'E2', 'E3'])])
def test_known_citation_groups_reconciled_without_approving_unknown_ids(evidence, citation, expected):
    evidence.execute('query', dict(programs=['A'], table='variables'))
    fixed = normalize_decision(dict(action='final', mode='technical', status='partial',
        answer='Recorded evidence ' + citation, evidence_ids=[]), evidence)
    assert fixed['evidence_ids'] == expected
    checks = answer_checks('Explain the evidence', fixed, evidence, [])
    assert ('unlisted_citation' in checks) == ('E9' in citation)


def rows(program, table):
    if table != 'source':
        return []
    return [dict(program=program, source_file=program + '.CBL', line=index,
                 paragraph='RULE', division='PROCEDURE DIVISION', text=text, normalized=text,
                 _artifact='program.source_lines.jsonl')
            for index, text in enumerate(['RULE.', "IF ITEM-CODE = '9876'",
                "AND YEAR-NO = '2020'", 'MOVE 12345 TO AMOUNT', 'ELSE',
                'MOVE 67890 TO AMOUNT', 'END-IF.'], 10)]


def test_recovery_reads_actual_body_and_keeps_limits(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    evidence.execute('source_outline', dict(program='A', terms=['9876']))
    evidence.execute('source_outline', dict(program='B', terms=['9876']))
    calls = outline_followups(evidence, set())
    assert {call['args']['program'] for call in calls} == {'A', 'B'}
    for call in calls:
        assert call['args']['end'] - call['args']['start'] < 120
        evidence.execute(call['tool'], call['args'])
    assert not outline_followups(evidence, set())
    snapshot = recovery_source_evidence(evidence)
    assert {row['program'] for row in snapshot['rows']} == {'A', 'B'}
    assert any('MOVE 12345' in row['text'] for row in snapshot['rows'])
    assert any('MOVE 67890' in row['text'] for row in snapshot['rows'])
    assert all(row['evidence_id'] in evidence.evidence for row in snapshot['rows'])


def test_outline_recovery_prefers_direct_conditions_to_bare_mentions(evidence):
    for name, line, hit in [('REFERENCE', 10, "OR '9876' OR '1010'"),
                            ('RULE', 30, "IF ITEM-CODE = '9876'")]:
        evidence.register(dict(program='A', source_file='A.CBL', _artifact='source.outline', name=name,
                               first_line=line, last_line=line + 4, matches=[{'line': line + 1, 'text': hit}]))
    calls = outline_followups(evidence, set(), maximum=1)
    assert calls[0]['args']['start'] == 30


def test_review_keeps_origin_and_destination_branches_distinct(evidence):
    from cobol_rag.source_review import review_context
    for line, paragraph, text in [
        (4, 'ORIGIN', "IF KEY = 'A'"), (5, 'ORIGIN', 'GO TO DEST'),
        (6, 'DEST', 'DEST.'), (7, 'DEST', "IF KEY = 'A'"),
        (8, 'DEST', 'MOVE 8 TO AMOUNT.'),
    ]:
        evidence.register(dict(program='A', source_file='A.CBL', line=line, paragraph=paragraph, text=text))
    windows = review_context(evidence, [dict(program='A', name='ORIGIN', entity_type='paragraph')])['condition_windows']
    assert [(row['paragraph'], row['recorded_through_period']) for row in windows] == [('ORIGIN', False), ('DEST', True)]
    assert [line['line'] for line in windows[0]['source']] == [4, 5]


def test_evidence_progress_does_not_reward_changed_outline_terms_or_page_handles(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    evidence.execute('source_outline', dict(program='A', terms=['9876']))
    before = evidence_progress(evidence)
    evidence.execute('source_outline', dict(program='A', terms=['AMOUNT'], limit=99))
    assert evidence_progress(evidence) == before
    evidence.execute('source_range', dict(program='A', start=10, end=16))
    assert evidence_progress(evidence) != before


def test_collection_pages_count_only_new_facts(evidence):
    evidence.execute('query', dict(programs=['A'], table='variables', limit=1))
    first = evidence_progress(evidence)
    evidence.execute('query', dict(programs=['A'], table='variables', limit=2))
    second = evidence_progress(evidence)
    assert first != second  # V2 is a new fact.
    evidence.execute('query', dict(programs=['A'], table='variables', limit=100))
    assert evidence_progress(evidence) == second


@pytest.mark.parametrize('depth,output,blocked', [('detailed', 'other', True),
    ('brief', 'list', False), ('standard', 'count', False)])
def test_navigation_is_not_a_detailed_behavior_answer(evidence, monkeypatch, depth, output, blocked):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    result = evidence.execute('source_outline', dict(program='A', terms=['9876']))
    candidate = dict(mode='technical', status='partial', answer='RULE contains the item reference.',
                     evidence_ids=[result['rows'][0]['evidence_id']])
    errors = answer_checks('Explain the behavior', candidate, evidence, [],
                          dict(depth=depth, output=output, limit=None))
    assert any(error.startswith('Source outlines are navigation only') for error in errors) == blocked


def test_stalled_outline_repetition_opens_body_before_recovery_synthesis(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    call = dict(tool='source_outline', args=dict(program='A', terms=['9876']))
    class ReadBudget(FakeBudget):
        maximum = 12
        def call(self, system, payload, *args, **kwargs):
            if self.calls == 3:
                source = payload['observations'][-1]['result']['rows']
                assert any('MOVE 12345' in row['text'] for row in source)
                self.calls += 1
                return dict(action='final', mode='technical', status='partial',
                    answer='For item 9876, 2020 selects 12345; otherwise 67890. Caller conditions remain unverified.',
                    evidence_ids=[row['evidence_id'] for row in source])
            return super().call(system, payload, *args, **kwargs)
    budget = ReadBudget([dict(action='tools', calls=[deepcopy(call)]) for _ in range(3)] +
                        [dict(passed=True, issues=[])])
    result = investigate('Explain the item rule in A', AppConfig(), budget=budget,
        resolved_request=dict(resolved_question='Explain the rule', output='other', depth='detailed', limit=None))
    assert result['status'] == 'partial', result['trace']
    assert any(step.get('recovery') == 'unread_outline' for step in result['trace'])


def test_partial_synthesis_retains_source_after_empty_observations_and_checks_review(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    source = evidence.execute('source_range', dict(program='A', start=10, end=16))
    class PartialBudget(FakeBudget):
        config = AppConfig()
        def call(self, system, payload, *args, **kwargs):
            if self.calls == 0:
                assert 'EACH program' in system
                assert any('MOVE 12345' in row['text'] for row in payload['retained_source_evidence']['rows'])
            return super().call(system, payload, *args, **kwargs)
    answer = dict(action='final', mode='technical', status='partial',
        answer='A assigns 12345 for 2020 and 67890 otherwise; B remains unverified. [E2-E7]',
        evidence_ids=[source['rows'][0]['evidence_id']])
    budget = PartialBudget([answer, dict(passed=True, issues=[])])
    result = synthesize_partial('Explain the rules in A and B', dict(output='other'), [],
        evidence, [{'result': {'rows': []}}] * 3, [], budget, [])
    assert result and result['status'] == 'partial'
    budget = PartialBudget([answer, dict(passed=False, issues=['Contradicts the enclosing condition'])])
    assert synthesize_partial('Explain A and B', dict(output='other'), [], evidence, [], [], budget, []) is None


def test_structured_collection_metadata_does_not_replace_the_answer_or_its_citations(evidence):
    raw = dict(action='final', mode='technical', status='complete', answer='Value [E999]',
               collection_output={'members': ['UNVERIFIED']}, evidence_ids=['E999'])
    corrected = normalize_decision(raw, evidence)
    validate(corrected, decision_schema())
    assert 'collection_output' not in corrected
    assert corrected['answer'] == raw['answer'] and corrected['evidence_ids'] == raw['evidence_ids']
    assert 'unknown_evidence_reference' in answer_checks('List values', corrected, evidence, [])


def test_provider_repetition_retries_with_a_smaller_evidence_packet_and_keeps_review(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    monkeypatch.setattr(EvidenceTools, 'mentioned_entities', lambda *args: [])
    phases = []

    class RepetitionBudget(FakeBudget):
        config = AppConfig()
        maximum = 12
        synthesis_reserve = 2

        def call(self, system, payload, *args, phase, **kwargs):
            phases.append(phase)
            if phase == 'partial_synthesis':
                self.calls += 1
                raise RuntimeError('prediction aborted, token repeat limit reached (status code: 500)')
            if phase == 'focused_partial_synthesis':
                assert not payload['observations']
                source = payload['retained_source_evidence']['rows']
                assert any('MOVE 12345' in row['text'] for row in source)
                self.calls += 1
                return dict(action='final', mode='technical', status='partial',
                            answer='A assigns 12345 in 2020 and 67890 otherwise; B remains unverified.',
                            evidence_ids=[row['evidence_id'] for row in source])
            return super().call(system, payload, *args, phase=phase, **kwargs)

    reads = [dict(action='tools', calls=[dict(tool='source_range', args=dict(program='A', start=a, end=b))])
             for a, b in [(10, 16), (30, 40), (50, 60)]]
    budget = RepetitionBudget([*reads, dict(passed=True, issues=[])])
    question = 'Explain the item rule in A and B.'
    result = investigate(question, AppConfig(), budget=budget, resolved_request=dict(
        resolved_question=question, output='other', depth='detailed', limit=None))
    assert result['status'] == 'partial', result['trace']
    assert phases[-3:] == ['partial_synthesis', 'focused_partial_synthesis', 'review']
    assert any(step.get('provider_repetition') for step in result['trace'])


def test_cross_program_search_allows_final_answer_if_last_lookup_adds_source(evidence, monkeypatch):
    def corpus(self, program, table):
        if program == 'A':
            return rows(program, table)
        if table != 'source':
            return []
        return [dict(program='B', source_file='B.CBL', paragraph='ALT', line=line, text=text,
                     division='PROCEDURE DIVISION', _artifact='program.source_lines.jsonl')
                for line, text in enumerate(['ALT.', 'IF ITEM-TYPE = SPECIAL', 'MOVE 8 TO AMOUNT.', 'END-IF.'], 10)]

    monkeypatch.setattr(EvidenceTools, 'rows', corpus)
    monkeypatch.setattr(EvidenceTools, 'mentioned_entities', lambda *args: [
        dict(entity_type='program', name=owner, program=owner) for owner in ('A', 'B')])
    phases = []

    class FinalBudget(FakeBudget):
        maximum = 12
        synthesis_reserve = 2

        def call(self, system, payload, *args, phase, **kwargs):
            phases.append(phase)
            if phase == 'final_synthesis':
                assert any('MOVE 8 TO AMOUNT' in row['text'] for row in payload['observations'][-1]['result']['rows'])
                ids = [row['evidence_id'] for obs in payload['observations'] for row in obs['result']['rows']
                       if row.get('_artifact') == 'program.source_lines.jsonl']
                self.calls += 1
                return dict(action='final', mode='technical', status='complete', evidence_ids=ids,
                            answer='A uses the year-dependent amounts for item 9876. B assigns 8 for the SPECIAL type.')
            return super().call(system, payload, *args, phase=phase, **kwargs)

    outlines = [dict(tool='source_outline', args=dict(program=owner, terms=['9876'])) for owner in ('A', 'B')]
    reads = [dict(tool='source_range', args=dict(program=owner, start=10, end=16)) for owner in ('A', 'B')]
    budget = FinalBudget([dict(action='tools', calls=calls) for calls in (outlines, [reads[0]], [reads[1]])]
                         + [dict(passed=True, issues=[])])
    question = 'Explain the rules for amounts in A and B.'
    result = investigate(question, AppConfig(), budget=budget, resolved_request=dict(
        resolved_question=question, output='other', depth='detailed', limit=None))
    assert result['status'] == 'complete', result['trace']
    assert phases[-2:] == ['final_synthesis', 'review']
    assert any(step.get('status') == 'finalize_fresh_source' for step in result['trace'])


def test_actual_budget_repairs_terms_and_empty_optional_metadata(monkeypatch):
    values = iter([dict(resolved_question='Explain A', output='other', limit=None, call_relations=[]),
                   dict(action='tools', calls=[dict(tool='source_outline', args=dict(program='A', terms='9876, 5432'))])])
    monkeypatch.setitem(sys.modules, 'llama_index.core.llms', SimpleNamespace(ChatMessage=lambda **kw: kw))
    def build(*args, **kwargs):
        def chat(*args, **kwargs):
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(values))))
        return SimpleNamespace(chat=chat)
    monkeypatch.setitem(sys.modules, 'cobol_rag.index', SimpleNamespace(build_llm=build))
    budget = Budget(AppConfig())
    assert 'call_relations' not in budget.call('Resolve', {}, REQUEST)
    decision = budget.call('Investigate', {}, decision_schema())
    assert decision['calls'][0]['args']['terms'] == ['9876', '5432']
    assert budget.calls == 2


def test_real_protocol_boundary_recovers_bad_depth_and_delivers_supported_program(evidence, monkeypatch):
    """A new business code, two owners, a bad tool argument, real executor + review."""
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t) if p == 'A' else [])
    original_execute = EvidenceTools.execute
    source_ids = []
    def execute(self, tool, args):
        result = original_execute(self, tool, args)
        if tool == 'source' and args.get('program') == 'A':
            source_ids[:] = [row['evidence_id'] for row in result['rows']]
        return result
    monkeypatch.setattr(EvidenceTools, 'execute', execute)
    count = 0
    prompts = []
    def build(*args, **kwargs):
        def chat(messages, **kwargs):
            nonlocal count
            count += 1
            prompts.append(messages)
            response = {
                1: dict(action='tools', calls=[dict(tool='source_outline', args=dict(program='A', terms='9876, 5432'))]),
                2: dict(action='tools', calls=[dict(tool='describe', args=dict(identifier='B', programs=['B'], depth=2))]),
                3: dict(action='tools', calls=[dict(tool='source_range', args=dict(program='A', start=10, end=16))]),
                4: dict(action='final', mode='technical', status='partial',
                    answer='A selects 12345 for item 9876 in 2020 and 67890 otherwise. B remains unverified.',
                    evidence_ids=list(source_ids)),
                5: dict(passed=True, issues=[]),
            }[count]
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))
        return SimpleNamespace(chat=chat)
    monkeypatch.setitem(sys.modules, 'llama_index.core.llms', SimpleNamespace(ChatMessage=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, 'cobol_rag.index', SimpleNamespace(build_llm=build))
    result = investigate('Explain the item rule in A and B', AppConfig(), budget=Budget(AppConfig()),
        resolved_request=dict(resolved_question='Explain the item rule in A and B', output='other',
                              depth='detailed', limit=None))
    assert result['status'] == 'partial', result['trace']
    assert count == 5
    assert 'Repair the failed read-only tool request' in prompts[2][0]['content']
    assert any('depth' in step.get('error', '') for step in result['trace'])


def test_followup_budget_and_empty_outlines_are_not_synthetic_source(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    empty = evidence.execute('source_outline', dict(program='A', terms=['NOT-FOUND']))
    assert empty['returned'] == 0 and empty['inspection_state'] == 'navigation_only'
    assert not outline_followups(evidence, set())
    evidence.execute('source_outline', dict(program='A', terms=['9876']))
    calls = outline_followups(evidence, set(), maximum=1)
    assert len(calls) == 1
    assert not outline_followups(evidence, {digest(calls[0])}, maximum=1)


def test_skip_only_fully_read_ranges_in_same_member(evidence, monkeypatch):
    from cobol_rag.investigation_context import visible_source_addresses
    from cobol_rag.investigation_recovery import source_window_already_read
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: rows(p, t))
    result = evidence.execute('source_range', dict(program='A', start=10, end=15))
    visible = visible_source_addresses({'observations': [{'result': result}]})
    def covered(**args):
        return source_window_already_read(dict(tool='source_range', args=args), visible)
    assert covered(program='A', start=11, end=14)
    assert not covered(program='A', start=11, end=16)
    assert not covered(program='B', start=11, end=14)
    assert not covered(program='A', source_file='SHARED.CPY', start=11, end=14)


def test_investigation_can_cite_a_line_omitted_from_a_wide_read(evidence, monkeypatch):
    from cobol_rag.investigation_context import visible_source_addresses

    corpus = [dict(program='A', source_file='A.CBL', paragraph='RULE', line=line,
                   # Long lines: 150 of them must overflow the 32k-context source window.
                   text='MOVE 987 TO AMOUNT.' if line == 140 else 'DISPLAY ' + 'X' * 240)
              for line in range(1, 151)]
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, program, table: corpus if table == 'source' else [])
    monkeypatch.setattr(EvidenceTools, 'mentioned_entities', lambda *args: [])
    config = AppConfig()
    config = replace(config, investigation=replace(config.investigation, source_line_limit=240, context_window=32768))

    def read(first, last):
        return dict(action='tools', calls=[dict(tool='source_range', args=dict(program='A', start=first, end=last))])

    class Replay(FakeBudget):
        def call(self, _, payload, *args, **kwargs):
            self.calls += 1
            address = ('A', 'A.CBL', 140)
            if self.calls == 1:
                return read(1, 150)
            if self.calls == 2:
                assert address not in visible_source_addresses(payload)
                omitted = payload['observations'][0]['result']['omitted_source_spans']
                assert any(span['start'] <= 140 <= span['end'] for span in omitted)
                return read(140, 140)
            if self.calls == 3:
                assert address in visible_source_addresses(payload)
                row = payload['observations'][-1]['result']['rows'][0]
                eid = row['evidence_id']
                return dict(action='final', mode='technical', status='complete',
                            answer=f'Line 140 moves 987 to AMOUNT. [{eid}]', evidence_ids=[eid])
            return dict(passed=True, issues=[])

    result = investigate('What assignment is made in A?', config, budget=Replay([]))
    assert result['status'] == 'complete', result['trace']
    assert result['tool_calls'] == 2
    assert '987' in result['answer']


def test_tool_batch_limit_agrees_with_the_decision_prompt():
    from cobol_rag.investigation import SYSTEM
    from cobol_rag.investigation_protocol import TOOL_BATCH_LIMIT

    call = dict(tool='inventory', args={})
    assert f'Batch up to {TOOL_BATCH_LIMIT} complementary tools' in SYSTEM
    validate(dict(action='tools', calls=[call] * TOOL_BATCH_LIMIT), decision_schema())
    with pytest.raises(ValidationError):
        validate(dict(action='tools', calls=[call] * (TOOL_BATCH_LIMIT + 1)), decision_schema())


@pytest.mark.parametrize('has_copybook_hit', [True, False])
def test_scoped_literal_fallback_can_find_copybook_and_stops_repeat_exploration(evidence, monkeypatch, has_copybook_hit):
    def corpus(self, program, table):
        if program == 'A':
            return rows(program, table)
        if table == 'source':
            base = [dict(program='B', source_file='B.CBL', line=1, text='MAIN.', paragraph='MAIN')]
            return base + ([dict(program='B', source_file='RULES.CPY', line=12,
                                 text="88 MATCH-ITEM VALUE '9876'.")] if has_copybook_hit else [])
        return []
    monkeypatch.setattr(EvidenceTools, 'rows', corpus)
    monkeypatch.setattr(EvidenceTools, 'mentioned_entities', lambda *a: [
        dict(name=p, entity_type='program', program=p) for p in 'AB'])
    def tools(*calls):
        return dict(action='tools', calls=list(calls))
    a = dict(tool='source_outline', args=dict(program='A', terms=['9876']))
    b = dict(tool='source_outline', args=dict(program='B', terms=['9876', '5432']))
    body = dict(tool='source_range', args=dict(program='A', start=10, end=16))
    covered = dict(tool='source_range', args=dict(program='A', start=11, end=15))
    class Replay(FakeBudget):
        maximum = 14
        synthesis_reserve = 2
        config = AppConfig()
        def call(self, system, payload, *args, **kwargs):
            if kwargs.get('phase') == 'partial_synthesis':
                retained = payload['retained_source_evidence']['rows'] + [row
                    for obs in payload['observations'] for row in obs.get('result', {}).get('rows', [])
                    if row.get('source_file') and row.get('evidence_id')]
                assert any(row['source_file'] == 'RULES.CPY' for row in retained) == has_copybook_hit
                assert any('MOVE 12345' in row['text'] for row in retained)
                self.calls += 1
                return dict(action='final', mode='technical', status='partial',
                    answer='A assigns fixed amounts; the calculation in B remains unverified.',
                    evidence_ids=[row['evidence_id'] for row in retained])
            return super().call(system, payload, *args, **kwargs)
    cached_non_source = dict(tool='query', args=dict(programs=['B'], table='variables'))
    decisions = [tools(a, b, cached_non_source), tools(body), tools(covered, cached_non_source)]
    if has_copybook_hit:
        decisions.append(tools(body, cached_non_source))
    budget = Replay(decisions + [dict(passed=True, issues=[])])
    result = investigate('Explain the item rule in A and B', AppConfig(), budget=budget,
        resolved_request=dict(resolved_question='Explain the item rule in A and B', output='other', depth='detailed', limit=None))
    assert result['status'] == 'partial', result['trace']
    searches = [step for step in result['trace'] if step.get('recovery') == 'unresolved_program']
    assert [step['returned'] for step in searches] == [int(has_copybook_hit), 0]
    assert all(step['args']['programs'] == ['B'] for step in searches)
    assert any(step.get('status') == 'covered_source_range' for step in result['trace'])
    assert any(step.get('status') == 'stopped_bounded_source_exploration' for step in result['trace'])
    assert budget.calls == (6 if has_copybook_hit else 5)


def test_compact_source_packet_reuses_line_provenance_without_repeating_overlaps(evidence):
    from cobol_rag.investigation_context import compact_source_packet
    from cobol_rag.investigation_recovery import source_address
    recorded = []
    for line in range(1, 161):
        row = dict(program='A', source_file='A.CBL', paragraph='RULE', line=line,
                   text=f'IF MODE = D MOVE {line} TO AMOUNT', verbose_metadata='x' * 100)
        recorded.append(dict(row, evidence_id=evidence.register(row)))
    evidence.register(dict(program='A', source_file='A.CBL', name='RULE', first_line=1, last_line=160,
                           matches=[dict(line=110)], _artifact='source.outline'))
    payload = {'observations': [dict(call=dict(tool='source_range'), result=dict(rows=list(span),
                    returned=len(span))) for span in (recorded[:65], recorded[30:100], recorded[90:])]}
    old_size = len(json.dumps(payload))
    packet = compact_source_packet(payload, evidence, 32768)
    operands = packet['retained_source_evidence']['rows'] + [row for obs in packet['observations'] for row in obs['result']['rows']]
    addresses = [source_address(row) for row in operands]
    assert len(addresses) == len(set(addresses))
    assert {1, 91, 109, 110} <= {row['line'] for row in operands}
    assert len(json.dumps(packet)) < old_size / 2
    assert packet['observations'][1]['result']['returned'] == 70
    assert all(row['evidence_id'] in evidence.evidence for row in operands)


def test_citation_groups_keep_nonadjacent_numbers_and_claim_boundaries():
    from cobol_rag.citations import group_source_labels
    text = 'Rule [Source 4] [Source 1] [Source 2] [Source 4]. Gap [Source 8].\n[Source 9] [Source 10]'
    assert group_source_labels(text) == 'Rule [Sources 1–2, 4]. Gap [Source 8].\n[Sources 9–10]'


def test_retained_preview_keeps_entry_bypass_and_late_rule_under_small_budget(evidence):
    for line in range(1, 102):
        text = {2: "IF MODE = 'D'", 3: 'GO TO OVERRIDE.', 90: "IF CODE = '9876'",
                91: "AND MODE = 'D'", 92: 'MOVE ZERO TO AMOUNT.'}.get(line, 'CONTINUE')
        evidence.register(dict(program='A', source_file='A.CBL', paragraph='RULE', line=line, text=text))
    evidence.register(dict(program='A', source_file='A.CBL', name='RULE', first_line=1, last_line=101,
                           matches=[dict(line=90)], _artifact='source.outline'))
    preview = recovery_source_evidence(evidence, max_chars=2800)
    assert preview['truncated']
    assert {2, 3, 90, 91, 92} <= {row['line'] for row in preview['rows']}


@pytest.mark.parametrize('supported', [True, False])
def test_reviewer_repairs_only_missing_category_and_retains_original_verdict(supported):
    from cobol_rag.investigation import review_answer
    stored = dict(check='storage_effects', claim='A assigns 42.', supported=True, reason='Recorded MOVE.')
    flow = dict(check='flow_destinations', claim='Mode D bypasses the assignment.',
                supported=supported, reason='Checked against the recorded GO TO and its condition.')
    class Reviewer(FakeBudget):
        def call(self, system, payload, contract=None, **kwargs):
            if self.calls == 1:
                assert payload['missing_analysis_checks'] == ['flow_destinations']
                assert 'previous_review' not in payload
                assert contract['properties']['source_claim_checks']['items']['properties']['check']['enum'] == ['flow_destinations']
                assert payload['candidate']['answer'] == 'Unchanged candidate.'
            return super().call(system, payload, contract, **kwargs)
    budget = Reviewer([dict(passed=True, issues=[], source_claim_checks=[stored]),
                       dict(source_claim_checks=[flow])])
    trace = []
    verdict = review_answer(budget, 'Review', dict(candidate=dict(answer='Unchanged candidate.'),
        evidence_contracts=[], resolved_request=dict(analysis_checks=['flow_destinations', 'storage_effects'])), trace)
    assert verdict['passed'] is supported and budget.calls == 2
    assert verdict['source_claim_checks'] == [stored, flow]
    assert trace[-1]['review_scope'] == ['flow_destinations']


@pytest.mark.parametrize('allow_rewrite', [False, True])
def test_missing_review_check_not_replaced_by_stale_cached_lookup_failure(evidence, allow_rewrite):
    stored = dict(check='storage_effects', claim='A records V1.', supported=True, reason='Recorded V1.')
    candidate = dict(action='final', mode='technical', status='partial',
        answer='A records V1; the flow remains unverified.', evidence_ids=['E1'])
    lookup = dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='variables'))])
    class Replay(FakeBudget):
        maximum = 9 if allow_rewrite else 8
        synthesis_reserve = 2
        config = AppConfig()
        def call(self, system, payload, *args, **kwargs):
            if self.calls == 7 and allow_rewrite:
                assert any('Omit claims' in message for message in payload['feedback'])
            return super().call(system, payload, *args, **kwargs)
    complete_review = dict(passed=True, issues=[], source_claim_checks=[stored,
        dict(check='flow_destinations', claim='No flow is asserted; it remains explicitly unverified.',
             supported=True, reason='The answer states the coverage gap.')])
    retry = [candidate, complete_review] if allow_rewrite else []
    budget = Replay([lookup]*4 + [candidate, dict(passed=True, issues=[], source_claim_checks=[stored]),
                                  dict(source_claim_checks=[])] + retry)
    result = investigate('Explain A.', AppConfig(), budget=budget, resolved_request=dict(
        resolved_question='Explain A.', output='other', limit=None, analysis_checks=['flow_destinations', 'storage_effects']))
    if allow_rewrite:
        assert result['status'] == 'partial', result['trace']
        assert budget.calls == 9
    else:
        assert result['status'] == 'failed'
        assert result['errors'][0].startswith('review_protocol_invalid:')
        assert 'flow_destinations' in result['errors'][0]
        assert 'cached result' not in result['errors'][0]
