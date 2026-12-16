"""Contract checks for investigation, using small synthetic evidence and no LLM."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import time

import pytest

from cobol_rag.config import AppConfig, InvestigationConfig
from cobol_rag.investigation import investigate, tool_view, normalize_decision
from cobol_rag.investigation_tools import ROW_CACHE
from cobol_rag.investigation_tools import EvidenceTools, ToolError


def test_source_semantics_preserves_text_but_excludes_boundary_heading():
    from cobol_rag.investigation_tools import source_semantics
    rows = [dict(source_file='A.CBL', paragraph='FAIL', text='COPY ERR.', line=1),
            dict(source_file='A.CBL', paragraph='FAIL', text='SKIP1', line=2),
            dict(source_file='A.CBL', paragraph='FAIL', text='* SAVE STATE', is_comment=True, line=3),
            dict(source_file='A.CBL', paragraph='FAIL', text='* *****', is_comment=True, line=4),
            dict(source_file='A.CBL', paragraph='SAVE', text='SAVE.', line=5)]
    before = deepcopy(rows)
    fixed = source_semantics(rows)
    assert rows == before
    assert [r['text'] for r in fixed] == [r['text'] for r in rows]
    assert fixed[0]['source_role'].startswith('inclusion_directive')
    assert fixed[1]['source_role'].startswith('listing_directive')
    assert fixed[2]['paragraph'] is None and fixed[3]['paragraph'] is None
    assert fixed[4]['paragraph'] == 'SAVE'


def test_source_semantics_keeps_internal_comments():
    from cobol_rag.investigation_tools import source_semantics
    rows = [dict(source_file='B.CBL', paragraph='WORK', text='* INTERNAL', is_comment=True),
            dict(source_file='B.CBL', paragraph='WORK', text='MOVE A TO B.')]
    assert source_semantics(rows)[0]['paragraph'] == 'WORK'


def test_nested_review_repair_preserves_rejection():
    from cobol_rag.investigation import review_answer
    response = dict(passed=False, issues=['Missing evidence'], requested_call_relation=None,
                    repair={'repair_type': 'evidence'})
    budget = FakeBudget([response])
    result = review_answer(budget, 'Review', {'evidence_contracts': []}, [])
    assert result['passed'] is False and result['repair'] == 'evidence'
    assert result['issues'] == ['Missing evidence'] and budget.calls == 1


def test_inline_citations_reconcile_only_existing_evidence():
    tools = SimpleNamespace(evidence={'E1': {'text': 'fact'}})
    candidate = dict(action='final', answer='Fact [E1], unknown [E99]', evidence_ids=[])
    normalized = normalize_decision(candidate, tools)
    assert normalized['evidence_ids'] == ['E1']
    assert '[E99]' in normalized['answer']
    assert candidate['evidence_ids'] == []


def test_nested_evidence_repair_retains_issue():
    from cobol_rag.investigation import review_answer
    response = dict(passed=False, issues=[], repair={'evidence': 'Need source context'})
    result = review_answer(FakeBudget([response]), 'Review', {'evidence_contracts': []}, [])
    assert result['repair'] == 'evidence' and result['passed'] is False
    assert result['issues'] == ['Need source context']


def test_quoted_protocol_predicate_and_flow_direction():
    call = dict(action='tools', calls=[dict(tool='query', args=dict(
        programs=['A'], table='cics', where="command eq 'SYNCPOINT'"))])
    assert normalize_decision(call, None)['calls'][0]['args']['where'] == [
        dict(field='command', op='eq', value='SYNCPOINT')]
    call['calls'][0] = dict(tool='flow_edges', args=dict(programs=['A'], paragraph='FAIL', direction='to'))
    assert normalize_decision(call, None)['calls'][0]['args']['direction'] == 'incoming'


def test_cics_explicit_command_is_lossless_predicate():
    call = dict(action='tools', calls=[dict(tool='query', args=dict(
        programs=['A'], table='cics', command='SYNCPOINT'))])
    args = normalize_decision(call, None)['calls'][0]['args']
    assert args['where'] == [dict(field='command', op='eq', value='SYNCPOINT')]
    assert 'command' not in args


def test_source_window_preserves_condition_continuations():
    rows = [dict(evidence_id=f'E{i}', line=i, source_file='A.CBL', text=f'line {i}') for i in range(1, 11)]
    result = dict(rows=[], source_contexts=[dict(variable='RC', access_line=1, window=dict(rows=rows))])
    before = deepcopy(result)
    view = tool_view(result)
    assert '[E10] A.CBL:10 line 10' in view['source_context']
    assert result == before


def test_nested_operations_are_not_sampled_when_full_result_fits():
    result = dict(rows=[], paragraph_operations=[dict(evidence_id=f'E{i}', statement=f'OPERATION {i}') for i in range(9)])
    assert tool_view(result)['paragraph_operations'] == result['paragraph_operations']


def test_requested_page_must_match_result(evidence, monkeypatch):
    from cobol_rag.investigation import answer_checks
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name=f'V{i:02}', program=p, _row_id=str(i), _artifact='variables') for i in range(1, 19)])
    request = dict(output='list', offset=5, limit=5, order_by='name')
    result = evidence.execute('query', dict(programs=['A'], table='variables', order_by='name', offset=5, limit=5))
    candidate = dict(answer='V06, V07, V08, V09, V10', mode='technical', status='complete',
        collection_output='list', result_id=result['result_id'], evidence_ids=[result['collection_evidence_id']])
    assert not answer_checks('Show the sixth through tenth variables alphabetically.', candidate, evidence, [], request)
    result = evidence.execute('query', dict(programs=['A'], table='variables', order_by='name', limit=10))
    candidate.update(result_id=result['result_id'], evidence_ids=[result['collection_evidence_id']])
    assert any('Requested page differs' in e for e in answer_checks('Show sixth through tenth.', candidate, evidence, [], request))


def test_comment_inventory_uses_source_positions_not_table_label(evidence, monkeypatch):
    from cobol_rag.investigation import answer_checks
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name='comments', program=p, line=i, text=f'* OLD CODE {i}',
             classification='commented_out_code', _artifact='program.comments.json', _row_id=str(i))
        for i in range(1, 16)])
    result = evidence.execute('query', dict(programs=['A'], table='comments',
        where=[dict(field='classification', op='eq', value='commented_out_code')], limit=100))
    request = dict(output='list', limit=None, offset=0)
    candidate = dict(answer='\n'.join(f'Line {i}: `* OLD CODE {i}`' for i in range(1, 16)),
        mode='technical', status='complete', collection_output='list',
        evidence_ids=[result['collection_evidence_id']])
    assert not answer_checks('Show commented code in A.', candidate, evidence, [], request)
    candidate['answer'] = 'Line 1: `* OLD CODE 1`'
    assert any('omits returned members' in e for e in answer_checks(
        'Show commented code in A.', candidate, evidence, [], request))
    # Citing a source row cannot make the 15-member query disappear.
    source_id = evidence.register(dict(program='A', line=1, text='* OLD CODE 1',
        _artifact='program.source_lines.jsonl'))
    candidate['evidence_ids'] = [source_id]
    assert any('omits returned members' in e for e in answer_checks(
        'Show commented code in A.', candidate, evidence, [], request))


def test_comparison_members_do_not_duplicate_large_payloads(evidence, monkeypatch):
    from cobol_rag.investigation import result_directory, call_review_errors
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(name='SVC', target='SVC', caller=p,
        program=p, _artifact='calls', _row_id=p, parameter_details=['x' * 10000])])
    a = evidence.execute('callees', dict(programs=['A']))
    b = evidence.execute('callees', dict(programs=['B']))
    result = evidence.execute('compare', dict(left_id=a['result_id'], right_id=b['result_id'], operation='intersection'))
    assert [r['name'] for r in result['rows']] == ['SVC']
    assert all('parameter_details' not in r for r in result['rows'][0]['members'])
    handle = result_directory(evidence)[-1]
    assert handle['result_id'] == result['result_id'] and handle['names'] == ['SVC']
    assert handle['evidence_id'] == result['collection_evidence_id']
    contracts = [dict(evidence_id=result['collection_evidence_id'], relation=result['relation'])]
    assert not call_review_errors(dict(requested_call_relation=dict(direction='outgoing', callers=['A', 'B'])), contracts)
    assert call_review_errors(dict(requested_call_relation=dict(direction='incoming', targets=['A'])), contracts)


def test_group_comparison_preserves_parent_filters(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name=n, program=p, caller=p, target=n, _artifact='calls', _row_id=p+n)
        for n in ('COMMON', p+'ONLY')])
    parent = evidence.execute('callees', dict(programs=['A', 'B']))
    shared = evidence.execute('compare_groups', dict(result_id=parent['result_id'], group_by='program',
        left_value='A', right_value='B', field='name', operation='intersection'))
    assert [r['name'] for r in shared['rows']] == ['COMMON']
    assert {m['program'] for m in shared['rows'][0]['members']} == {'A', 'B'}
    exclusive = evidence.execute('compare_groups', dict(result_id=parent['result_id'], group_by='program',
        left_value='A', right_value='B', operation='difference'))
    assert [r['name'] for r in exclusive['rows']] == ['AONLY']
    assert shared['relation']['operation'] == 'intersection'


def test_static_dependencies_trace_intermediates_without_crossing_sites(evidence, monkeypatch):
    sites = []
    for line, source, target in [(10, 'X', 'TEMP'), (11, 'TEMP', 'Y'), (12, 'Y', 'X')]:
        for variable, kind in [(source, 'read'), (target, 'write')]:
            sites.append(dict(program='A', source_file='A.CBL', paragraph='WORK', line_start=line,
                statement=f'MOVE {source} TO {target}.', variable=variable, access_kind=kind))
    sites.append(dict(program='A', source_file='OTHER.CPY', paragraph='WORK', line_start=10,
                      statement='MOVE X TO TEMP.', variable='UNRELATED', access_kind='write'))
    definitions = [dict(name='TEMP', origin='WORKING-STORAGE',
                        relationships={'declarations': [dict(statement='01 TEMP PIC ZZ9.')]})]
    monkeypatch.setattr(evidence, 'rows', lambda p, t: definitions if t == 'variables' else sites)
    result = evidence.execute('data_dependencies', dict(programs=['A'], source='X', target='Y'))
    assert result['returned'] == 1
    assert result['rows'][0]['variables'][1]['origin'] == 'WORKING-STORAGE'
    assert [(e['from'], e['to']) for e in result['rows'][0]['steps']] == [('X', 'TEMP'), ('TEMP', 'Y')]
    assert evidence.execute('data_dependencies', dict(programs=['A'], source='X', target='Y', max_depth=1))['returned'] == 0
    assert evidence.execute('data_dependencies', dict(programs=['A'], source='X', target='UNRELATED'))['returned'] == 0
    assert 'not proof' in result['limitation']


def test_empty_access_evidence_does_not_claim_declaration_absence(evidence, monkeypatch):
    from cobol_rag.investigation import collection_contracts
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [])
    result = evidence.execute('variable_access', dict(programs=['A'], variables=['MISSING']))
    contract = collection_contracts(evidence, [result['collection_evidence_id']])[0]
    assert 'does not prove' in contract['evidence_scope']


def test_empty_call_result_states_parameter_scope(evidence):
    from cobol_rag.investigation import collection_contracts
    result = evidence.execute('callers', dict(target='A'))
    contract = collection_contracts(evidence, [result['collection_evidence_id']])[0]
    assert contract['total_matches'] == 0
    assert 'no matching call parameters' in contract['evidence_scope']


def test_optional_review_repair_null_does_not_reject_valid_answer():
    from cobol_rag.investigation import review_answer
    budget = FakeBudget([dict(passed=True, issues=[], repair=None, corrected_request=None)])
    review = review_answer(budget, 'Review', dict(evidence_contracts=[]), [])
    assert review['passed'] is True and budget.calls == 1


def test_incidental_call_evidence_does_not_invent_direction_requirement():
    from cobol_rag.investigation import call_review_errors
    contracts = [dict(evidence_id='E1', relation=dict(caller_scope=['A'], target_filters=[]))]
    assert not call_review_errors(dict(requested_call_relation=dict(direction='not_requested', reason='Program purpose overview')), contracts)
    # An explicit incoming question still cannot use unfiltered outgoing calls.
    assert call_review_errors(dict(requested_call_relation=dict(direction='incoming', targets=['A'])), contracts)


def test_incoming_request_target_alias_preserves_direction(evidence):
    from cobol_rag.investigation import call_review_errors
    found = evidence.execute('callers', dict(target='A'))
    contracts = [dict(evidence_id=found['collection_evidence_id'], relation=found['relation'])]
    assert not call_review_errors(dict(requested_call_relation=dict(direction='incoming', target='A')), contracts)
    assert call_review_errors(dict(requested_call_relation=dict(direction='outgoing', callers=['A'])), contracts)


def test_empty_relation_review_rechecks_projection_not_auto_acceptance():
    from cobol_rag.investigation import review_answer
    class ProjectionBudget(FakeBudget):
        def call(self, instructions, payload, **kwargs):
            assert 'empty_relation_proof' in payload
            if self.calls == 1:
                assert 'previous_review' in payload
            return super().call(instructions, payload, **kwargs)
    budget = ProjectionBudget([dict(passed=False, issues=['Parameters missing']), dict(passed=True, issues=[])])
    review = review_answer(budget, 'Review', dict(evidence_contracts=[], verified_collections=[
        dict(total_matches=0, relation=dict(direction='incoming_to_target'))]), [])
    assert review['passed'] is True and budget.calls == 2


def test_copybook_review_join_preserves_unknown_and_proof(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    tools = EvidenceTools(AppConfig())
    monkeypatch.setattr(tools, 'root', lambda p: None)
    books = dict(content=dict(inclusions=[dict(copybook='STATE'), dict(copybook='OLD')]))
    review = dict(content=dict(needs_review_copybooks=['OLD'], unused_copybooks_proven=[], proof_level='static'))
    monkeypatch.setattr(tools, 'load', lambda p, a: deepcopy(books if a == 'architecture.copybooks.json' else review))
    result = tools.execute('query', dict(programs=['A'], table='copybooks', where=[dict(field='needs_review', op='eq', value=True)]))
    assert [r['name'] for r in result['rows']] == ['OLD']
    assert result['rows'][0]['proven_unused'] is False
    def missing_review(p, a):
        if a != 'architecture.copybooks.json':
            raise ToolError('Analysis unavailable')
        return deepcopy(books)
    monkeypatch.setattr(tools, 'load', missing_review)
    ROW_CACHE.clear()  # The artifacts changed; a running API keys this by corpus generation.
    assert all('needs_review' not in r for r in tools.rows('A', 'copybooks'))


def test_cfg_call_is_not_cobol_call():
    from cobol_rag.investigation import call_kind_errors
    rows = [dict(source_operation='PERFORM', **{'from': 'CHECK', 'to': 'FAIL', 'type': 'CALL'})]
    assert call_kind_errors('CHECK reaches FAIL via CALL.', rows)
    assert not call_kind_errors('CHECK reaches FAIL via PERFORM.', rows)


def test_source_declaration_hints_include_commented_group(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    tools = EvidenceTools(AppConfig())
    monkeypatch.setattr(tools, 'root', lambda p: None)
    monkeypatch.setattr(tools, 'path', lambda *a: None)
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts._read_source_lines', lambda *a: [
        dict(line=7, source_file='A.CBL', normalized='01 GROUP-NAME.', is_comment=True, division='DATA DIVISION'),
        dict(line=8, source_file='A.CBL', normalized='* 03 CHILD PIC X.', is_comment=True, division='DATA DIVISION')])
    rows = tools.rows('A', 'source')
    assert [r['declaration']['name'] for r in rows] == ['GROUP-NAME', 'CHILD']
    assert all(r['declaration']['active'] is False for r in rows)


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B'))
    data = {
        ('A', 'files'): [dict(name='A.CBL', source_file='A.CBL')],
        ('B', 'files'): [dict(name='B.CBL', source_file='B.CBL')],
        ('A', 'variables'): [dict(name='V1', controls_flow=True), dict(name='V2', controls_flow=False)],
        ('B', 'variables'): [dict(name='V1', controls_flow=False)],
        ('A', 'calls'): [dict(name='B', caller='A', target='B', commarea='AREA')],
        ('B', 'calls'): [],
    }
    def rows(self, program, table):
        return [dict(r, program=program, _artifact=table, _row_id=f'{program}:{table}:{i}')
                for i, r in enumerate(deepcopy(data[(program, table)]))]
    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    return EvidenceTools(AppConfig())


def test_count_followup_preserves_collection(evidence):
    count = evidence.execute('query', dict(programs=['A'], table='variables', limit=0))
    assert count['total_matches'] == 2 and count['returned'] == 0
    followup = EvidenceTools(AppConfig(), evidence.memory)
    filtered = followup.execute('select', dict(result_id=count['result_id'], basis='collection',
        where=[dict(field='controls_flow', op='eq', value=True)]))
    assert [r['name'] for r in filtered['rows']] == ['V1']


def test_review_contract_retains_filter_and_count_beyond_preview(evidence):
    from cobol_rag.investigation import collection_contracts
    result = evidence.execute('query', dict(programs=['A'], table='variables',
        where=[dict(field='controls_flow', op='eq', value=True)]))
    contracts = collection_contracts(evidence, [result['rows'][0]['evidence_id']])
    assert contracts[0]['recipe']['args']['where'][0]['value'] is True
    assert contracts[0]['total_matches'] == 1
    assert contracts[0]['complete'] is True
    empty = evidence.execute('callers', dict(target='A'))
    assert collection_contracts(evidence, [empty['collection_evidence_id']])[0]['total_matches'] == 0


def test_single_predicate_protocol_normalization():
    decision = dict(action='tools', calls=[dict(tool='query', args=dict(
        programs=['A'], table='variables', where='controls_flow eq true'))])
    normalized = normalize_decision(decision, None)
    assert normalized['calls'][0]['args']['where'] == [dict(field='controls_flow', op='eq', value=True)]
    decision['calls'][0]['args']['where'] = 'controls_flow eq true OR origin eq COPY'
    assert isinstance(normalize_decision(decision, None)['calls'][0]['args']['where'], str)
    for expression, op in [('target IS NOT NULL', 'neq'), ('target IS NULL', 'eq')]:
        decision['calls'][0]['args']['where'] = expression
        assert normalize_decision(decision, None)['calls'][0]['args']['where'] == [dict(field='target', op=op, value=None)]


def test_graph_list_checks_endpoints_not_table_label(evidence, monkeypatch):
    from cobol_rag.investigation import answer_checks
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='edge1',
             **{'from': 'PREP', 'to': 'FAIL', 'condition': 'RC = 1'})])
    result = evidence.execute('flow_edges', dict(programs=['A'], paragraph='FAIL', direction='incoming'))
    candidate = dict(answer='PREP transfers to FAIL when RC = 1.', mode='technical', status='complete',
        collection_output='list', result_id=result['result_id'], evidence_ids=[result['collection_evidence_id']])
    assert not answer_checks('Which paragraphs enter FAIL?', candidate, evidence, [], dict(output='list'))
    candidate['answer'] = 'edges'
    assert any('PREP' in e for e in answer_checks('Which paragraphs enter FAIL?', candidate, evidence, [], dict(output='list')))


def test_program_wide_flow_edges_do_not_require_a_paragraph(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='edge1',
             **{'from': 'MAIN', 'to': 'PREP', 'condition': 'READY'}),
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='edge2',
             **{'from': 'PREP', 'to': 'DONE', 'condition': None})])
    all_edges = evidence.execute('flow_edges', dict(programs=['A']))
    assert all_edges['total_matches'] == 2
    assert [(r['from'], r['to']) for r in all_edges['rows']] == [('MAIN', 'PREP'), ('PREP', 'DONE')]
    assert evidence.execute('flow_edges', dict(programs=['A'], paragraph='PREP',
                                         direction='outgoing'))['total_matches'] == 1
    with pytest.raises(ToolError, match='needs direction'):
        evidence.execute('flow_edges', dict(programs=['A'], paragraph='PREP'))


def test_program_wide_flow_answer_uses_graph_evidence(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: [
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='edge1',
             **{'from': 'MAIN', 'to': 'PREP', 'condition': 'READY'}),
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='edge2',
             **{'from': 'PREP', 'to': 'DONE', 'condition': None})])
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='flow_edges', args=dict(programs=['A']))]),
        dict(action='final', mode='technical', status='complete', evidence_ids=['E1'],
             answer='The static graph records MAIN to PREP when READY, then PREP to DONE. [E1]'),
        dict(passed=True, issues=[]),
    ])
    result = investigate('What is the control flow inside A?', AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question='What is the control flow inside A?',
                                               output='summary', scope='corpus', depth='standard', limit=None))
    assert result['status'] == 'complete', result['trace']


def test_source_member_resolves_unique_cross_platform_analyzer_path(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(program=p, source_file='A.CBL', line=12, paragraph='MAIN', text='PERFORM PREP.',
             _artifact='program.source_lines.jsonl', _row_id='line12')])
    result = evidence.execute('source_range', dict(program='A',
        source_file=r'D:\analysis\input\A.CBL', start=12, end=12))
    assert result['rows'][0]['text'] == 'PERFORM PREP.'


def test_large_profile_reads_larger_bounded_source_window(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: [
        dict(program=p, source_file='A.CBL', line=i, paragraph='MAIN', text=f'LINE {i}',
             _artifact='program.source_lines.jsonl', _row_id=f'line{i}') for i in range(1, 201)])
    standard = EvidenceTools(AppConfig())
    large = EvidenceTools(replace(AppConfig(), investigation=InvestigationConfig(
        profile='large', source_line_limit=240)))
    page = standard.execute('source_range', dict(program='A', start=1, end=200))
    assert page['returned'] == 120
    assert not page['requested_complete']
    assert page['continuation_spans'] == [[121, 200]]
    assert large.execute('source_range', dict(program='A', start=1, end=200))['returned'] == 200


def test_reopening_verified_jcl_step_details_is_idempotent(jcl_package):
    tools = EvidenceTools(AppConfig())
    locator = tools.execute('query', dict(programs=['A'], table='jcl_steps'))
    details = tools.execute('jcl_details', dict(evidence_id=locator['rows'][0]['evidence_id']))
    repeated = tools.execute('jcl_details', dict(evidence_id=details['evidence_id']))
    assert repeated == details
    job = tools.execute('jcl_details', dict(evidence_id=details['evidence_id'], jcl_scope='job'))
    assert job['complete_execution_inventory']


def test_bad_followup_tool_does_not_hide_already_verified_answer(jcl_package):
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='jcl_steps'))]),
        dict(action='tools', calls=[dict(tool='jcl_details', args=dict(evidence_id='E2'))]),
        dict(action='tools', calls=[dict(tool='jcl_details', args=dict(evidence_id='E999'))]),
        dict(action='final', answer="A receives PARM='TEST'. [E3]", mode='technical',
             status='complete', evidence_ids=['E3']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('What invocation parameter does A receive?', AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question='What invocation parameter does A receive?',
                                               output='other', limit=None, jcl_detail='parm'))
    assert result['status'] == 'complete', result['trace']
    assert any(step.get('status') == 'error' for step in result['trace'])


def test_large_program_inventory_is_a_labelled_partial_page(monkeypatch):
    programs = tuple(f'UNSEEN{i:03}' for i in range(60))
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: programs)
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: [])
    answer = 'Showing 25 of 60 analyzed programs: ' + ', '.join(programs[:25]) + '. More remain; next offset 25.'
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='inventory', args={})]),
        dict(action='final', answer=answer, mode='technical', status='partial', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('List the indexed program inventory.', AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question='List the indexed program inventory.',
                                               output='list', limit=None))
    assert result['status'] == 'partial', result['trace']
    assert any(step.get('tool') == 'inventory' and step['args']['limit'] == 25 for step in result['trace'])


def test_empty_filtered_jcl_collection_needs_no_nonexistent_dd_details(monkeypatch):
    from cobol_rag.investigation import answer_checks
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    monkeypatch.setattr(EvidenceTools, 'root', lambda self, p: __import__('pathlib').Path('/tmp'))
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, p, a: {'content': {
        'known_jobs': [], 'matching_steps': [], 'unknowns': []}})
    tools = EvidenceTools(AppConfig())
    result = tools.execute('query', dict(programs=['A'], table='jcl_unknowns'))
    candidate = dict(answer='No uncertain dataset assignments are recorded for A in the supplied JCL.',
                     mode='technical', status='complete', evidence_ids=[result['collection_evidence_id']])
    assert not answer_checks('Which assignments have unknown direction?', candidate, tools, [],
                             dict(output='other', jcl_detail='dds'))


def test_sysout_destination_not_dd_name_or_bold_markup(jcl_package):
    from cobol_rag.investigation import answer_checks
    tools = EvidenceTools(AppConfig())
    locator = tools.execute('query', dict(programs=['A'], table='jcl_steps'))
    details = tools.execute('jcl_details', dict(evidence_id=locator['rows'][0]['evidence_id']))
    candidate = dict(answer='The destination is **SYSOUT**.', mode='technical', status='complete',
                     evidence_ids=[details['evidence_id']])
    errors = answer_checks('Where is SYSOUT routed?', candidate, tools, [], dict(jcl_detail='sysout'))
    assert any('destination missing' in error for error in errors)
    candidate['answer'] = 'DD SYSOUT uses SYSOUT=*.'
    assert not answer_checks('Where is SYSOUT routed?', candidate, tools, [], dict(jcl_detail='sysout'))


def test_review_scope_payload_is_bounded_without_mutating_executor_contract():
    from cobol_rag.investigation import bounded_review_payload
    original = dict(relation=dict(caller_scope=[f'UNIT{i}' for i in range(2000)], targets=['Z']),
                    text='source text remains intact')
    bounded = bounded_review_payload(original)
    assert len(bounded['relation']['caller_scope']) == 16
    assert bounded['relation']['caller_scope_scope']['total'] == 2000
    assert len(original['relation']['caller_scope']) == 2000
    assert bounded['relation']['targets'] == ['Z']
    assert bounded['text'] == original['text']


@pytest.mark.parametrize('relation', [dict(direction='outgoing', targets=['NEWPROG']),
                                      dict(direction='incoming', callers=['NEWPROG'])])
def test_incomplete_resolver_roles_are_not_frozen_as_false_obligations(relation):
    from cobol_rag.investigation import usable_request
    original = dict(resolved_question='Identify the program at this call site.',
                    output='other', limit=None, call_relation=relation)
    repaired = usable_request(original)
    assert 'call_relation' not in repaired
    assert repaired['resolved_question'] == original['resolved_question']
    assert original['call_relation'] == relation


def test_large_profile_env_keeps_standard_defaults_untouched(monkeypatch):
    from cobol_rag.config import _apply_env_overrides
    monkeypatch.delenv('COBOL_RAG_INVESTIGATION_PROFILE', raising=False)
    assert _apply_env_overrides({}).get('investigation') is None
    monkeypatch.setenv('COBOL_RAG_INVESTIGATION_PROFILE', 'large')
    settings = InvestigationConfig(**_apply_env_overrides({})['investigation'])
    assert (settings.profile, settings.max_model_calls, settings.max_tool_calls) == ('large', 24, 40)
    assert (settings.context_window, settings.source_line_limit, settings.preview_chars) == (32768, 240, 18000)
    assert InvestigationConfig().profile == 'standard'


def test_jcl_tables_keep_step_and_dataset_provenance(monkeypatch):
    payload = {'content': {'matching_jobs': [{'job': 'JOB1'}],
                           'matching_steps': [{'job': 'JOB1', 'step': 'RUN', 'program': 'A'}],
                           'reads': [{'job': 'JOB1', 'step': 'RUN', 'ddname': 'INPUT', 'dsn': 'DATA.IN'}],
                           'writes': [], 'sysout': [], 'unknowns': [], 'deletes': []}}
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    tools = EvidenceTools(AppConfig())
    monkeypatch.setattr(tools, 'root', lambda program: __import__('pathlib').Path('/tmp'))
    monkeypatch.setattr(tools, 'load', lambda program, artifact: payload)
    assert tools.rows('A', 'jcl_steps')[0]['step'] == 'RUN'
    read = tools.rows('A', 'jcl_reads')[0]
    assert (read['job'], read['ddname'], read['_artifact']) == ('JOB1', 'INPUT', 'jcl.file_io.json')
    assert read['name'] == 'JOB1/RUN/INPUT/DATA.IN'
    assert tools.rows('A', 'jcl_writes') == []


@pytest.fixture
def jcl_package(tmp_path, monkeypatch):
    import json
    runs = tmp_path / '.runs'
    root = runs / '_corpus' / 'rag' / 'final_scripts' / 'A'
    root.mkdir(parents=True)
    output = runs / 'A' / 'analysis' / 'output' / 'jcl'
    job = output / 'MYJOB'
    job.mkdir(parents=True)
    (root / 'jcl').symlink_to(output, target_is_directory=True)
    source = runs / 'A' / 'analysis' / 'work' / 'program_packages' / 'A' / 'jcl' / 'MYJOB.JCL'
    source.parent.mkdir(parents=True)
    source.write_text("//MYJOB JOB\n//RUN EXEC PGM=A,\n// PARM='TEST'\n//SYSOUT DD SYSOUT=*\n")
    step = dict(type='jcl.steps', job='MYJOB', step='RUN', program='A', scope='job',
                exec_kind='program', source=str(source), source_lines={'start': 2, 'end': 3},
                parameters={'PARM': "'TEST'"}, dds=[dict(ddname='IN', dsn='DATA.IN'),
                                                     dict(ddname='SYSOUT', sysout='*')])
    (job / 'jcl.steps.RUN.json').write_text(json.dumps(step))
    (job / 'jcl.steps.NEXT.json').write_text(json.dumps(dict(step, step='NEXT', program='NOT_INDEXED')))
    (job / 'jcl.steps.PROC_UNUSED.json').write_text(json.dumps(dict(
        step, step='PROC.UNUSED', program='NOT_INVOKED', scope='procedure_definition')))
    summary = dict(type='jcl.summary', job='MYJOB', source=str(source),
                   execution_steps_count=2, unresolved_procedures=[], warnings=[])
    (job / 'jcl.summary.json').write_text(json.dumps(summary))
    anchor = dict(job='MYJOB', step='RUN', program='A', source=str(source),
                  source_artifact='MYJOB/jcl.steps.RUN.json', dds_count=2)
    (root / 'jcl.file_io.json').write_text(json.dumps(dict(content=dict(
        matching_steps=[anchor], known_jobs=['MYJOB']))))
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    monkeypatch.setattr(EvidenceTools, 'root', lambda self, program: root)
    return job, step, summary


@pytest.mark.parametrize(('question', 'facet', 'output', 'answer'), [
    ('Show the EXEC statement for A.', 'exec', 'other', "//RUN EXEC PGM=A,\n// PARM='TEST'"),
    ('What PARM does the JCL give A?', 'parm', 'other', "PARM is 'TEST'."),
    ('Which DDs are defined for the step that runs A?', 'dds', 'list', 'IN and SYSOUT.'),
])
def test_jcl_step_details_answer_from_existing_package(jcl_package, question, facet, output, answer):
    budget = FakeBudget([
        dict(calls=[dict(tool='query', args=dict(programs=['A'], table='jcl_steps'))]),
        dict(action='tools', calls=[dict(tool='jcl_details', args=dict(evidence_id='E2', jcl_scope='step'))]),
        dict(action='final', mode='technical', status='complete', answer=answer, evidence_ids=['E2', 'E3']),
        dict(passed=True, issues=[]),
    ])
    result = investigate(question, AppConfig(), budget=budget, resolved_request=dict(
        resolved_question=question, scope='corpus', output=output, limit=None, jcl_scope='step', jcl_detail=facet))
    assert result['status'] == 'complete', result.get('trace')
    details = result['tools'].evidence['E3']
    assert details['exec_source'] == [{'line': 2, 'text': '//RUN EXEC PGM=A,'},
                                     {'line': 3, 'text': "// PARM='TEST'"}]
    assert details['parameters']['PARM'] == "'TEST'"
    assert [dd['ddname'] for dd in details['dds']] == ['IN', 'SYSOUT']


def test_jcl_job_scope_includes_unindexed_programs_and_requires_job_evidence(jcl_package):
    from cobol_rag.investigation import answer_checks
    tools = EvidenceTools(AppConfig())
    step = tools.execute('query', dict(programs=['A'], table='jcl_steps'))['rows'][0]
    question = 'Does the same JCL job run other programs besides A?'
    request = dict(output='other', jcl_scope='job', job_inventory=True)
    candidate = dict(answer='No other programs run.', mode='technical', status='complete',
                     evidence_ids=[step['evidence_id']])
    assert any('Whole-job claims require' in error for error in
               answer_checks(question, candidate, tools, [], request))
    detail = tools.execute('jcl_details', dict(evidence_id=step['evidence_id'], jcl_scope='job'))
    assert detail['complete_execution_inventory']
    assert detail['invoked_programs'] == ['A', 'NOT_INDEXED']
    candidate.update(answer='Step NEXT runs NOT_INDEXED.', evidence_ids=[detail['evidence_id']])
    assert not answer_checks(question, candidate, tools, [], request)


def test_jcl_unresolved_job_and_outside_source_are_not_complete_evidence(jcl_package, tmp_path):
    import json
    job, step, summary = jcl_package
    (job / 'jcl.summary.json').write_text(json.dumps(dict(summary, unresolved_procedures=['UNKNOWN'])))
    outside = tmp_path / 'OUTSIDE.JCL'
    outside.write_text('secret\n' * 4)
    (job / 'jcl.steps.RUN.json').write_text(json.dumps(dict(step, source=str(outside))))
    tools = EvidenceTools(AppConfig())
    steps = tools.execute('query', dict(programs=['A'], table='jcl_steps'))
    eid = steps['rows'][0]['evidence_id']
    assert not tools.execute('jcl_details', dict(evidence_id=eid, jcl_scope='job'))['complete_execution_inventory']
    detail = tools.execute('jcl_details', dict(evidence_id=eid))
    assert detail['exec_source'] is None
    assert detail['parameters'] == {'PARM': "'TEST'"}
    with pytest.raises(ToolError, match='row evidence ID'):
        tools.execute('jcl_details', dict(evidence_id=steps['collection_evidence_id']))
    bad = tools.register(dict(steps['rows'][0], source_artifact='../jcl.steps.RUN.json'))
    with pytest.raises(ToolError, match='Invalid JCL step artifact reference'):
        tools.execute('jcl_details', dict(evidence_id=bad))


def test_jcl_procedure_definition_is_not_a_job_invocation(jcl_package):
    import json
    job, step, summary = jcl_package
    (job / 'jcl.steps.RUN.json').write_text(json.dumps(dict(step, scope='procedure_definition', parameters={})))
    (job / 'jcl.summary.json').write_text(json.dumps(dict(summary, execution_steps_count=1)))
    tools = EvidenceTools(AppConfig())
    eid = tools.execute('query', dict(programs=['A'], table='jcl_steps'))['rows'][0]['evidence_id']
    detail = tools.execute('jcl_details', dict(evidence_id=eid, jcl_scope='job'))
    assert not detail['linked_step_is_invocation']
    assert not detail['complete_execution_inventory']
    assert detail['invoked_programs'] == ['NOT_INDEXED']
    step_detail = tools.execute('jcl_details', dict(evidence_id=eid))
    assert step_detail['scope'] == 'procedure_definition'
    assert step_detail['parameters'] == {}  # Known empty, not unavailable.


def test_jcl_dd_guard_keeps_dds_without_named_datasets(jcl_package):
    from cobol_rag.investigation import answer_checks
    tools = EvidenceTools(AppConfig())
    eid = tools.execute('query', dict(programs=['A'], table='jcl_steps'))['rows'][0]['evidence_id']
    detail = tools.execute('jcl_details', dict(evidence_id=eid))
    candidate = dict(answer='IN is defined.', mode='technical', status='complete',
                     evidence_ids=[detail['evidence_id']])
    assert 'JCL answer omits recorded DD names: SYSOUT' in answer_checks(
        'Which DDs are defined?', candidate, tools, [], dict(output='list', jcl_detail='dds'))


@pytest.mark.parametrize('suffix', ['', ' Cite the JCL source.'])
def test_jcl_job_step_prose_passes_collection_validation(monkeypatch, suffix):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    monkeypatch.setattr(EvidenceTools, 'root', lambda self, program: __import__('pathlib').Path('/tmp'))
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {
        'content': {'matching_steps': [dict(job='MYJOB', step='PROC.RUN', program='A',
            source='/jcl/MYJOB.JCL', source_lines=[29, 30])], 'known_jobs': ['MYJOB']}})
    question = 'Which JCL job and step execute A?' + suffix
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(table='jcl_steps',
            where=[dict(field='program', op='eq', value='A')]))]),
        dict(action='final', mode='technical', status='complete',
             answer='Job MYJOB runs A in step PROC.RUN (MYJOB.JCL, lines 29–30) [E2].',
             evidence_ids=['E2']),
        dict(passed=True, issues=[]),
    ])
    result = investigate(question, AppConfig(), budget=budget,
        resolved_request=dict(resolved_question=question, scope='corpus', output='list', limit=None))
    assert result['status'] == 'complete', result.get('trace')
    assert result['tools'].evidence['E2']['source_file'] == 'MYJOB.JCL'
    from cobol_rag.investigation import missing_collection_members
    bundle = result['tools'].evidence['E1']
    assert missing_collection_members(bundle, 'MYJOB and the wrong step OTHER.RUN') == ['MYJOB/PROC.RUN']
    assert missing_collection_members(bundle, 'MYJOB/PROC.RUN') == []


def test_jcl_dataset_table_keeps_unknown_direction_and_empty_coverage(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B'))
    monkeypatch.setattr(EvidenceTools, 'root', lambda self, program: __import__('pathlib').Path('/tmp'))
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {'content': {
        'known_jobs': ['JOB'], 'matching_steps': [{'job': 'JOB'}] if program == 'A' else [],
        'reads': [dict(job='JOB', step='RUN', ddname='INPUT', dsn='DATA.IN')] if program == 'A' else [],
        'unknowns': [dict(job='JOB', step='RUN', ddname='MAYBE', dsn='DATA.MAYBE')] if program == 'A' else [],
        'sysout': [dict(job='JOB', step='RUN', ddname='PRINT', sysout='*')] if program == 'A' else [],
    }})
    tools = EvidenceTools(AppConfig())
    result = tools.execute('query', dict(table='jcl_datasets', programs=['A', 'B']))
    assert [(row['name'], row['access_type']) for row in result['rows']] == [
        ('DATA.IN', 'read'), ('DATA.MAYBE', 'unknown')]
    assert result['jcl_coverage'] == [dict(program='A', known_jobs=1, linked_steps=1),
                                     dict(program='B', known_jobs=1, linked_steps=0)]
    empty = tools.execute('query', dict(table='jcl_datasets', programs=['B']))
    assert empty['total_matches'] == 0 and empty['jcl_coverage'][0]['known_jobs'] == 1


def test_compare_programs_needs_no_result_handles(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda program, table: [
        dict(name=name, program=program, _artifact=table, _row_id=f'{program}:{name}')
        for name in ('SHARED', f'{program}-ONLY')])
    result = evidence.execute('compare_programs', dict(table='copybooks', left_value='A',
        right_value='B', operation='intersection'))
    assert [row['name'] for row in result['rows']] == ['SHARED']
    assert {member['program'] for member in result['rows'][0]['members']} == {'A', 'B'}


def test_corpus_file_count_uses_source_map_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B'))
    monkeypatch.setattr(EvidenceTools, 'root', lambda self, program: tmp_path)
    monkeypatch.setattr(EvidenceTools, 'path', lambda self, program, artifact: tmp_path / artifact)
    monkeypatch.setattr(EvidenceTools, 'load', lambda self, program, artifact: {'files': [
        dict(source_file=f'{program}.CBL', line_count=100),
        dict(source_file='COMMON.CPY', line_count=10)]})
    def no_full_scan(*args):
        pytest.fail('The full source map should not be scanned for a count.')
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts._read_source_lines', no_full_scan)
    tools = EvidenceTools(AppConfig())
    decision = normalize_decision(dict(action='query', args=dict(table='files', limit=0)), tools)
    call = decision['calls'][0]
    result = tools.execute(call['tool'], call['args'])
    assert (result['unit'], result['total_matches'], result['returned']) == ('source members per program', 4, 0)


def test_corpus_connections_filter_and_cover_missing_analysis(monkeypatch, tmp_path):
    from pathlib import Path
    root = Path(tmp_path)
    graph = {'schema_version': 1, 'known_jcl_jobs': ['JOB', 'UNLINKED'],
             'jobs_without_analyzed_program_link': ['UNLINKED'],
             'coverage': {'A': {'architecture.call_parameters.json': 'available'},
                                                'B': {'architecture.call_parameters.json': 'missing'}},
             'limitations': ['Only published programs are covered.'],
             'edges': [{'kind': 'program_call', 'source': 'A', 'target': 'B', 'program': 'A',
                        'source_artifact': 'architecture.call_parameters.json',
                        'evidence': {'line_start': 42}},
                       {'kind': 'jcl_exec', 'source': 'JOB/RUN', 'target': 'A', 'program': 'A',
                        'source_artifact': 'jcl.file_io.json', 'evidence': {}}]}
    (root / 'corpus.relationships.json').write_text(__import__('json').dumps(graph))
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B'))
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.find_final_scripts_root', lambda: root)
    tools = EvidenceTools(AppConfig())
    result = tools.execute('connections', {'where': [{'field': 'kind', 'op': 'eq', 'value': 'program_call'}]})
    assert (result['total_matches'], result['rows'][0]['target']) == (1, 'B')
    summary = tools.evidence[result['collection_evidence_id']]
    assert summary['coverage']['B']['architecture.call_parameters.json'] == 'missing'
    assert summary['jobs_without_analyzed_program_link'] == ['UNLINKED']
    from cobol_rag.investigation import missing_collection_members
    assert missing_collection_members(summary, 'A calls B.') == []
    assert missing_collection_members(summary, 'A calls C.') == ['program_call:A->B']


def test_social_claim_failure_can_rewrite_without_tools(evidence):
    budget = FakeBudget([
        dict(action='final', mode='conversational', status='complete', evidence_ids=[], answer='Good morning! A has two variables.'),
        dict(passed=False, issues=['Unsupported program fact'], repair='answer'),
        dict(action='final', mode='conversational', status='complete', evidence_ids=[], answer='Good morning!'),
        dict(passed=True, issues=[]),
    ])
    result = investigate('Good morning!', AppConfig(), budget=budget,
        resolved_request=dict(resolved_question='Good morning!', scope='conversational', output='other', limit=None))
    assert result['status'] == 'complete', result.get('trace')
    assert result['tool_calls'] == 0


def test_social_reply_is_not_a_corpus_claim_when_words_match_index(evidence):
    from cobol_rag.investigation import answer_checks
    evidence.programs = ('A', 'COBOL')
    evidence.mentioned_entities = lambda text: [{'name': 'COBOL', 'program': 'COBOL',
        'entity_type': 'program'}] if 'COBOL' in text.upper() else []
    candidate = dict(answer="I'm doing well. How can I help with COBOL analysis today?",
                     mode='conversational', status='complete', evidence_ids=[])
    request = dict(output='other', scope='conversational')
    assert not answer_checks('How are you today?', candidate, evidence, [], request)
    assert 'corpus_entity_answer_requires_evidence' in answer_checks(
        'Tell me about COBOL.', candidate, evidence, [], dict(output='other', scope='corpus'))


def test_social_answer_finishes_when_corpus_contains_common_word(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'mentioned_entities', lambda self, text: [
        {'name': 'COBOL', 'program': 'COBOL', 'entity_type': 'program'}] if 'COBOL' in text.upper() else [])
    budget = FakeBudget([
        dict(action='final', mode='conversational', status='complete', evidence_ids=[],
             answer="I'm doing well. How can I help with your COBOL analysis today?"),
        dict(passed=True, issues=[]),
    ])
    request = dict(resolved_question='How are you today?', scope='conversational', output='other',
                   depth='brief', limit=None, offset=0)
    result = investigate('How are you today?', AppConfig(), budget=budget, resolved_request=request)
    assert result['status'] == 'complete'
    assert result['model_calls'] == 2


def test_multiple_input_collections_require_selected_answer_set(evidence):
    from cobol_rag.investigation import answer_checks
    a = evidence.execute('query', dict(programs=['A'], table='variables'))
    b = evidence.execute('query', dict(programs=['B'], table='variables'))
    candidate = dict(answer='V1', mode='technical', status='complete', collection_output='list',
        evidence_ids=[a['collection_evidence_id'], b['collection_evidence_id']])
    errors = answer_checks('Which variables are shared?', candidate, evidence, [], dict(output='list', collection_semantics='set_comparison'))
    assert any('Select or compare' in e for e in errors)
    assert not any('omits returned members' in e for e in errors)
    shared = evidence.execute('compare', dict(left_id=a['result_id'], right_id=b['result_id'], operation='intersection'))
    candidate['result_id'] = shared['result_id']
    candidate['evidence_ids'].append(shared['collection_evidence_id'])
    assert not answer_checks('Which variables are shared?', candidate, evidence, [], dict(output='list', collection_semantics='set_comparison'))


def test_selected_subset_does_not_require_context_members(evidence):
    from cobol_rag.investigation import answer_checks
    context = evidence.execute('query', dict(programs=['A'], table='variables'))
    selected = evidence.execute('select', dict(result_id=context['result_id'], basis='collection',
        where=[dict(field='controls_flow', op='eq', value=True)]))
    candidate = dict(answer='V1 controls flow.', mode='technical', status='complete',
        collection_output='list', result_id=selected['result_id'],
        evidence_ids=[context['collection_evidence_id'], selected['collection_evidence_id']])
    assert not answer_checks('Which variables control flow?', candidate, evidence, [], dict(output='list'))
    candidate['answer'] = 'None.'
    assert any('omits returned members' in e for e in answer_checks(
        'Which variables control flow?', candidate, evidence, [], dict(output='list')))


def test_flow_edges_preserves_exact_destination_and_direction(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='1',
             **{'from': 'ENTRY', 'to': 'BROWSE', 'condition': 'PHASE = 2', 'line': 20}),
        dict(name='edges', program=p, _artifact='controlflow.cfg.json', _row_id='2',
             **{'from': 'BROWSE', 'to': 'BROWSE-ENTER', 'condition': 'ENTER KEY', 'line': 30})])
    incoming = evidence.execute('flow_edges', dict(programs=['A'], paragraph='BROWSE', direction='incoming'))
    outgoing = evidence.execute('flow_edges', dict(programs=['A'], paragraph='BROWSE', direction='outgoing'))
    assert incoming['rows'][0]['condition'] == 'PHASE = 2'
    assert outgoing['rows'][0]['to'] == 'BROWSE-ENTER'


def test_entry_condition_context_keeps_static_scope_and_exact_target(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(program=p, _artifact='controlflow.cfg.json', _row_id='entry',
             **{'from': 'ENTRY', 'to': 'BROWSE', 'condition': 'PHASE = 2', 'line': 20}),
        dict(program=p, _artifact='controlflow.cfg.json', _row_id='child',
             **{'from': 'BROWSE', 'to': 'BROWSE-ENTER', 'condition': 'ENTER KEY', 'line': 30})])
    context = evidence.paragraph_flow_context('A', 'BROWSE')
    assert context['incoming']['complete'] is True
    assert context['incoming']['total'] == 1
    assert context['incoming']['rows'][0]['condition'] == 'PHASE = 2'
    assert context['outgoing']['rows'][0]['to'] == 'BROWSE-ENTER'
    assert 'not runtime reachability' in context['evidence_scope']


@pytest.mark.parametrize('passed', [True, False])
def test_entry_condition_review_scope_does_not_override_verdict(passed):
    from cobol_rag.investigation import review_answer
    verdict = dict(passed=passed, issues=[] if passed else ['Wrong destination'], repair='answer')
    class EntryBudget(FakeBudget):
        def call(self, instructions, payload, **kwargs):
            assert 'unless the original question explicitly requests those guarantees' in instructions
            assert 'Still reject unsupported claims of guaranteed execution' in instructions
            assert 'graph citation is not mandatory' in instructions
            assert 'not the GO TO line in isolation' in instructions
            return super().call(instructions, payload, **kwargs)
    result = review_answer(EntryBudget([verdict]), 'Review', {
        'question': 'What condition enters BROWSE?',
        'evidence_contracts': [],
        'paragraph_flow': [{'paragraph': 'BROWSE', 'incoming': {'total': 1}}]}, [])
    assert result['passed'] is passed
    assert result['issues'] == verdict['issues']


def test_group_context_answer_names_source_field_not_only_destination(evidence):
    from cobol_rag.investigation import answer_checks
    evidence.group_contexts.append(dict(program='A', group='SCREEN-ROW',
        source_prefix='SERVICE', candidate_source_fields=['SERVICE-VALUE']))
    source_id = evidence.register(dict(program='A', _artifact='program.source_lines.jsonl',
        source_file='A.CBL', line=10, text='MOVE SERVICE-VALUE TO SCREEN-VALUE.'))
    candidate = dict(mode='technical', status='complete', evidence_ids=[source_id],
                     answer='SCREEN-VALUE is the field from SERVICE.')
    assert any('source_field_names_missing' in error for error in answer_checks(
        'Which fields of SERVICE appear in SCREEN-ROW?', candidate, evidence, []))
    candidate['answer'] = 'SERVICE-VALUE is copied to SCREEN-VALUE.'
    assert not any('source_field_names_missing' in error for error in answer_checks(
        'Which fields of SERVICE appear in SCREEN-ROW?', candidate, evidence, []))


def test_parameter_preparation_and_copybook_categories_are_queryable(monkeypatch, tmp_path):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    tools = EvidenceTools(AppConfig())
    monkeypatch.setattr(tools, 'root', lambda p: tmp_path)
    payloads = {
        'architecture.copybooks.json': {'content': {'inclusions': [{'copybook': 'STATE'}],
            'classified': {'state_context': ['STATE']}, 'classification_note': 'Heuristic'}},
        'architecture.call_parameters.json': {'calls': [{'target': 'SERVICE', 'line_start': 12,
            'parameter_details': [{'parameter': 'AREA', 'variables': [{'variable': 'FLAG',
                'writes_before_call': [{'paragraph': 'PREP', 'line_start': 10, 'statement': 'MOVE 1 TO FLAG'}]}]}]}]},
    }
    def load(p, name):
        if name not in payloads:
            raise ToolError('Analysis unavailable')
        return deepcopy(payloads[name])
    monkeypatch.setattr(tools, 'load', load)
    writes = tools.execute('query', dict(programs=['A'], table='parameter_writes',
        where=[dict(field='parameter', op='eq', value='AREA')]))
    assert writes['rows'][0]['line_start'] == 10
    assert writes['rows'][0]['target'] == 'SERVICE'
    books = tools.execute('query', dict(programs=['A'], table='copybooks',
        where=[dict(field='categories', op='contains', value='state_context')]))
    assert books['rows'][0]['name'] == 'STATE'
    assert books['rows'][0]['classification_note'] == 'Heuristic'


def test_optional_null_options_do_not_break_tool_batch():
    decision = normalize_decision(dict(action='tools', calls=[dict(tool='callees', args=dict(programs=['A'], target=None))]), None)
    assert decision['calls'][0]['args'] == {'programs': ['A']}
    required = normalize_decision(dict(action='tools', calls=[dict(tool='callers', args=dict(target=None))]), None)
    assert required['calls'][0]['args']['target'] is None


def test_grouped_call_kind_claim_must_match_retrieved_calls():
    from cobol_rag.investigation import call_kind_errors
    rows = [dict(program='A', target='B', call_type='CICSLINK'), dict(program='A', target='C', call_type='CICSXCTL')]
    assert call_kind_errors('A makes CICS LINK calls to B and C.', rows)
    assert not call_kind_errors('A makes CICS LINK calls to B.', rows)
    assert not call_kind_errors('A uses CICS LINK to B and CICS XCTL to C.', rows)
    rows[0]['call_inventory_counts'] = {'CICSLINK': 1, 'CICSXCTL': 1}
    assert call_kind_errors('A makes two CICS LINK calls and one CICS XCTL call.', rows)
    assert not call_kind_errors('A makes one CICS LINK call and one CICS XCTL call.', rows)


def test_call_kind_claims_are_checked_per_target_not_per_sentence():
    from cobol_rag.investigation import call_kind_errors
    rows = [dict(program='PD1DF', target=target, call_type=kind) for target, kind in
            [('PD0UTI01', 'CICSLINK'), ('PDODF', 'CALL'), ('PDOTDF', 'CALL')]]
    reply = 'PD1DF calls three external programs: PD0UTI01 (via CICS LINK), PDODF (via CALL), and PDOTDF (via CALL).'
    assert not call_kind_errors(reply, rows)
    errors = call_kind_errors(reply.replace('PDODF (via CALL)', 'PDODF (via CICS LINK)'), rows)
    assert len(errors) == 1 and 'PDODF' in errors[0]
    assert not call_kind_errors('PD1DF uses CICS LINK to PD0UTI01 and a CALL to PDODF.', rows)


def test_calls_only_envelope_is_repaired_but_invalid_calls_remain_invalid():
    from jsonschema import ValidationError, validate
    from cobol_rag.investigation_protocol import decision_schema, validate_tool
    call = dict(tool='source_range', args=dict(program='A', source_file='MYJOB.JCL', start=2, end=3))
    result = normalize_decision(dict(calls=[call]), None)
    assert result == dict(action='tools', calls=[call])
    validate(result, decision_schema())
    for malformed in [dict(calls=[]), dict(calls=[call], answer='Conflict'),
                      dict(calls=[dict(tool='invent_tool', args={})])]:
        with pytest.raises(ValidationError):
            validate(normalize_decision(malformed, None), decision_schema())
    with pytest.raises(ValueError):
        validate_tool('source_range', {'program': 'A'})


def test_detailed_explanation_cannot_claim_complete_with_only_overview(evidence):
    from cobol_rag.investigation import answer_checks
    evidence.evidence['E1'] = dict(_artifact='program.summary.json', program='A', identity='A program')
    candidate = dict(answer='A is a program [E1].', mode='technical', status='complete', evidence_ids=['E1'])
    request = dict(depth='detailed', output='summary')
    assert any('only overview evidence' in e for e in answer_checks('Explain A.', candidate, evidence, [], request))
    assert not any('only overview evidence' in e for e in answer_checks(
        'Explain A.', candidate, evidence, [], dict(depth='brief', output='summary')))
    candidate['status'] = 'partial'
    assert not any('only overview evidence' in e for e in answer_checks('Explain A.', candidate, evidence, [], request))


def test_detailed_description_returns_bounded_behavior_not_written_answer(evidence, monkeypatch):
    original = evidence.rows
    def rows(program, table):
        if table == 'summary':
            return [dict(name=program, program=program, identity='Example', _artifact='program.summary.json', _row_id='summary')]
        if table in {'edges', 'cics'}:
            return [dict(program=program, _artifact=table, _row_id=str(i), paragraph='HANDLER',
                         statement='EXEC CICS RETURN END-EXEC.', condition='FLAG = 1') for i in range(12)]
        return original(program, table)
    monkeypatch.setattr(evidence, 'rows', rows)
    result = evidence.execute('describe', dict(identifier='A', depth='detailed'))
    assert result['detail_coverage']['edges'] == dict(total=12, returned=8)
    assert result['detail_coverage']['cics'] == dict(total=12, returned=8)
    assert 'answer' not in result
    assert all(r['evidence_id'] in evidence.evidence for r in result['rows'])
    assert next(r for r in result['rows'] if r.get('target') == 'B')['relation']['caller_scope'] == ['A']
    preview = tool_view(result)
    assert any(r.get('statement') for r in preview['rows'])
    assert any(r.get('identity') == 'Example' for r in preview['rows'])


def test_wildcard_identifier_is_not_false_absence(evidence):
    with pytest.raises(ToolError, match='literal variable identifiers'):
        evidence.execute('variable_access', dict(programs=['A'], variables=['*'], access_kind='control'))


def test_owner_program_cannot_be_misused_as_declaration_origin(evidence):
    with pytest.raises(ToolError, match='declaration origin'):
        evidence.execute('query', dict(programs=['A'], table='variables',
                         where=[dict(field='origin', op='eq', value='A')], limit=0))


def test_boolean_filter_cannot_silently_match_nothing(evidence):
    with pytest.raises(ToolError, match='boolean'):
        evidence.execute('query', dict(programs=['A'], table='variables',
            where=[dict(field='controls_flow', op='eq', value='eq')]))


def test_unknown_filter_checked_even_after_no_match(evidence):
    with pytest.raises(ToolError, match='unavailable'):
        evidence.execute('query', dict(programs=['A'], table='variables', where=[
            dict(field='name', op='eq', value='MISSING'),
            dict(field='invented_field', op='eq', value=True)]))


def test_corpus_scope_cannot_bypass_evidence_as_general(evidence):
    from cobol_rag.investigation import answer_checks
    candidate = dict(answer='I can list them if you ask.', mode='general', evidence_ids=[])
    assert 'corpus_entity_answer_requires_evidence' in answer_checks(
        'What can I inspect?', candidate, evidence, [], dict(scope='corpus', output='list', limit=None))


def test_reference_resolution_receives_verified_query(evidence):
    from cobol_rag.investigation import resolve_request
    evidence.execute('callees', dict(programs=['A'], target='B'))
    captured = []
    class ResolverBudget:
        def call(self, instructions, payload, *args, **kwargs):
            captured.append(payload)
            return dict(resolved_question='Does C call B?', output='other', limit=None, scope='corpus')
    resolve_request('Does C call it?', '', evidence.memory, ResolverBudget())
    assert captured[0]['previous_verified_query']['args']['table'] == 'calls'
    assert captured[0]['CURRENT QUESTION'] == 'Does C call it?'


def test_exact_member_count_does_not_require_bullet_format(evidence):
    from cobol_rag.investigation import answer_checks
    result = evidence.execute('query', dict(programs=['A'], table='variables', limit=2))
    candidate = dict(answer='The variables are V1 and V2.', mode='technical', status='complete',
                     collection_output='list', evidence_ids=[result['collection_evidence_id']])
    assert not answer_checks('List the first two variables.', candidate, evidence, [], dict(output='list', limit=2))


def test_call_target_set_keeps_caller_scope(evidence):
    result = evidence.execute('callers', dict(programs=['A'], target=['B', 'C']))
    assert [r['target'] for r in result['rows']] == ['B']
    assert result['relation']['caller_scope'] == ['A']
    assert result['relation']['target_filters'] == [dict(field='target', op='in', value=['B', 'C'])]


def test_outgoing_target_array_and_string_have_same_relation_meaning(evidence):
    from cobol_rag.investigation import call_review_errors
    result = evidence.execute('callees', dict(programs=['A'], target='B'))
    contracts = [dict(evidence_id='E1', relation=result['relation'])]
    for restriction in (dict(target='B'), dict(targets=['B'])):
        assert not call_review_errors(dict(requested_call_relation=dict(direction='outgoing', callers=['A'], **restriction)), contracts)
    assert call_review_errors(dict(requested_call_relation=dict(direction='outgoing', callers=['A'], targets=['C'])), contracts)


def test_unpaged_target_lookups_are_batched_without_changing_scope(evidence):
    decision = normalize_decision(dict(action='tools', calls=[dict(tool='callers', id='client-label', args=dict(programs=['A'], target=t))
                                                             for t in ['B', 'C', 'D', 'E', 'F']]), evidence)
    assert decision['calls'] == [dict(tool='callers', args=dict(programs=['A'], target=['B','C','D','E','F']))]


def test_equivalent_infix_filter_is_normalized(evidence):
    decision = normalize_decision(dict(action='query', args=dict(programs=['A'], table='variables',
        where=[{'controls_flow': 'eq', 'value': True}])), evidence)
    assert decision['calls'][0]['args']['where'] == [dict(field='controls_flow', op='eq', value=True)]


def test_budget_keeps_json_transport_without_duplicate_decision_prompt(monkeypatch):
    import sys, json
    from cobol_rag.investigation import Budget, schema
    captured = []
    def chat(messages, **kwargs):
        captured.append((messages, kwargs))
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(dict(action='tools', calls=[dict(tool='inventory', args={})]))))
    monkeypatch.setitem(sys.modules, 'llama_index.core.llms', SimpleNamespace(ChatMessage=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, 'cobol_rag.index', SimpleNamespace(build_llm=lambda *a, **kw: SimpleNamespace(chat=chat)))
    contract = schema()
    Budget(AppConfig()).call('Choose a tool.', {'question': 'List programs'}, contract)
    assert captured[0][1]['format'] == 'json'
    assert 'response_schema' not in json.loads(captured[0][0][1]['content'])


def test_row_citation_can_prove_complete_single_member_list(evidence):
    from cobol_rag.investigation import answer_checks
    result = evidence.execute('callees', dict(programs=['A'], target='B'))
    candidate = dict(answer='A calls B with AREA.', mode='technical', status='complete',
                     collection_output='list', evidence_ids=[result['rows'][0]['evidence_id']])
    assert not answer_checks('What parameters are passed to B?', candidate, evidence, [], dict(output='list', limit=None))


def test_list_execution_does_not_inherit_count_only_transport(evidence):
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='variables', limit=0))]),
        dict(action='final', mode='technical', status='complete', answer='V1, V2.', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('Which variables?', AppConfig(), budget=budget,
                         resolved_request=dict(resolved_question='Which variables in A?', output='list', limit=None))
    assert result['status'] == 'complete'
    assert next(s for s in result['trace'] if s.get('tool') == 'query')['returned'] == 2


def test_tool_failure_gets_isolated_argument_repair(evidence):
    repaired_payloads = []
    class RepairBudget(FakeBudget):
        def call(self, instructions, payload, *args, **kwargs):
            if 'failed_request' in payload:
                repaired_payloads.append(deepcopy(payload))
            return super().call(instructions, payload, *args, **kwargs)
    budget = RepairBudget([
        dict(action='query', args=dict(programs=['A'], table='variables', where=[dict(field='origin', op='eq', value='A')], limit=0)),
        dict(action='query', args=dict(programs=['A'], table='variables', limit=0)),
        dict(action='final', mode='technical', status='complete', answer='2', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('How many variables in A?', AppConfig(), budget=budget)
    assert result['status'] == 'complete'
    assert len(repaired_payloads) == 1
    assert 'declaration origin' in repaired_payloads[0]['failed_request']['error']
    assert repaired_payloads[0]['failed_request']['proposed_repair'] == {
        'tool': 'query', 'args': {'programs': ['A'], 'table': 'variables', 'where': [], 'limit': 0}}
    assert 'observations' not in repaired_payloads[0]


@pytest.mark.parametrize('direction,expected', [('asc', 'V1'), ('desc', 'V2')])
def test_sort_representation_preserves_direction_and_pages_after_sort(evidence, direction, expected):
    decision = normalize_decision(dict(action='query', args=dict(programs=['A'], table='variables',
        order_by=[dict(field='name', op=direction)], limit=1)), evidence)
    result = evidence.execute('query', decision['calls'][0]['args'])
    assert result['rows'][0]['name'] == expected


def test_full_list_cannot_pass_as_partial_page_or_omit_output_kind(evidence):
    from cobol_rag.investigation import answer_checks
    page = evidence.execute('query', dict(programs=['A'], table='variables', limit=1))
    candidate = dict(answer='V1', mode='technical', status='complete', evidence_ids=[page['collection_evidence_id']])
    request = dict(output='list', limit=None)
    errors = answer_checks('Which variables?', candidate, evidence, [], request)
    assert any('collection_output' in e for e in errors)
    assert any('incomplete' in e for e in errors)
    candidate['collection_output'] = 'list'
    assert not answer_checks('Which variable?', candidate, evidence, [], dict(output='list', limit=1))


def test_request_is_frozen_before_tools(evidence):
    request = dict(resolved_question='List programs', output='list', limit=None)
    captured = []
    class Capture(FakeBudget):
        def call(self, instructions, payload, *args, **kwargs):
            captured.append(deepcopy(payload.get('resolved_request')))
            return super().call(instructions, payload, *args, **kwargs)
    answer = final()
    answer['collection_output'] = 'list'
    answer['evidence_ids'] = ['E1', 'E2', 'E3']
    answer['request_contract'] = dict(resolved_question='Different question', output='summary', limit=None)
    budget = Capture([dict(action='tools', request_contract=request, calls=[dict(tool='inventory', args={})]),
                      answer, dict(passed=True, issues=[])])
    result = investigate('List programs', AppConfig(), budget=budget)
    assert result['status'] == 'complete'
    assert captured[0] is None
    assert all(c == request for c in captured[1:])


def test_valid_tool_request_without_optional_contract_passes_actual_schema(evidence):
    from jsonschema import validate
    class SchemaCheckingBudget(FakeBudget):
        def call(self, instructions, payload, output_schema=None, **kwargs):
            response = super().call(instructions, payload, output_schema, **kwargs)
            if output_schema:
                validate(response, output_schema)
            return response
    budget = SchemaCheckingBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='variables', limit=0))]),
        dict(action='final', mode='technical', status='complete', answer='2', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('How many variables does A have?', AppConfig(), budget=budget)
    assert result['status'] == 'complete'
    assert result['tool_calls'] == 1


def test_reviewer_cannot_substitute_a_retrieved_callee(evidence):
    request = dict(resolved_question='Does A call C?', output='other', limit=None,
                   call_relation=dict(direction='outgoing', callers=['A'], target='C'))
    budget = FakeBudget([
        dict(action='tools', request_contract=request, calls=[dict(tool='callees', args=dict(programs=['A']))]),
        dict(action='final', mode='technical', status='complete', answer='A calls B.', evidence_ids=['E2']),
        dict(passed=True, issues=[], requested_call_relation=dict(direction='outgoing', callers=['A'], target='B')),
        RuntimeError('stop'), RuntimeError('stop'),
    ])
    result = investigate('Does A call it too?', AppConfig(), budget=budget)
    assert result['status'] == 'failed'
    assert any('Requested callee changed' in issue for step in result['trace'] for issue in step.get('issues', []))


def test_empty_outgoing_calls_survive_incomplete_resolver_relation(evidence):
    # A resolver that misplaced the only named program into targets must not
    # override a reviewer-confirmed caller and a complete empty outgoing set.
    request = dict(resolved_question='What external calls are inside B?', output='list',
                   limit=None, scope='corpus', depth='brief',
                   call_relation=dict(direction='outgoing', targets=['B']))
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='callees', args=dict(programs=['B']))]),
        dict(action='final', mode='technical', status='complete',
             answer='No external calls are recorded for B in the analyzed inventory. [E1]',
             evidence_ids=['E1']),
        dict(passed=True, issues=[], requested_call_relation=dict(direction='outgoing', callers=['B'])),
    ])
    result = investigate('What external calls are inside B?', AppConfig(), budget=budget,
                         resolved_request=request)
    assert result['status'] == 'complete', result['trace']
    assert result['answer'].startswith('No external calls')


def test_displayed_and_whole_collection_are_distinct(evidence):
    page = evidence.execute('query', dict(programs=['A'], table='variables', limit=1))
    shown = evidence.execute('select', dict(result_id=page['result_id'], basis='displayed'))
    whole = evidence.execute('select', dict(result_id=page['result_id'], basis='collection'))
    assert shown['total_matches'] == 1 and whole['total_matches'] == 2


def test_incoming_query_joins_parameter_to_caller(evidence):
    found = evidence.execute('query', dict(programs=['A', 'B'], table='calls',
        where=[dict(field='target', op='eq', value='B')]))
    assert [(r['caller'], r['commarea']) for r in found['rows']] == [('A', 'AREA')]


def test_callers_primitive_keeps_direction_and_parameters(evidence):
    found = evidence.execute('callers', dict(target='B'))
    assert [(r['caller'], r['target'], r['commarea']) for r in found['rows']] == [('A', 'B', 'AREA')]
    assert evidence.execute('callers', dict(target='A'))['total_matches'] == 0


def test_call_relations_preserve_direction_even_when_empty(evidence):
    outgoing = evidence.execute('callees', dict(programs=['A']))
    incoming = evidence.execute('callers', dict(target='A'))
    assert outgoing['total_matches'] == 1 and incoming['total_matches'] == 0
    assert outgoing['relation']['direction'] == 'outgoing_from_callers'
    assert incoming['relation']['direction'] == 'incoming_to_target'
    assert incoming['unit'] == 'program-call records'
    assert incoming['relation']['target_filters'] == [dict(field='target', op='eq', value='A')]
    assert evidence.evidence[incoming['collection_evidence_id']]['relation'] == incoming['relation']
    selected = evidence.execute('select', dict(result_id=incoming['result_id'], basis='collection'))
    assert selected['relation']['direction'] == 'incoming_to_target'


def test_review_cannot_approve_reversed_call_evidence(evidence):
    from cobol_rag.investigation import call_review_errors
    incoming = evidence.execute('callers', dict(target='A'))
    contracts = [dict(evidence_id=incoming['collection_evidence_id'], relation=incoming['relation'])]
    review = dict(passed=True, requested_call_relation=dict(subject='A', direction='outgoing'))
    assert call_review_errors(review, contracts)[0].startswith('call_direction_mismatch')
    review['requested_call_relation']['direction'] = 'incoming'
    assert call_review_errors(review, contracts) == []
    assert call_review_errors(dict(passed=True), contracts)


def test_outgoing_target_filter_is_not_automatically_incoming_question(evidence):
    from cobol_rag.investigation import call_review_errors
    found = evidence.execute('query', dict(programs=['A'], table='calls',
        where=[dict(field='target', op='eq', value='B')]))
    contracts = [dict(evidence_id='E1', relation=found['relation'])]
    # "Does A call B?" and "Does B have A as a caller?" use the same edge.
    for subject, direction in [('A', 'outgoing'), ('B', 'incoming')]:
        assert call_review_errors(dict(requested_call_relation=dict(subject=subject, direction=direction, target='B')), contracts) == []


@pytest.mark.parametrize('text', ['392 MAPA paragraphs', '14 source procedure paragraphs', 'Physical lines: 392', '392 paragraphs'])
def test_metric_labels_cannot_be_swapped(text):
    from cobol_rag.investigation import metric_label_errors
    facts = [dict(metric_facts=[dict(field='mapa_paragraphs', value=14),
        dict(field='source_procedure_paragraphs', value=69), dict(field='physical_source_lines', value=912)])]
    assert metric_label_errors(text, facts)


def test_metric_labels_accept_correct_units():
    from cobol_rag.investigation import metric_label_errors
    facts = [dict(metric_facts=[dict(field='mapa_loc', value=392), dict(field='mapa_paragraphs', value=14),
        dict(field='source_procedure_paragraphs', value=69), dict(field='physical_source_lines', value=912)])]
    assert metric_label_errors('392 MAPA LOC, 14 MAPA paragraphs, 69 source paragraphs and 912 physical lines.', facts) == []


def test_known_external_role_cannot_be_denied_without_lookup(evidence, monkeypatch):
    from cobol_rag.investigation import answer_checks
    from cobol_rag.scope import EntityReference
    monkeypatch.setattr('cobol_rag.scope._catalogue', lambda _: (('A',),
        (EntityReference('A', 'call', 'EXTERNAL-X', 'A|EXTERNAL-X'),)))
    candidate = dict(answer='I have no information about EXTERNAL-X.', mode='general', status='complete', evidence_ids=[])
    assert 'corpus_entity_answer_requires_evidence' in answer_checks('Explain external-x', candidate, evidence, [])
    assert evidence.mentioned_entities('What is external-x?')[0]['entity_type'] == 'call'
    assert evidence.mentioned_entities('good morning') == []


def test_filtered_cics_keeps_host_paragraph_context(evidence, monkeypatch):
    operations = [dict(program='A', name=command, command=command, paragraph='ERROR-HANDLER',
        statement=command, _artifact='architecture.cics_operations.json', _row_id=str(i))
        for i, command in enumerate(['SYNCPOINT', 'LINK', 'ABEND'])]
    monkeypatch.setattr(evidence, 'rows', lambda p, t: deepcopy(operations))
    found = evidence.execute('query', dict(programs=['A'], table='cics',
        where=[dict(field='command', op='eq', value='ABEND')]))
    assert found['total_matches'] == 1  # Context must NOT change the requested selection.
    context = found['paragraph_contexts'][0]
    assert context['entity_type'] == 'paragraph'
    assert [r['command'] for r in context['operations']] == ['SYNCPOINT', 'LINK', 'ABEND']


def test_describe_lookup_records_analysis_gaps(evidence, monkeypatch):
    def missing(p, t):
        if t == 'calls':
            raise ToolError('Analysis gap')
        return []
    monkeypatch.setattr(evidence, 'rows', missing)
    found = evidence.execute('describe', dict(identifier='MISSING-X', programs=['A']))
    lookup = evidence.evidence[found['lookup_evidence_id']]
    assert lookup['matched_roles'] == 0 and lookup['analysis_gaps']


def test_summary_metric_provenance_uses_actual_source_fields(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    tool = EvidenceTools(AppConfig())
    monkeypatch.setattr(tool, 'root', lambda p: None)
    data = {'program.summary.json': dict(content='COBOL program', meta=dict(loc=120, paragraphs=8)),
            'program.comments.json': dict(metrics=dict(total_lines=300, total_procedure_paragraphs=21), comments=[]),
            'controlflow.cfg.json': dict(nodes=list(range(22))), 'architecture.call_parameters.json': dict(calls=[])}
    monkeypatch.setattr(tool, 'load', lambda p, a: deepcopy(data[a]))
    row = tool.rows('A', 'summary')[0]
    facts = {f['field']: f for f in row['metric_facts']}
    assert facts['mapa_loc']['value'] == 120 and facts['mapa_loc']['unit'] == 'MAPA LOC'
    assert facts['source_procedure_paragraphs']['value'] == 21
    assert facts['source_procedure_paragraphs']['source_artifact'] == 'program.comments.json'
    assert set(row['source_artifacts']) == set(data)


def test_empty_collection_supports_scoped_absence(evidence):
    from cobol_rag.investigation import answer_checks
    found = evidence.execute('callers', dict(target='A'))
    candidate = dict(answer='No callers of A were found in this analyzed inventory.', mode='technical',
        status='complete', evidence_ids=[found['collection_evidence_id']])
    assert answer_checks('Who calls A?', candidate, evidence, []) == []


def test_large_member_preview_preserves_last_name():
    result = dict(total_matches=33, rows=[dict(evidence_id=f'E{i}', name=f'LONG-VARIABLE-{i}',
        program='A', statement='x' * 500, controls_flow=True) for i in range(33)])
    view = tool_view(result)
    assert view['returned_member_names'] == [r['name'] for r in result['rows']]
    assert view['preview_incomplete']
    assert view['rows'] and all(r['statement'] == 'x' * 500 for r in view['rows'])


def test_context_packing_keeps_source_facts_and_does_not_mutate_evidence():
    from cobol_rag.investigation import SYSTEM
    from cobol_rag.investigation_context import pack_observations
    rows = [dict(evidence_id='E1', source_file='ERROR.CPY', line=3,
                 statement='EXEC CICS LINK PROGRAM(UTILITY) COMMAREA(ERROR-CODE) LENGTH(4) END-EXEC')]
    newest = dict(result=dict(rows=rows, result_id='new'))
    payload = dict(observations=[dict(result=dict(result_id='old', rows=['x' * 20000])), deepcopy(newest)])
    packed = pack_observations(payload, SYSTEM, 8192)
    assert packed['observations'][-1] == newest
    assert packed['omitted_observations']['result_ids'] == ['old']


def test_alphabetical_alias_matches_verified_order(evidence):
    from cobol_rag.investigation import answer_checks
    result = evidence.execute('query', dict(programs=['A'], table='variables', order_by='name'))
    candidate = dict(answer='V1, V2', mode='technical', status='complete', collection_output='list',
                     result_id=result['result_id'], evidence_ids=[result['collection_evidence_id']])
    assert answer_checks('List variables alphabetically.', candidate, evidence, [],
                         dict(output='list', order_by='alphabetical', limit=None)) == []
    assert any('ordering' in e for e in answer_checks('List in reverse order.', candidate, evidence, [],
                         dict(output='list', order_by='-name', limit=None)))


def test_source_body_alias_and_copybook_predicates(evidence):
    from cobol_rag.investigation_protocol import TOOL_SCHEMAS
    from jsonschema import validate
    for spans in ('body', 'all', ['body'], ['all'], ['start', 'end']):
        decision = normalize_decision(dict(action='source', args=dict(program='A', paragraph='ERROR', spans=spans)), evidence)
        assert decision['calls'][0]['args'] == dict(program='A', paragraph='ERROR')
    args = dict(programs=['A'], where=[dict(field='needs_review', op='eq', value=True)])
    validate(args, TOOL_SCHEMAS['copybooks'])


def test_detailed_read_batch_remains_bounded():
    from cobol_rag.investigation_protocol import decision_schema
    from jsonschema import validate, ValidationError
    call = dict(tool='source', args=dict(program='A', paragraph='WORK'))
    validate(dict(action='tools', calls=[call] * 4), decision_schema())
    with pytest.raises(ValidationError):
        validate(dict(action='tools', calls=[call] * 17), decision_schema())


def test_tool_calls_alias_preserves_operations_and_rejects_conflicts():
    calls = [dict(tool='source_range', args=dict(program='A', start=1, end=9))]
    assert normalize_decision(dict(tool_calls=calls), None) == dict(action='tools', calls=calls)
    with pytest.raises(ToolError, match='Conflicting'):
        normalize_decision(dict(tool_calls=calls, calls=[]), None)


def test_source_line_citations_without_text_are_not_an_answer(evidence):
    from cobol_rag.investigation import answer_checks
    eid = evidence.register(dict(_artifact='program.source_lines.jsonl', program='A',
                                 line=207, source_file='A.CBL', text='MOVE 1 TO X.'))
    candidate = dict(answer=f'Line 207: [{eid}]', mode='technical', status='complete', evidence_ids=[eid])
    assert any('source_entries_missing_text' in e for e in answer_checks('Show A line 207.', candidate, evidence, []))
    candidate['answer'] = f'Line 207: MOVE 1 TO X. [{eid}]'
    assert not answer_checks('Show A line 207.', candidate, evidence, [])
    blank = evidence.register(dict(_artifact='program.source_lines.jsonl', program='A', line=208, text='   '))
    candidate.update(answer=f'Line 208: [{blank}]', evidence_ids=[blank])
    assert not answer_checks('Show A line 208.', candidate, evidence, [])


def test_source_span_representation_repair_does_not_infer_addresses(evidence):
    decision = normalize_decision(dict(action='source', args=dict(program='A', spans=['227,227', '489,489'])), evidence)
    assert decision['calls'][0]['args']['spans'] == [[227, 227], [489, 489]]


def test_old_citations_are_not_reused_as_current_evidence(evidence):
    evidence.memory['last_exchange'] = dict(question='List variables.', answer='V1 and V2 [E1].')
    assert '[E1]' not in evidence.context()['last_exchange']['answer']
    assert '[E1]' in evidence.memory['last_exchange']['answer']


def test_unknown_filter_is_not_silently_ignored(evidence):
    with pytest.raises(ToolError, match='unavailable'):
        evidence.execute('query', dict(programs=['A'], table='variables',
            where=[dict(field='invented', op='eq', value=True)]))


def test_files_tool_alias(evidence):
    result = normalize_decision(dict(action='tools', calls=[dict(tool='files', args=dict(programs=['A']))]), evidence)
    assert result['calls'][0] == dict(tool='files', args=dict(programs=['A']))
    assert evidence.execute('files', {})['total_matches'] == 2


def test_source_range_is_inclusive_and_bounded(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(program=p, source_file='A.CBL', line=n, text=str(n)) for n in range(207, 217)])
    result = evidence.execute('source_range', dict(program='A', start=207, end=215))
    assert [r['line'] for r in result['rows']] == list(range(207, 216))
    with pytest.raises(ToolError):
        evidence.execute('source_range', dict(program='A', start=215, end=207))


def test_copybooks_uses_inclusions_not_filename_extensions(evidence, monkeypatch):
    def rows(p, t):
        assert t == 'copybooks'
        return [dict(name='NO_EXTENSION', program=p, _artifact='architecture.copybooks.json', _row_id='1')]
    monkeypatch.setattr(evidence, 'rows', rows)
    result = evidence.execute('copybooks', dict(programs=['A']))
    assert result['rows'][0]['name'] == 'NO_EXTENSION'


def test_describe_retains_distinct_entity_roles(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(name='X', program=p, _artifact=t)] if t in ('calls', 'copybooks') else [])
    result = evidence.execute('describe', dict(identifier='X', programs=['A']))
    assert {r['entity_type'] for r in result['rows']} == {'calls', 'copybooks'}


def test_describe_preserves_variable_check_sites(evidence, monkeypatch):
    sites = {'control_sites': [{'paragraph': 'CHECK', 'line_start': 49, 'statement': "IF FLAG = 'E'"}]}
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(name='FLAG', program=p,
        _artifact=t, evidence=sites, controls_flow=True)] if t == 'variables' else [])
    result = evidence.execute('describe', {'identifier': 'FLAG', 'programs': ['A']})
    assert tool_view(result)['rows'][0]['evidence'] == sites


def test_variable_access_exposes_late_sites_as_queryable_rows(monkeypatch, tmp_path):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A',))
    tool = EvidenceTools(AppConfig())
    monkeypatch.setattr(tool, 'root', lambda p: tmp_path)
    monkeypatch.setattr(tool, 'load', lambda p, a: {'variables': [dict(variable='VALUE', evidence={
        'read_sites': [dict(paragraph='P', line_start=n, statement=f'MOVE VALUE TO V{n}') for n in range(1, 21)],
        'control_sites': [dict(paragraph='CHECK', line_start=-1, statement='VALUE > ZERO')],
    })]})
    result = tool.execute('query', {'programs': ['A'], 'table': 'variable_access',
        'where': [{'field': 'variable', 'op': 'eq', 'value': 'VALUE'},
                  {'field': 'line_start', 'op': 'eq', 'value': 19}]})
    assert result['total_matches'] == 1
    assert tool_view(result)['rows'][0]['statement'] == 'MOVE VALUE TO V19'
    assert result['rows'][0]['access_kind'] == 'read'
    assert result['rows'][0]['_artifact'] == 'dataflow.used_variables.json'
    control = tool.execute('query', {'programs': ['A'], 'table': 'variable_access',
        'where': [{'field': 'access_kind', 'op': 'eq', 'value': 'unlocated_control'}]})
    assert control['returned'] == 1
    assert control['rows'][0]['line_start'] is None
    assert control['rows'][0]['recorded_line_start'] == -1
    assert tool.execute('variable_access', {'programs': ['A'], 'variables': ['VALUE'], 'access_kind': 'control'})['returned'] == 0
    page = tool.execute('variable_access', {'programs': ['A'], 'variables': ['VALUE', 'OTHER'],
                                          'access_kind': 'read', 'offset': 19, 'limit': 1})
    assert page['total_matches'] == 20 and page['returned'] == 1


def test_source_member_stem_resolves_only_when_unique(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(program=p, source_file='A.CBL', line=50, text='STOP RUN.')])
    assert evidence.execute('source', dict(program='A', source_file='a', spans=[[50, 50]]))['rows'][0]['text'] == 'STOP RUN.'
    with pytest.raises(ToolError, match='Exact available members'):
        evidence.execute('source', dict(program='A', source_file='OTHER', spans=[[50, 50]]))
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(source_file='A.CBL'), dict(source_file='A.CPY')])
    with pytest.raises(ToolError, match='ambiguous'):
        evidence.execute('source', dict(program='A', source_file='A', spans=[[50, 50]]))


def test_quality_tool_preserves_findings_and_proof_limits(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(program=p, _artifact=t,
        commented_out_code_count=15, unreachable_paragraphs=['HANDLER'],
        needs_review_copybooks=['COPY1'], unused_copybooks_proven=[], limitations=['Not compiler proof'])])
    result = evidence.execute('quality', dict(programs=['A']))
    assert len(result['rows']) == 2
    assert result['rows'][0]['commented_out_code_count'] == 15
    assert result['rows'][1]['unused_copybooks_proven'] == []
    assert result['rows'][1]['limitations'] == ['Not compiler proof']


def test_natural_count_is_not_an_explicit_bare_integer_contract():
    from cobol_rag.investigation import response_contract
    assert response_contract('How many variables does A have?').format == 'default'
    assert response_contract('How many variables does A have? Only the number.').format == 'count'


def test_action_schema_requires_final_evidence_and_mode():
    from cobol_rag.investigation import schema
    from jsonschema import validate, ValidationError
    with pytest.raises(ValidationError):
        validate({'action': 'final', 'answer': 'hello'}, schema())
    with pytest.raises(ValidationError, match="'action' is a required property"):
        validate({'answer': 'hello'}, schema())


def test_actionless_complete_greeting_uses_normal_answer_review(evidence):
    budget = FakeBudget([
        dict(answer='Hello! How can I help?', mode='conversational', status='complete', evidence_ids=[]),
        dict(passed=True, issues=[]),
    ])
    result = investigate('hi', AppConfig(), budget=budget,
        resolved_request=dict(resolved_question='hi', scope='conversational', output='other', limit=None))
    assert result['answer'] == 'Hello! How can I help?'
    assert result['status'] == 'complete'
    assert result['tool_calls'] == 0


def test_actionless_final_is_not_inferred_from_incomplete_or_tool_response():
    assert normalize_decision(dict(answer='Hello', mode='conversational', status='complete',
                                   evidence_ids=[]), None)['action'] == 'final'
    assert 'action' not in normalize_decision(dict(answer='Hello', mode='conversational',
                                                  status='complete'), None)
    assert 'action' not in normalize_decision(dict(answer='Hello', mode='conversational',
                                                  status='complete', evidence_ids=[], calls=[]), None)


def test_identical_protocol_error_stops_after_one_repair_attempt(evidence):
    error = ToolError("Invalid decision at []: 'action' is a required property")
    budget = FakeBudget([error, error, error])
    result = investigate('hi', AppConfig(), budget=budget,
        resolved_request=dict(resolved_question='hi', scope='conversational', output='other', limit=None))
    assert result['status'] == 'failed'
    assert budget.calls == 2
    assert any(step.get('status') == 'stopped_repeated_protocol_error' for step in result['trace'])


def test_count_followup_keeps_unit(evidence):
    result = evidence.execute('query', dict(programs=['A'], table='variables', limit=0))
    selected = evidence.execute('select', dict(result_id=result['result_id'], basis='collection', limit=0))
    assert selected['unit'] == 'recorded variables'


def test_json_container_recovery_does_not_invent_content():
    import json
    from cobol_rag.investigation import parse_model_json
    assert parse_model_json('{"a": ["x"\n\n') == {'a': ['x']}
    for invalid in ['{"a":"unfinished', '{"a":', '{"a":true,', '{"a":tru']:
        with pytest.raises(json.JSONDecodeError):
            parse_model_json(invalid)


def test_program_scope_cannot_be_an_unresolved_variable_filter(evidence):
    with pytest.raises(ToolError, match='Entity type mismatch'):
        evidence.execute('query', dict(programs=['A'], table='variables', where=[dict(field='name', op='eq', value='A')]))


def test_general_label_does_not_allow_unsupported_program_claim(evidence):
    from cobol_rag.investigation import answer_checks
    candidate = dict(answer='A has no files.', mode='general', status='complete', evidence_ids=[])
    assert 'corpus_entity_answer_requires_evidence' in answer_checks('What files exist?', candidate, evidence, [])


def test_exact_paragraph_search_includes_definition(evidence, monkeypatch):
    source = [dict(source_file='A.CBL', line=10, paragraph='MAIN', text='GO TO HANDLER.', division='PROCEDURE DIVISION'),
              dict(source_file='A.CBL', line=20, paragraph='HANDLER', text='HANDLER.', division='PROCEDURE DIVISION'),
              dict(source_file='A.CBL', line=21, paragraph='HANDLER', text='EXEC CICS ABEND END-EXEC.', division='PROCEDURE DIVISION')]
    monkeypatch.setattr(EvidenceTools, 'rows', lambda *args: source)
    found = evidence.execute('search', dict(programs=['A'], text='HANDLER', limit=1))
    assert found['returned'] == 1
    assert 'EXEC CICS ABEND' in found['exact_paragraph_definitions'][0]['definition']


def test_conversational_label_does_not_skip_review(evidence):
    budget = FakeBudget([
        dict(action='final', answer='Hello!', mode='conversational', status='complete', evidence_ids=[]),
        dict(passed=False, issues=['Does not answer the code question']),
        RuntimeError('offline'), RuntimeError('offline'), RuntimeError('offline'),
    ])
    result = investigate('Explain program A', AppConfig(), budget=budget)
    assert result['status'] == 'failed'


def test_copy_is_not_a_call_category(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda *args: [dict(name='X', call_type='CICSLINK', _row_id='x')])
    with pytest.raises(ToolError, match='Invalid call_type'):
        evidence.execute('query', dict(programs=['A'], table='calls', where=[dict(field='call_type', op='eq', value='COPY')]))


def test_count_unit_and_verified_exchange(evidence):
    budget = FakeBudget([
        dict(action='query', args=dict(programs=['A'], table='variables', limit=0)),
        dict(action='final', mode='technical', status='complete', answer='2', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('How many variables in A?', AppConfig(), budget=budget)
    assert result['tools'].evidence['E1']['unit'] == 'recorded variables'
    assert result['tools'].context()['last_exchange']['answer'] == '2'


def test_shared_entities_keep_both_programs(evidence):
    a = evidence.execute('query', dict(programs=['A'], table='variables'))
    b = evidence.execute('query', dict(programs=['B'], table='variables'))
    common = evidence.execute('compare', dict(left_id=a['result_id'], right_id=b['result_id'], operation='intersection'))
    assert [r['name'] for r in common['rows']] == ['V1']
    assert {r['program'] for r in common['rows'][0]['members']} == {'A', 'B'}


class FakeBudget:
    maximum = 6
    output_reserve = 0
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0
        self.deadline = time.monotonic() + 30
    def call(self, *args, **kwargs):
        self.calls += 1
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def test_optional_request_metadata_nulls_are_not_jcl_routing():
    from jsonschema import validate, ValidationError
    from cobol_rag.investigation_protocol import REQUEST, normalize_optional_nulls
    request = dict(resolved_question='Explain numeric conversion in A', output='other', limit=None,
                   jcl_scope=None, jcl_detail=None, call_relation=None, order_by=None)
    normalized = normalize_optional_nulls(request, REQUEST)
    assert normalized == dict(resolved_question=request['resolved_question'], output='other', limit=None)
    assert 'jcl_scope' in request  # Never mutate model output in place.
    validate(normalized, REQUEST)
    with pytest.raises(ValidationError):
        validate(normalize_optional_nulls({**request, 'jcl_scope': 'anything'}, REQUEST), REQUEST)
    with pytest.raises(ValidationError):
        validate(normalize_optional_nulls({**request, 'output': None}, REQUEST), REQUEST)


def test_nested_null_filter_and_empty_selection_are_not_deleted():
    from cobol_rag.investigation_protocol import TOOL_SCHEMAS, normalize_optional_nulls
    args = dict(programs=['A'], table='variables', limit=0,
                where=[dict(field='origin', op='eq', value=None), dict(field='name', op='in', value=[])])
    assert normalize_optional_nulls(args, TOOL_SCHEMAS['query']) == args
    assert normalize_optional_nulls(dict(target=None), TOOL_SCHEMAS['callers']) == dict(target=None)


def test_job_step_locator_is_not_whole_job_inventory(jcl_package):
    from cobol_rag.investigation import answer_checks
    tools = EvidenceTools(AppConfig())
    step = tools.execute('query', dict(programs=['A'], table='jcl_steps'))['rows'][0]
    candidate = dict(answer=f"Job {step['job']}, step {step['step']}.", mode='technical',
                     status='complete', evidence_ids=[step['evidence_id']])
    errors = answer_checks('Which job and step execute A?', candidate, tools, [],
                          dict(output='other', jcl_scope='job', job_inventory=False))
    assert not errors


def test_separate_inventories_do_not_require_fake_intersection(evidence):
    from cobol_rag.investigation import answer_checks
    a = evidence.execute('query', dict(programs=['A'], table='variables'))
    b = evidence.execute('query', dict(programs=['B'], table='variables'))
    candidate = dict(answer='A: V1, V2. B: V1.', mode='technical', status='complete',
        collection_output='list', evidence_ids=[a['collection_evidence_id'], b['collection_evidence_id']])
    request = dict(output='list', collection_semantics='sections')
    assert not answer_checks('List variables separately for A and B.', candidate, evidence, [], request)
    candidate['answer'] = 'A and B: V1.'
    assert any('omits returned members' in e for e in answer_checks('List variables separately.', candidate, evidence, [], request))


@pytest.mark.parametrize('operation,expected', [('intersection', ['COMMON']),
    ('difference', ['ONLY_A']), ('union', ['AB', 'BC', 'COMMON', 'ONLY_A'])])
def test_n_way_sets_preserve_every_subject_and_leaf_provenance(monkeypatch, operation, expected):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs', lambda: ('A', 'B', 'C'))
    inventories = dict(A=['COMMON', 'AB', 'ONLY_A'], B=['COMMON', 'AB', 'BC'], C=['COMMON', 'BC'])
    def rows(self, program, table):
        return [dict(name=name, target=name, program=program, _artifact='calls',
                     _row_id=f'{program}:{name}') for name in inventories[program]]
    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    tools = EvidenceTools(AppConfig())
    result = tools.execute('compare_many', dict(programs=['A', 'B', 'C'], table='calls',
        operation=operation, field='target'))
    assert [r['name'] for r in result['rows']] == expected
    common = next((r for r in result['rows'] if r['name'] == 'COMMON'), None)
    if common:
        assert {r['program'] for r in common['members']} == {'A', 'B', 'C'}
    selected = tools.execute('select', dict(result_id=result['result_id'], basis='collection'))
    assert [r['name'] for r in selected['rows']] == expected


def test_source_exposes_recorded_bounds_without_asserting_original_eof(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(program=p, source_file='A.CBL',
        line=i, text='CONTINUE.', _artifact='program.source_lines.jsonl') for i in range(1, 5)])
    result = evidence.execute('source_range', dict(program='A', start=5, end=12))
    assert result['returned'] == 0 and result['past_recorded_end']
    assert result['source_bounds']['last_recorded_line'] == 4
    assert 'not proof' in result['source_bounds']['scope']


def test_reviewer_empty_non_subject_role_is_losslessly_omitted():
    from cobol_rag.investigation import review_answer
    response = dict(passed=True, issues=[], requested_call_relation=dict(
        direction='outgoing', callers=['A'], targets=[]))
    review = review_answer(FakeBudget([response]), 'Review', {'evidence_contracts': [{'relation': {'direction': 'outgoing'}}]}, [])
    assert review['requested_call_relation'] == dict(direction='outgoing', callers=['A'])


def test_partial_synthesis_keeps_supported_facts_and_requires_review(evidence):
    from cobol_rag.investigation import synthesize_partial
    result = evidence.execute('query', dict(programs=['A'], table='variables'))
    response = dict(action='final', mode='technical', status='partial',
        answer='A records V1 and V2. Their numeric-conversion behavior remains unverified.',
        evidence_ids=[result['collection_evidence_id']])
    budget = FakeBudget([response, dict(passed=True, issues=[])])
    budget.config = AppConfig()
    trace = []
    found = synthesize_partial('Explain the variables and their conversion behavior.',
        dict(output='other', scope='corpus'), [], evidence, [], ['Exploration stopped'], budget, trace)
    assert found and found['status'] == 'partial' and budget.calls == 2
    assert trace[-1]['status'] == 'partial_synthesis_accepted'
    rejected = FakeBudget([response, dict(passed=False, issues=['This claim contradicts source'], repair='answer')])
    rejected.config = AppConfig()
    assert synthesize_partial('Explain A.', dict(output='other'), [], evidence, [], [], rejected, []) is None


def test_partial_synthesis_does_not_allow_fabricated_citations(evidence):
    from cobol_rag.investigation import synthesize_partial
    budget = FakeBudget([dict(action='final', mode='technical', status='partial',
        answer='Maybe A does everything.', evidence_ids=['E999'])])
    budget.config = AppConfig()
    assert synthesize_partial('Explain A.', dict(output='other'), [], evidence, [], [], budget, []) is None


def test_mixed_directions_are_checked_separately(evidence):
    from cobol_rag.investigation import call_review_errors, review_answer
    outgoing = evidence.execute('callees', dict(programs=['A']))
    incoming = evidence.execute('callers', dict(target='A'))
    scopes = [dict(direction='outgoing', callers=['A']), dict(direction='incoming', targets=['A'])]
    contracts = [{'relation': r['relation']} for r in (outgoing, incoming)]
    assert not call_review_errors(dict(requested_call_relations=scopes), contracts)
    assert call_review_errors(dict(requested_call_relations=scopes), contracts[:1])
    budget = FakeBudget([dict(passed=True, issues=[], requested_call_relations=scopes)])
    review = review_answer(budget, 'Review', dict(evidence_contracts=contracts,
        resolved_request=dict(call_relations=scopes)), [])
    assert review['requested_call_relations'] == scopes


def test_actual_model_boundary_normalizes_null_request_metadata(monkeypatch):
    import json
    import sys
    from cobol_rag.investigation import Budget
    from cobol_rag.investigation_protocol import REQUEST
    captured = []
    result = dict(resolved_question='Explain A', scope='corpus', output='other',
                  limit=None, jcl_scope=None, jcl_detail=None, call_relation=None)
    def build(config, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace(chat=lambda *a, **k: SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(result))))
    monkeypatch.setitem(sys.modules, 'llama_index.core.llms', SimpleNamespace(ChatMessage=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, 'cobol_rag.index', SimpleNamespace(build_llm=build))
    normalized = Budget(AppConfig()).call('Resolve', {'resolved_request': {'depth': 'detailed'}}, REQUEST)
    assert 'jcl_scope' not in normalized and normalized['limit'] is None
    assert captured[0]['max_output_tokens'] == 4096


def test_stalled_investigation_reaches_reserved_partial_synthesis(evidence):
    question = 'Explain A variables and conversion behavior.'
    candidate = dict(action='final', mode='technical', status='partial',
        answer='A records V1 and V2. Conversion behavior is not established by this evidence.',
        evidence_ids=['E1'])
    error = ToolError("Invalid decision at ['action']: 'final' was expected; received tools")
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='variables'))]),
        error, error, candidate, dict(passed=True, issues=[]),
    ])
    budget.config = AppConfig()
    budget.maximum = 8
    budget.synthesis_reserve = 2
    result = investigate(question, budget.config, budget=budget,
        resolved_request=dict(resolved_question=question, output='other', limit=None, scope='corpus'))
    assert result['status'] == 'partial' and result['tool_calls'] == 1
    assert any(step.get('status') == 'partial_synthesis_accepted' for step in result['trace'])


def test_partial_recovery_transport_failure_is_not_an_api_error(evidence):
    from cobol_rag.investigation import synthesize_partial
    budget = FakeBudget([RuntimeError('Inference server disconnected')])
    budget.config = AppConfig()
    trace = []
    assert synthesize_partial('Explain A.', dict(output='other'), [], evidence, [], [], budget, trace) is None
    assert trace[-1]['status'] == 'partial_synthesis_rejected'


def test_partial_recovery_does_not_run_after_deadline(evidence):
    from cobol_rag.investigation import synthesize_partial
    budget = FakeBudget([])
    budget.config = AppConfig()
    budget.deadline = time.monotonic() - 1
    assert synthesize_partial('Explain A.', dict(output='other'), [], evidence, [], [], budget, []) is None
    assert budget.calls == 0


def test_large_file_inventory_is_explicitly_paginated(monkeypatch):
    monkeypatch.setattr('cobol_rag.investigation_tools.artifacts.analyzed_programs',
                        lambda: ('A', 'B', 'C'))
    def rows(self, program, table):
        assert table == 'files'
        return [dict(name=f'{program}{i:02}.CBL', source_file=f'{program}{i:02}.CBL',
                     program=program, _artifact='program.source_lines.jsonl',
                     _row_id=f'{program}:{i}') for i in range(10)]
    monkeypatch.setattr(EvidenceTools, 'rows', rows)
    names = [f'{program}{i:02}.CBL' for program in 'ABC' for i in range(10)][:25]
    answer = 'Showing 25 of 30 files: ' + ', '.join(names) + '. More remain; ask for the next 25.'
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='files', args=dict(programs=['A', 'B', 'C']))]),
        dict(action='final', mode='technical', status='partial', answer=answer, evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    request = dict(resolved_question='What files are available?', output='list', scope='corpus',
                   depth='brief', limit=None, offset=0)
    result = investigate('What files are available?', AppConfig(), budget=budget,
                         resolved_request=request)
    assert result['status'] == 'partial'
    assert any(step.get('tool') == 'files' and step.get('args', {}).get('limit') == 25
               for step in result['trace'])
    assert any(step.get('review') == 'passed' for step in result['trace'])


def test_large_file_page_accepts_grouped_total_and_unique_names(evidence, monkeypatch):
    from cobol_rag.investigation import answer_checks
    names = [f'FILE{i:02}.CBL' for i in range(19)] + [f'FILE{i:02}.CBL' for i in range(6)]
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [
        dict(name=name, source_file=name, program=p, _artifact='program.source_lines.jsonl',
             _row_id=str(i)) for i, name in enumerate(names)])
    result = evidence.execute('query', dict(programs=['A'], table='files', limit=25))
    evidence.evidence[result['collection_evidence_id']]['total_matches'] = 8745
    candidate = dict(answer='Showing 25 of 8,745 program-file records (19 distinct names): '
                     + ', '.join(dict.fromkeys(names)) + '. More remain; next offset 25.',
                     mode='technical', status='partial', collection_output='list',
                     evidence_ids=[result['collection_evidence_id']])
    request = dict(output='list', limit=None, offset=0)
    assert not answer_checks('What files are available?', candidate, evidence, [], request)
    candidate['answer'] = candidate['answer'].replace('8,745', '8,000')
    assert any('partial page' in error for error in answer_checks(
        'What files are available?', candidate, evidence, [], request))


def test_comment_list_answer_repairs_without_duplicate_retrieval(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: [
        dict(name='comments', program=p, line=i, text=f'* OLD {i}',
             classification='commented_out_code', _artifact='program.comments.json', _row_id=str(i))
        for i in range(1, 4)])
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='comments',
            where=[dict(field='classification', op='eq', value='commented_out_code')]))]),
        dict(action='final', mode='technical', status='complete', answer='Line 1: `* OLD 1`',
             evidence_ids=['E1']),
        dict(action='final', mode='technical', status='complete',
             answer='Line 1: `* OLD 1`; Line 2: `* OLD 2`; Line 3: `* OLD 3`', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    request = dict(resolved_question='Show commented code in A.', output='list', scope='corpus',
                   depth='brief', limit=None, offset=0)
    result = investigate('Show commented code in A.', AppConfig(), budget=budget,
                         resolved_request=request)
    assert result['status'] == 'complete'
    assert sum(step.get('tool') == 'query' for step in result['trace']) == 1


def test_identical_rejected_answers_stop_before_call_budget(evidence, monkeypatch):
    monkeypatch.setattr(EvidenceTools, 'rows', lambda self, p, t: [
        dict(name='comments', program=p, line=i, text=f'* OLD {i}',
             classification='commented_out_code', _artifact='program.comments.json', _row_id=str(i))
        for i in range(1, 4)])
    bad = dict(action='final', mode='technical', status='complete',
               answer='Line 1: `* OLD 1`', evidence_ids=['E1'])
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='query', args=dict(programs=['A'], table='comments',
             where=[dict(field='classification', op='eq', value='commented_out_code')]))]),
        deepcopy(bad), deepcopy(bad),
    ])
    request = dict(resolved_question='Show commented code in A.', output='list', scope='corpus',
                   depth='brief', limit=None, offset=0)
    result = investigate('Show commented code in A.', AppConfig(), budget=budget,
                         resolved_request=request)
    assert result['status'] == 'failed'
    assert result['model_calls'] == 3
    assert any(step.get('status') == 'stopped_repeated_answer' for step in result['trace'])
    assert 'budget' not in result['answer']


def test_reviewer_cannot_replace_original_request(evidence):
    request = dict(resolved_question='List variables in A.', scope='corpus', output='list', limit=None)
    answer = dict(action='final', answer='V1, V2', mode='technical', status='complete',
                  evidence_ids=['E1'], collection_output='list')
    budget = FakeBudget([
        dict(action='query', args=dict(programs=['A'], table='variables')),
        deepcopy(answer),
        dict(passed=False, issues=['Reconsider request'], repair='request',
             corrected_request=dict(resolved_question='Count variables in A.', output='count', limit=None)),
        dict(action='query', args=dict(programs=['A'], table='variables', order_by='name', limit=100)),
        {**answer, 'evidence_ids': ['E4']}, dict(passed=True, issues=[]),
    ])
    budget.maximum = 8
    result = investigate('List variables in A.', AppConfig(), budget=budget, resolved_request=request)
    assert result['status'] == 'complete'
    assert any(step.get('request_preserved') for step in result['trace'])
    assert not any('corrected_request' in step for step in result['trace'])
    assert request['output'] == 'list'


def final(answer='Two programs: A and B. [E2] [E3]'):
    return dict(action='final', mode='technical', status='complete', answer=answer,
                evidence_ids=['E2', 'E3'], coverage=[dict(requirement='List programs', status='answered')])


def test_review_failure_can_be_repaired(evidence):
    budget = FakeBudget([
        dict(action='tools', requirements=['List programs'], calls=[dict(tool='inventory', args={})]),
        final(), dict(passed=False, issues=['Please clarify scope']),
        dict(action='tools', calls=[dict(tool='inventory', args={'limit': 100})]),
        final('The analyzed programs are A and B. [E2] [E3]'), dict(passed=True, issues=[]),
    ])
    result = investigate('List the programs.', AppConfig(), budget=budget)
    assert result['status'] == 'complete' and budget.calls == 6


def test_followup_context_is_frozen_during_new_tool_queries(evidence):
    previous = evidence.execute('query', {'programs': ['A'], 'table': 'variables'})
    evidence.memory['last_exchange'] = {'question': 'List variables', 'answer': 'V1, V2', 'result_id': previous['result_id']}
    contexts = []
    class CapturingBudget(FakeBudget):
        def call(self, instructions, payload, *args, **kwargs):
            contexts.append(deepcopy(payload['conversation']))
            return super().call(instructions, payload, *args, **kwargs)
    budget = CapturingBudget([
        dict(action='tools', requirements=['List programs'], calls=[dict(tool='inventory', args={})]),
        final(), dict(passed=True, issues=[]),
    ])
    result = investigate('List programs', AppConfig(), state=SimpleNamespace(investigation_memory=evidence.memory), budget=budget)
    assert result['status'] == 'complete'
    assert all(c['last_result_id'] == previous['result_id'] for c in contexts)
    assert contexts[0] == contexts[-1]


def test_memory_keeps_refined_filters_but_removes_old_citations(evidence):
    first = evidence.execute('query', {'programs': ['A'], 'table': 'variables'})
    predicate = dict(field='controls_flow', op='eq', value=True)
    evidence.execute('select', dict(result_id=first['result_id'], basis='collection', where=[predicate]))
    evidence.memory['last_exchange'] = {'answer': 'V1 [E1, E2-E19] [Source 1]'}
    context = evidence.context()
    assert context['active_subject']['filters'] == [predicate]
    assert context['active_subject']['unit'] == 'recorded variables'
    assert context['last_exchange']['answer'].strip() == 'V1'


def test_new_turn_does_not_automatically_promote_memory_to_evidence(evidence):
    evidence.execute('query', {'programs': ['A'], 'table': 'variables'})
    class ContextOnlyBudget(FakeBudget):
        def call(self, instructions, payload, *args, **kwargs):
            if self.calls == 0:
                assert payload['observations'] == []
                assert payload['conversation']['last_result_id']
            return super().call(instructions, payload, *args, **kwargs)
    budget = ContextOnlyBudget([
        dict(action='tools', calls=[dict(tool='inventory', args={})]),
        final(), dict(passed=True, issues=[]),
    ])
    result = investigate('List programs', AppConfig(), state=SimpleNamespace(investigation_memory=evidence.memory), budget=budget)
    assert result['status'] == 'complete'
    assert not any(t.get('tool') == 'memory_recall' for t in result['trace'])


def test_unresolved_request_labels_but_preserves_previous_context(evidence):
    evidence.execute('query', {'programs': ['A'], 'table': 'variables'})
    evidence.memory['unresolved_turn'] = {'question': 'Show lines 10 to 20 in A'}
    before = deepcopy(evidence.memory)
    context = evidence.context()
    assert context['unresolved_turn']['question'] == 'Show lines 10 to 20 in A'
    assert context['last_result_id']
    assert 'unresolved' in context['focus_status']
    assert context['active_subject']['entity_collection'] == 'variables'
    assert evidence.memory == before


def test_memory_recall_revalidates_without_mutating_collection(evidence):
    first = evidence.execute('query', {'programs': ['A'], 'table': 'variables', 'limit': 0})
    before = deepcopy(evidence.memory)
    recalled = evidence.recall_active()
    assert recalled['total_matches'] == 2 and recalled['returned'] == 2
    assert recalled['collection_evidence_id'] in evidence.evidence
    assert evidence.memory == before
    count_only = evidence.recall_active(limit=1)
    assert count_only['total_matches'] == 2 and count_only['rows'] == []
    assert not count_only['complete']
    evidence.memory['collections'][first['result_id']]['fingerprint'] = 'stale'
    with pytest.raises(ToolError, match='Corpus changed'):
        evidence.recall_active()


def test_memory_cursor_records_actual_page_and_filtered_scope(evidence, monkeypatch):
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(name=f'V{i:02}', program=p,
        controls_flow=i % 2 == 0, _row_id=str(i), _artifact='variables') for i in range(40)])
    full = evidence.execute('query', dict(programs=['A'], table='variables'))
    first = evidence.execute('select', dict(result_id=full['result_id'], basis='collection',
        where=[dict(field='controls_flow', op='eq', value=True)], order_by='name', offset=0, limit=5))
    focus = evidence.context()['focus']
    assert focus['subject']['programs'] == ['A']
    assert focus['subject']['filters'] == [dict(field='controls_flow', op='eq', value=True)]
    assert focus['result']['displayed_page'] == dict(offset=0, limit=5, returned=5, order_by='name', next_offset=5)
    second = evidence.execute('select', dict(result_id=first['result_id'], basis='collection', offset=5, limit=5))
    assert [r['name'] for r in second['rows']] == ['V10', 'V12', 'V14', 'V16', 'V18']
    assert evidence.context()['focus']['result']['displayed_page']['next_offset'] == 10
    assert evidence.context()['focus']['result']['total'] == 20


def test_unresolved_focus_blocks_silent_previous_topic_fallback(evidence):
    from cobol_rag.investigation import resolve_request
    evidence.execute('query', dict(programs=['A'], table='variables'))
    evidence.memory['last_exchange'] = dict(question='List A variables', status='partial',
                                          coverage=[dict(requirement='Explain origins', status='unavailable')])
    evidence.memory['unresolved_turn'] = dict(question='Explain B', status='unresolved')
    captured = []
    class Resolver:
        def call(self, instructions, payload, *args, **kwargs):
            captured.append(payload)
            return dict(resolved_question='More about B', output='other', limit=None)
    resolve_request('More details', '', evidence.memory, Resolver())
    focus = captured[0]['conversation_focus']
    assert focus['status'] == 'unresolved' and focus['current_request']['question'] == 'Explain B'
    assert focus['previous_verified_context']['status'] == 'partial'
    assert captured[0]['previous_verified_query'] is None
    assert 'last_successful_exchange' not in captured[0]


def test_comparison_focus_keeps_both_programs_and_input_filters(evidence):
    from cobol_rag.conversation_memory import reference_context
    left = evidence.execute('query', dict(programs=['A'], table='variables',
        where=[dict(field='controls_flow', op='eq', value=True)]))
    right = evidence.execute('query', dict(programs=['B'], table='variables'))
    evidence.execute('compare', dict(left_id=left['result_id'], right_id=right['result_id'], operation='intersection'))
    subject = reference_context(evidence.memory)['subject']
    assert subject['programs'] == ['A', 'B']
    assert subject['operation'] == 'intersection'
    assert subject['inputs'][0]['filters'] == [dict(field='controls_flow', op='eq', value=True)]


def test_review_protocol_repair_does_not_rewrite_answer(evidence):
    budget = FakeBudget([
        dict(action='tools', calls=[dict(tool='callees', args={'programs': ['A']})]),
        dict(action='final', mode='technical', status='complete',
             answer='A calls B. [E2]', evidence_ids=['E2']),
        dict(passed=True, issues=[]),
        dict(passed=True, issues=[], requested_call_relation={'callers': ['A'], 'direction': 'outgoing'}),
    ])
    result = investigate('Which programs does A call?', AppConfig(), budget=budget)
    assert result['status'] == 'complete' and budget.calls == 4, result['trace']
    assert [step['action'] for step in result['trace'] if 'action' in step] == ['tools', 'final']
    assert any(step.get('review_protocol_errors') for step in result['trace'])


@pytest.mark.parametrize('bad', [dict(passed=True, issues=[]), {'passed': 'true', 'issues': []}, []])
def test_invalid_review_stops_after_one_protocol_repair(bad):
    from cobol_rag.investigation import review_answer, ReviewProtocolError
    budget = FakeBudget([bad, bad])
    with pytest.raises(ReviewProtocolError, match='review_protocol_invalid'):
        review_answer(budget, 'Review', {'evidence_contracts': [{'relation': {'caller_scope': ['A']}}]}, [])
    assert budget.calls == 2


def test_null_relationship_is_valid_only_without_call_evidence():
    from cobol_rag.investigation import review_answer, ReviewProtocolError
    response = dict(passed=True, issues=[], requested_call_relation=None)
    budget = FakeBudget([response])
    assert review_answer(budget, 'Review', {'evidence_contracts': []}, [])['passed']
    assert budget.calls == 1
    with pytest.raises(ReviewProtocolError):
        review_answer(FakeBudget([response, response]), 'Review',
                      {'evidence_contracts': [{'relation': {'caller_scope': ['A']}}]}, [])


def test_repaired_review_still_rejects_reversed_direction(evidence):
    from cobol_rag.investigation import review_answer, call_review_errors
    found = evidence.execute('callers', {'target': 'A'})
    contracts = [{'evidence_id': found['collection_evidence_id'], 'relation': found['relation']}]
    budget = FakeBudget([dict(passed=True, issues=[]), dict(passed=True, issues=[],
        requested_call_relation={'callers': ['A'], 'direction': 'outgoing'})])
    review = review_answer(budget, 'Review', {'evidence_contracts': contracts}, [])
    assert call_review_errors(review, contracts)[0].startswith('call_direction_mismatch')


def test_review_requires_evidence_for_each_call_subject(evidence):
    from cobol_rag.investigation import call_review_errors
    contracts = [{'evidence_id': 'E1', 'relation': evidence.execute('callees', {'programs': ['A']})['relation']}]
    review = dict(requested_call_relation={'subjects': ['A', 'B'], 'direction': 'outgoing'})
    assert call_review_errors(review, contracts)
    contracts.append({'evidence_id': 'E2', 'relation': evidence.execute('callees', {'programs': ['B']})['relation']})
    assert call_review_errors(review, contracts) == []


def test_incoming_review_repairs_conflicting_target_field(evidence):
    from cobol_rag.investigation import review_answer, call_review_errors
    contracts = [{'evidence_id': 'E1', 'relation': evidence.execute('callers', {'target': 'A'})['relation']}]
    budget = FakeBudget([
        dict(passed=True, issues=[], requested_call_relation={'subjects': ['B'], 'direction': 'incoming', 'target': 'A'}),
        dict(passed=True, issues=[], requested_call_relation={'targets': ['A'], 'direction': 'incoming'}),
    ])
    review = review_answer(budget, 'Review', {'evidence_contracts': contracts}, [])
    assert budget.calls == 2 and call_review_errors(review, contracts) == []


def test_supplemental_review_roles_do_not_create_false_rejection(evidence):
    from cobol_rag.investigation import review_answer, call_review_errors
    review = dict(passed=True, issues=[], requested_call_relation={
        'direction': 'outgoing', 'callers': ['A'], 'targets': ['B']})
    contracts = [{'evidence_id': 'E1', 'relation': evidence.execute('callees', {'programs': ['A']})['relation']}]
    for scope in [contracts, []]:
        budget = FakeBudget([review])
        checked = review_answer(budget, 'Review', {'evidence_contracts': scope}, [])
        assert budget.calls == 1 and call_review_errors(checked, scope) == []


def test_review_exception_cannot_accept_unreviewed_answer(evidence):
    budget = FakeBudget([
        dict(action='tools', requirements=['List programs'], calls=[dict(tool='inventory', args={})]),
        final(), RuntimeError('review unavailable'), RuntimeError('offline'), RuntimeError('offline'),
    ])
    result = investigate('List the programs.', AppConfig(), budget=budget)
    assert result['status'] == 'failed'


def test_disabled_by_default():
    assert not AppConfig().investigation.enabled


def test_large_rows_preserve_count_and_collection_evidence():
    result = dict(result_id='R1', total_matches=105, collection_evidence_id='E1',
                  rows=[dict(evidence_id='E2', name='V', details='x' * 12000)])
    view = tool_view(result)
    assert view['total_matches'] == 105
    assert view['collection_evidence_id'] == 'E1'
    assert view['result_id'] == 'R1'


def test_flat_tool_envelope_preserves_filters(evidence):
    args = dict(programs=['A'], table='calls', where=[dict(field='target', op='eq', value='B')])
    result = normalize_decision(dict(action='query', args=args), evidence)
    assert result['calls'] == [dict(tool='query', args=args)]


def test_single_program_representation_is_normalized_without_scope_change(evidence):
    result = normalize_decision(dict(action='query', args=dict(programs='A', table='variables')), evidence)
    assert result['calls'][0]['args']['programs'] == ['A']
    result = normalize_decision(dict(action='tools', calls=dict(tool='source', args=dict(program='A', spans=[[1,2]]))), evidence)
    assert result['calls'][0]['args']['program'] == 'A'


def test_active_subject_is_not_the_corpus_roster(evidence):
    evidence.execute('query', dict(programs=['A'], table='variables', limit=0))
    context = evidence.context()
    assert context['active_subject']['programs'] == ['A']
    assert context['active_subject']['entity_collection'] == 'variables'
    assert 'programs' not in context


def test_filter_shorthand_preserves_meaning(evidence):
    result = normalize_decision(dict(action='query', args=dict(programs='A', table='variables', where={'controls_flow': True})), evidence)
    assert result['calls'][0]['args']['where'] == [dict(field='controls_flow', op='eq', value=True)]


def test_result_bundle_supports_returned_members_but_count_only_does_not(evidence):
    from cobol_rag.investigation import answer_checks
    result = evidence.execute('query', dict(programs=['A'], table='variables'))
    bundle = evidence.evidence[result['collection_evidence_id']]
    assert [r['name'] for r in bundle['member_rows']] == ['V1', 'V2']
    assert bundle['programs'] == ['A']
    candidate = dict(answer='V1 and V2', mode='technical', status='complete', evidence_ids=[result['collection_evidence_id']])
    assert answer_checks('List the variables.', candidate, evidence, []) == []
    count = evidence.execute('query', dict(programs=['A'], table='variables', limit=0))
    candidate['evidence_ids'] = [count['collection_evidence_id']]
    assert any('counts only' in r for r in answer_checks('List the variables.', candidate, evidence, []))


def test_list_preview_does_not_silently_stop_at_five_rows():
    result = dict(rows=[dict(evidence_id=f'E{i}', name=f'V{i}') for i in range(33)])
    assert len(tool_view(result)['rows']) == 33
    result['collection_evidence_id'] = 'Ecollection'
    assert tool_view(result)['returned_member_names'] == [f'V{i}' for i in range(33)]


def test_declared_list_must_cover_returned_members(evidence):
    from cobol_rag.investigation import answer_checks
    result = evidence.execute('query', dict(programs=['A'], table='variables'))
    candidate = dict(answer='V1', mode='technical', status='complete', collection_output='list',
                     evidence_ids=[result['collection_evidence_id']])
    assert any('V2' in reason for reason in answer_checks('List variables.', candidate, evidence, []))
    candidate['answer'] = 'V1, V2.'
    assert answer_checks('List variables.', candidate, evidence, []) == []


def test_wrong_entity_type_reports_known_alternative(evidence, monkeypatch):
    original = evidence.rows
    monkeypatch.setattr(evidence, 'rows', lambda p, t: [dict(name='HANDLER')] if t == 'paragraphs' else original(p, t))
    with pytest.raises(ToolError, match='paragraphs'):
        evidence.execute('query', dict(programs=['A'], table='variables',
            where=[dict(field='name', op='eq', value='HANDLER')]))


def test_table_tool_alias_preserves_scope(evidence):
    result = normalize_decision(dict(action='tools', calls=[dict(tool='variables', args=dict(programs=['B']))]), evidence)
    assert result['calls'] == [dict(tool='query', args=dict(programs=['B'], table='variables'))]


def test_cited_count_retains_result_handle_without_model_repeating_it(evidence):
    budget = FakeBudget([
        dict(action='query', args=dict(programs=['A'], table='variables', limit=0)),
        dict(action='final', mode='technical', status='complete', answer='2', evidence_ids=['E1']),
        dict(passed=True, issues=[]),
    ])
    result = investigate('How many variables are recorded in A?', AppConfig(), budget=budget)
    assert result['status'] == 'complete'
    rid = result['result_id']
    assert result['tools'].memory['last_result_id'] == rid
    assert result['tools'].memory['collections'][rid]['displayed_ids'] == []


def test_repeated_successful_count_reuses_evidence(evidence):
    call = dict(action='query', args=dict(programs=['A'], table='variables', limit=0))
    budget = FakeBudget([deepcopy(call), deepcopy(call),
        dict(action='final', mode='technical', status='complete', answer='2', evidence_ids=['E1']),
        dict(passed=True, issues=[])])
    result = investigate('How many variables are recorded in A?', AppConfig(), budget=budget)
    assert result['status'] == 'complete'
    count = evidence.execute('query', dict(programs=['A'], table='variables', limit=0))
    assert 'total_matches is the answer count' in tool_view(count)['count_instruction']
