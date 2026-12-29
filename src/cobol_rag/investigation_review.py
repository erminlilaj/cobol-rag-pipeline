"""Independent semantic review and bounded repairs of the review protocol."""
from copy import deepcopy
import re
import time

from cobol_rag.investigation_protocol import REQUEST, drop_unknown_fields, normalize_optional_nulls
from cobol_rag.investigation_tools import ToolError, digest


class ReviewProtocolError(ToolError):
    """The review itself is invalid; rewriting the answer cannot repair it."""


def question_named_endpoints(payload):
    """Executed call endpoints that the user's own question names, by direction.

    incoming: target filters of the executed relations; outgoing: their callers.
    Only names that appear as words in the original or resolved question count.
    """
    text = ' '.join(str(part) for part in (payload.get('original_question'), payload.get('question'),
                                           (payload.get('resolved_request') or {}).get('resolved_question')) if part)
    words = set(re.findall(r'[A-Z0-9][A-Z0-9_$#@-]*', text.upper()))
    named = {'incoming': set(), 'outgoing': set()}

    def visit(relation):
        if not isinstance(relation, dict):
            return
        for child in relation.get('inputs') or []:
            visit(child)
        for predicate in relation.get('target_filters') or []:
            if isinstance(predicate, dict) and predicate.get('op') in {'eq', 'in'}:
                values = predicate.get('value') if isinstance(predicate.get('value'), list) else [predicate.get('value')]
                named['incoming'].update(str(v).upper() for v in values if str(v).upper() in words)
        scope = relation.get('caller_scope')
        # A whole-corpus scope (callers of X) names no particular caller.
        if isinstance(scope, list) and len(scope) <= 32:
            named['outgoing'].update(str(p).upper() for p in scope if str(p).upper() in words)

    for contract in payload.get('evidence_contracts') or []:
        if isinstance(contract, dict):
            visit(contract.get('relation'))
    return named


def anchor_reviewed_relation(relation, named):
    """Repair a reviewer relation whose subjects the question never names.

    On 4 Dec "Which programs call <program>?" was reviewed as incoming with targets
    set to the three callers found, so the direction check rejected a correct,
    approved answer. When none of the reviewer's subjects is named in the
    question but exactly one executed endpoint of that direction is, use it.
    Returns (relation, replaced_subjects or None).
    """
    if not isinstance(relation, dict):
        return relation, None
    direction = relation.get('direction')
    role = {'incoming': 'targets', 'outgoing': 'callers'}.get(direction)
    subjects = relation.get(role) if role else None
    expected = named.get(direction, set()) if role else set()
    if not isinstance(subjects, list) or not subjects or len(expected) != 1:
        return relation, None
    if {str(s).upper() for s in subjects} & expected:
        return relation, None
    anchored = {**relation, role: sorted(expected)}
    other = 'callers' if role == 'targets' else 'targets'
    if isinstance(anchored.get(other), list):
        kept = [name for name in anchored[other] if str(name).upper() not in expected]
        if kept:
            anchored[other] = kept
        else:
            anchored.pop(other)
    return anchored, subjects


def review_answer(budget, instructions, payload, trace):
    """Validate the review envelope and repair it once within the same budget."""
    from jsonschema import Draft202012Validator
    properties = {
        'passed': {'type': 'boolean'},
        'issues': {'type': 'array', 'items': {'type': 'string'}},
        'repair': {'enum': ['answer', 'evidence', 'request']},
        'corrected_request': REQUEST,
        # Descriptions may mention call roles without executing a relationship
        # query. Optional reviewer metadata must not create a new obligation.
        'requested_call_relation': {'type': ['object', 'null']},
    }
    required = ['passed', 'issues']
    semantic_checks = list((payload.get('resolved_request') or {}).get('analysis_checks', []))
    paths = payload.get('assignment_paths') or []
    if paths and 'condition_scope' not in semantic_checks:
        semantic_checks.append('condition_scope')
    if semantic_checks:
        properties['source_claim_checks'] = {'type': 'array', 'minItems': 1, 'maxItems': 20,
            'items': {'type': 'object', 'required': ['check', 'claim', 'supported', 'reason'],
                      'properties': {'claim': {'type': 'string', 'minLength': 1,
                                               'description': 'The claim in at most 15 words.'},
                                     'check': {'enum': semantic_checks},
                                     'supported': {'type': 'boolean'},
                                     'reason': {'type': 'string', 'minLength': 1,
                                                'description': 'Why, in at most 15 words; cite line or evidence ID.'}},
                      'additionalProperties': False}}
        if paths:
            properties['source_claim_checks']['items']['properties']['condition_id'] = {
                'enum': sorted({path['condition_id'] for path in paths})}
        required.append('source_claim_checks')
    request_metadata = payload.get('resolved_request') or {}
    if (request_metadata.get('output') == 'list' and not request_metadata.get('collection_semantics')
            and len(payload.get('verified_collections', [])) > 1):
        properties['requested_collection_semantics'] = {'enum': ['inventory', 'set_comparison', 'sections', 'narrative']}
        required.append('requested_collection_semantics')
    if any(c.get('relation') for c in payload['evidence_contracts']):
        properties['requested_call_relation'] = {
            'type': 'object', 'required': ['direction'],
            'properties': {
                'callers': {'type': 'array', 'minItems': 1, 'uniqueItems': True,
                             'description': 'For outgoing questions, the programs making calls. One identifier per item.',
                             'items': {'type': 'string', 'minLength': 1, 'pattern': r'\S'}},
                'targets': {'type': 'array', 'minItems': 1, 'uniqueItems': True,
                             'description': 'For incoming questions, the called programs whose callers the question asks to find. Not the programs being searched.',
                             'items': {'type': 'string', 'minLength': 1, 'pattern': r'\S'}},
                'direction': {'enum': ['incoming', 'outgoing', 'not_requested']},
                'reason': {'type': 'string', 'minLength': 1},
                'target': {'type': 'string'},
            },
            'additionalProperties': False,
            'allOf': [{'if': {'properties': {'direction': {'const': 'incoming'}}},
                       'then': {'required': ['targets'], 'not': {'required': ['target']}}},
                      {'if': {'properties': {'direction': {'const': 'outgoing'}}},
                       'then': {'required': ['callers']}},
                      {'if': {'properties': {'direction': {'const': 'not_requested'}}},
                       'then': {'required': ['reason']}}],
        }
        properties['requested_call_relations'] = {'type': 'array',
            'items': properties['requested_call_relation'], 'minItems': 1}
        required.append('requested_call_relation')
        if (payload.get('resolved_request') or {}).get('call_relations'):
            properties['requested_call_relations'] = {'type': 'array',
                'items': properties['requested_call_relation'], 'minItems': 1}
            required.remove('requested_call_relation')
            required.append('requested_call_relations')
    contract = {'type': 'object', 'properties': properties, 'required': required,
                'additionalProperties': False}
    if (any(c.get('relation') for c in payload['evidence_contracts'])
            and not request_metadata.get('call_relation') and not request_metadata.get('call_relations')):
        # A call-site/interface explanation can naturally have one or several
        # independently interpreted dimensions. Both forms remain fully typed.
        required.remove('requested_call_relation')
        contract['anyOf'] = [{'required': ['requested_call_relation']},
                             {'required': ['requested_call_relations']}]
    validator = Draft202012Validator(contract)
    # A rejected draft can be repaired from concrete issues alone. Approval
    # still requires all typed relationship, scope and source checks.
    rejection_validator = Draft202012Validator({
        'type': 'object', 'properties': properties, 'required': ['passed', 'issues'],
        'additionalProperties': False})
    named_endpoints = question_named_endpoints(payload)
    # Keep exact executor contracts for local checks, but do not send thousands
    # of identical corpus-scope names in every reviewer envelope.
    payload = bounded_review_payload(payload)
    request = {**payload, 'response_schema': contract}
    empty_relations = [c for c in payload.get('verified_collections', [])
                       if c.get('total_matches') == 0 and c.get('relation')]
    if empty_relations:
        request['empty_relation_proof'] = {
            'collections': empty_relations,
            'establishes': 'No matching edges in these exact scopes. Every projection of these edges (including parameters, COMMAREA, lengths and locations) is empty. Those attributes are not missing evidence: there are no matching calls to attach them to.',
            'does_not_establish': 'Absence outside the searched scope, or absence of calls in the reverse direction.'}
    # The reviewer wrote about 1,400 tokens per review on 14 Dec (about 26 s at the Mac
    # mini's 53 tokens/s). Short fields keep the verdict and lose nothing it is checked on.
    # Limits are guidance only: a longer review is still valid and never re-requested.
    # 14 Dec: telling the reviewer about source_claim_checks when its schema had no such
    # field made it list every claim, supported ones included, under issues, so a correct
    # summary failed five reviews. issues holds problems only.
    instructions += ('\nBe brief: the review feeds automatic checks and answer repair. issues lists only '
                     'problems that make the answer wrong, unsupported or incomplete, each one sentence of at '
                     'most 25 words; never list supported or correct claims there. With no problems, return '
                     'passed=true and issues=[]. Do not restate the answer, the question or the evidence.')
    if semantic_checks:
        instructions += ('\nIn source_claim_checks give one entry per distinct material claim (at most 8), '
                         'with claim and reason of at most 15 words each.')
    instructions += '\nReturn every required response_schema field. The schema describes your REVIEW, not an answer or tool decision. On rejection identify repair=answer (facts already available), evidence (missing/wrong evidence), or request (wrong resolved intent). For request repair provide corrected_request preserving the original user meaning. Independently map the original request onto caller -> target: outgoing requires callers, incoming requires targets. The optional target field is for outgoing restrictions only; omit it for incoming.'
    if paths:
        instructions += ('\nFor each assignment_paths condition_id, return a condition_scope check '
                         'with the matching condition_id field. Check whether the candidate preserves that bypass, the affected writes '
                         'and any later overwrite. Reject unqualified claims that the skipped writes always '
                         'apply. Source order alone cannot establish that the later write executes.')
    if payload.get('cited_source_context', {}).get('rows'):
        instructions += ('\ncited_source_context holds the registered source lines around each cited line, '
                         'with their evidence IDs. Use it with source_context to check enclosing conditions '
                         'and effects of cited statements.')
    instructions += ('\nAn exact empty JCL dataset/unknowns query supports no matching '
                     'assignments within that scope; do not require DD details of nonexistent '
                     'steps. Check jcl_coverage to distinguish no linked steps from linked steps '
                     'with no matching assignments. Neither proves a program never runs in JCL. '
                     'A CALL USING parameter is not a CICS COMMAREA when call_type=CALL '
                     'and commarea is null. For SYSOUT report the sysout field value, not '
                     'the DD identifier. For lineage preserve branch-dependent assignments. '
                     'A paragraph following an EXIT label does not prove normal continuation '
                     'of a PERFORM THRU; require evidence about the actual caller and range. '
                     'Known JCL jobs are library coverage; only matching jobs or linked steps are associated with a program. '
                     'An EXEC CICS LINK PROGRAM operand is the callee; the containing paragraph is the call site. '
                     'A jump can skip statements in its origin paragraph even when its destination checks '
                     'the same variable again. Review the skipped statements and destination behavior separately.')
    if semantic_checks:
        instructions += ('\nPerform the requested analysis_checks explicitly. Return source_claim_checks for '
                         'the material claims, not just a generic approval. Compare condition polarity and '
                         'controlled statements against source_context; preserve the exact focal variable and '
                         'destination. For storage effects, exact group-name accesses do not cover child fields, '
                         'aliases or writes by a by-reference callee. Missing JCL links do not negate file I/O '
                         'evidence of batch-style processing. A partial disclaimer cannot excuse a contradicted '
                         'categorical claim. Set supported=false for any such claim and reject the answer.')
    if 'requested_collection_semantics' in required:
        instructions += ('\nResolve requested_collection_semantics from the ORIGINAL question: narrative uses '
                         'several observations to explain behavior; set_comparison requires a computed shared, '
                         'exclusive or union set; inventory enumerates members; sections contains separate lists.')
    if (payload.get('resolved_request') or {}).get('call_relations'):
        instructions += ('\nFor this multi-relationship request return requested_call_relations, '
                         'one typed entry per original relationship dimension. Preserve both incoming '
                         'and outgoing scopes; do not call them incidental to bypass direction checks.')
    for attempt in range(2):
        review_started = time.monotonic()
        missing = []
        unchecked = []
        try:
            scoped_instructions = instructions
            if payload.get('paragraph_flow'):
                scoped_instructions += (
                    '\nFor paragraph entry-condition questions, a recorded incoming edge whose to '
                    'equals the exact requested paragraph supports its recorded branch condition. '
                    'Accept a source-level explanation of that condition without requiring runtime '
                    'reachability or proof that it is the only possible entry, unless the original '
                    'question explicitly requests those guarantees. Complete edge inventory means '
                    'complete within the analyzed static graph, not all possible executions. '
                    'Source evidence showing the full IF condition and its controlled GO TO '
                    'the requested paragraph also establishes that entry condition; a separate '
                    'graph citation is not mandatory. Evaluate these source rows together, '
                    'not the GO TO line in isolation. The controlling condition may be in the '
                    'predecessor paragraph, not the destination body. Agreeing source and '
                    'incoming-edge evidence are complementary, not a reason for rejection. '
                    'Do not replace the requested destination with a similarly named child paragraph. '
                    'Still reject unsupported claims of guaranteed execution or exclusive entry, '
                    'and truncated compound conditions. If only wording overstates the evidence, '
                    'use repair=answer rather than demanding the same evidence again.')
            review = budget.call(scoped_instructions, request, reserve=budget.output_reserve, phase='review')
            if isinstance(review, dict):
                # Lossless envelope normalization; never change the review verdict.
                repair = review.get('repair')
                if isinstance(repair, dict) and set(repair) <= {'corrected_request', 'evidence'} and isinstance(repair.get('evidence'), str):
                    repair = {**repair, 'repair_type': 'evidence'}
                    reason = repair.pop('evidence')
                    if isinstance(review.get('issues'), list) and reason not in review['issues']:
                        review = {**review, 'issues': [*review['issues'], reason]}
                if isinstance(repair, dict) and set(repair) <= {'repair_type', 'corrected_request'}:
                    kind = repair.get('repair_type')
                    patch = repair.get('corrected_request')
                    if kind in {'answer', 'evidence', 'request'} and (
                            patch is None or 'corrected_request' not in review or review['corrected_request'] == patch):
                        review = {**review, 'repair': kind}
                        if patch is not None:
                            review['corrected_request'] = patch
                review = {k: v for k, v in review.items()
                          if not (v is None and k in {'repair', 'corrected_request'})}
                review = normalize_optional_nulls(review, contract)
                relation = review.get('requested_call_relation')
                if isinstance(relation, dict):
                    # Only empty optional NON-subject roles are no restriction.
                    # Required outgoing callers/incoming targets still fail.
                    subject = {'outgoing': 'callers', 'incoming': 'targets'}.get(relation.get('direction'))
                    for role in ('callers', 'targets'):
                        if role != subject and relation.get(role) == []:
                            relation.pop(role)
                if isinstance(review.get('corrected_request'), dict):
                    # Reviewers may return a request patch, not repeat unchanged fields.
                    review['corrected_request'] = {**(payload.get('resolved_request') or {}), **review['corrected_request']}
                relation = review.get('requested_call_relation')
                if isinstance(relation, dict):
                    relation = {k: v for k, v in relation.items() if v is not None}
                    if relation.get('direction') == 'incoming' and relation.get('targets') == [relation.get('target')]:
                        relation.pop('target')  # Redundant equivalent alias, not a direction change.
                    review['requested_call_relation'] = relation
                for relation in review.get('requested_call_relations', []):
                    if not isinstance(relation, dict):
                        continue  # Leave malformed items to schema validation.
                    subject = {'incoming': 'targets', 'outgoing': 'callers'}.get(relation.get('direction'))
                    for role in ('callers', 'targets'):
                        if role != subject and relation.get(role) == []:
                            relation.pop(role)
            if isinstance(review, dict):
                review, dropped_fields = drop_unknown_fields(review, contract)
                if dropped_fields:
                    trace.append({'reviewer_unknown_fields_dropped': dropped_fields})
            rejection = (isinstance(review, dict) and review.get('passed') is False
                         and isinstance(review.get('issues'), list) and any(
                             isinstance(i, str) and i.strip() for i in review['issues']))
            if semantic_checks and rejection and not review.get('source_claim_checks'):
                # 16 Dec: rejections without (or with empty) claim checks were
                # discarded as protocol errors, killing the repair. A rejection
                # with stated issues is a complete verdict; only approval needs
                # the per-claim checks.
                review = {k: v for k, v in review.items() if k != 'source_claim_checks'}
                trace.append({'reviewer_rejection_without_claim_checks': True})
            checks = review.get('source_claim_checks') if isinstance(review, dict) else None
            if semantic_checks and isinstance(checks, list):
                # A check category nobody requested made the whole review invalid
                # (4 Dec: storage_effects beside condition_scope cost a 120 s
                # re-review and the deadline). Drop the category, never the
                # verdict: an unsupported claim still rejects the answer.
                extra = [c for c in checks if isinstance(c, dict) and c.get('check') not in semantic_checks]
                if extra:
                    review = {**review, 'source_claim_checks': [c for c in checks if not any(c is e for e in extra)]}
                    unsupported = [str(c.get('reason') or c.get('claim') or 'Unsupported claim.')
                                   for c in extra if c.get('supported') is False]
                    if unsupported and isinstance(review.get('issues'), list):
                        review = {**review, 'passed': False, 'issues': [*review['issues'], *unsupported]}
                        review.setdefault('repair', 'answer')
                    trace.append({'reviewer_extra_checks_dropped': sorted({str(c.get('check')) for c in extra}),
                                  'unsupported_kept_as_issues': len(unsupported)})
            errors = [e.message for e in (rejection_validator if rejection else validator).iter_errors(review)]
            if not errors and any(not check['supported'] for check in review.get('source_claim_checks', [])):
                review = {**review, 'passed': False, 'repair': 'answer',
                          'issues': [*review['issues'], *[check['reason'] for check in review['source_claim_checks']
                                                        if not check['supported']]]}
            if not errors and semantic_checks and review['passed']:
                checks = review['source_claim_checks']
                covered = {check['check'] for check in checks}
                checked = {check.get('condition_id') for check in checks if check['check'] == 'condition_scope'}
                unchecked = [path for path in paths if path['condition_id'] not in checked]
                missing = [check for check in semantic_checks if check not in covered]
                if unchecked and 'condition_scope' not in missing:
                    missing.append('condition_scope')
                if missing:
                    errors.append('Missing reviewer source checks: ' + ', '.join(missing) + '.')
        except (ValueError, TypeError) as exc:
            review, errors = None, [str(exc)]
        trace.append({'review_response': review, 'review_protocol_errors': errors,
                      'duration_ms': round((time.monotonic() - review_started) * 1000, 2)})
        if not errors and not (attempt == 0 and empty_relations and review.get('passed') is False):
            anchored, replaced = anchor_reviewed_relation(review.get('requested_call_relation'), named_endpoints)
            if replaced is not None:
                trace.append({'reviewer_relation_anchored': {'direction': anchored.get('direction'),
                                                             'reviewer_subjects': replaced}})
                review = {**review, 'requested_call_relation': anchored}
            return review
        if not errors:
            request = {**request, 'previous_review': review,
                'instruction': 'Recheck the rejection against empty_relation_proof. An empty relation also establishes empty parameters and other projected attributes within its scope. Judge the candidate against that proof and original direction. Do not invent a requirement to retrieve attributes of nonexistent edges. Return an independent review; reject any actual unsupported claim.'}
            instructions = ('Independently review the candidate against the original question and executor evidence. '
                'Return the required review JSON only. An empty scoped relation proves there are no matching '
                'callers AND no parameters on matching calls. This is not missing parameter evidence. '
                'Check the candidate preserves scope and direction and makes no additional unsupported claims. '
                'Do not assume the previous rejection is correct. Incoming requires targets; outgoing requires callers.')
            continue
        if attempt or budget.calls >= budget.maximum - budget.output_reserve or time.monotonic() >= budget.deadline:
            raise ReviewProtocolError('review_protocol_invalid: ' + '; '.join(errors))
        if missing and review['passed'] and not review['issues'] and all(
                check['supported'] for check in review['source_claim_checks']):
            # The first review's typed findings and verdict remain intact. Ask
            # for only the absent dimensions; do not repeat the full review.
            item = deepcopy(properties['source_claim_checks']['items'])
            item['properties']['check']['enum'] = missing
            supplement_schema = {'type': 'object', 'additionalProperties': False,
                'required': ['source_claim_checks'], 'properties': {'source_claim_checks': {
                    'type': 'array', 'minItems': len(missing), 'maxItems': 20, 'items': item}}}
            supplement_payload = {key: payload[key] for key in ('original_question', 'question', 'candidate',
                'evidence', 'source_context', 'paragraph_flow') if key in payload}
            supplement_payload['missing_analysis_checks'] = missing
            if unchecked:
                supplement_payload['assignment_paths'] = unchecked
            supplement_started = time.monotonic()
            try:
                supplement = budget.call(
                    'Review ONLY the listed missing analysis checks for the unchanged candidate. '
                    'For each supplied bypass return a condition_scope check with its condition_id. '
                    'Return source_claim_checks covering each missing category. Compare the exact claims '
                    'against the evidence; report supported=false when a claim is contradicted or unverified. '
                    'If the candidate makes no claim in a category, identify the explicit gap or absence '
                    'of such a claim; do not approve an unsupported assertion. Never rewrite the answer.',
                    supplement_payload, supplement_schema, reserve=budget.output_reserve, phase='review')
                supplemental_errors = [e.message for e in Draft202012Validator(supplement_schema).iter_errors(supplement)]
            except (ToolError, ValueError, TypeError) as exc:
                supplement, supplemental_errors = None, [str(exc)]
            if not supplemental_errors and not set(missing) <= {c['check'] for c in supplement['source_claim_checks']}:
                supplemental_errors.append('Missing reviewer source checks: ' + ', '.join(missing) + '.')
            if not supplemental_errors and unchecked:
                ids = {c.get('condition_id') for c in supplement['source_claim_checks']
                       if c['check'] == 'condition_scope'}
                if any(path['condition_id'] not in ids for path in unchecked):
                    supplemental_errors.append('Missing bypass condition IDs.')
            trace.append({'review_response': supplement, 'review_protocol_errors': supplemental_errors,
                          'review_scope': missing, 'duration_ms': round((time.monotonic() - supplement_started) * 1000, 2)})
            if supplemental_errors:
                raise ReviewProtocolError('review_protocol_invalid: missing-check review for '
                                          + ', '.join(missing) + ' failed: ' + '; '.join(supplemental_errors))
            checks = [*review['source_claim_checks'], *supplement['source_claim_checks']]
            rejected = [check['reason'] for check in checks if not check['supported']]
            return {**review, 'source_claim_checks': checks, **(
                {'passed': False, 'repair': 'answer', 'issues': rejected} if rejected else {})}
        request = {**payload, 'response_schema': contract, 'previous_review': review,
                   'protocol_errors': errors,
                   'instruction': 'Repair your review JSON, not the candidate answer. Interpret the original question and fill every required field; do not infer approval from the previous malformed review.'}
        if empty_relations:
            request['empty_relation_proof'] = {
                'collections': empty_relations,
                'establishes': 'No matching calls in scope implies no parameters on matching calls. This is a verified empty result, not missing parameter evidence.'}
        # A protocol repair should not replay pages of competing guidance.
        instructions = ('You are the independent answer reviewer, not the answering agent. '
            'Return only the review JSON described by response_schema: passed, issues and '
            'requested_call_relation when required. Do not return an answer or tool calls. '
            'Judge the candidate against the ORIGINAL question and evidence. Reject unsupported claims, '
            'wrong direction, wrong scope or omitted requested facts. Empty scoped relations prove their '
            'attribute projections are empty too: no callers means no caller parameters in that scope. '
            'Incoming requires targets; outgoing requires callers. Do not confuse these roles. '
            'An earlier malformed review is not a verdict. Optional repair fields may be omitted.')
    raise ReviewProtocolError('review_protocol_invalid')


def bounded_review_payload(value):
    """Bound repeated scope metadata without truncating source or answer text.

    Counts and a fingerprint explicitly describe previews. Local direction and
    membership checks still use the original complete executor contracts.
    """
    if isinstance(value, list):
        return [bounded_review_payload(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in {'caller_scope', 'programs'} and isinstance(item, list) and len(item) > 32:
            result[key] = item[:16]
            result[key + '_scope'] = {'total': len(item), 'fingerprint': digest(item),
                                      'preview_only': True,
                                      'note': 'Executor checked the full scope; this is not a complete member list.'}
        else:
            result[key] = bounded_review_payload(item)
    return result
