"""Shared, data-driven contracts for the investigation model and executor."""

TABLE_INFO = {
    'connections': ('corpus relationship edges', 'Explicit directed program calls, JCL job-step execution, DD dataset access, and COPY inclusion across published analyzed programs. Use kind/source/target filters and inspect coverage before absence claims.'),
    'parameter_writes': ('call parameter preparation sites', 'Flat records: caller, target, parameter (COMMAREA), variable, paragraph, line_start, statement, call_line. Recorded writes_before_call, not proof of every possible runtime path.'),
    'variables': ('recorded variables', 'Variable declarations and use: name, controls_flow, origin, relationships, evidence.'),
    'variable_access': ('recorded variable access evidence', 'Flat pageable records: variable/name, access_kind (read, write, read_write, control, subscript), paragraph, line_start, statement. Unlocated analyzer expressions use unlocated_ prefixed access_kind and null line_start; these are not additional physical locations. Write sites show data sources.'),
    'calls': ('program-call records', 'Directed invocations caller -> target: caller, target, call_type, paragraph, parameters, commarea, line_start. Source-proven variable targets carry target_kind=resolved_variable, target_variable and target_resolution with assignment/call locations. Unresolved variable operands are not program names. Owner programs are callers; a target filter finds incoming references. COPY is not a call_type.'),
    'cics': ('CICS operations', 'command, paragraph, resources, statement, line_start. Filter command for SEND, RECEIVE, SYNCPOINT, ABEND etc.'),
    'jcl_jobs': ('JCL jobs linked to a program', 'matching_jobs from jcl.file_io; a shared JCL library alone does not prove this program runs in a job.'),
    'jcl_steps': ('JCL EXEC steps linked to a program', 'matching_steps from jcl.file_io: job, step, program and source. step may be JOB.STEP qualified; step_name is the bare name to filter on. EXEC PGM establishes job-step invocation, not a COBOL-to-COBOL call.'),
    'jcl_datasets': ('named JCL dataset assignments', 'Named DSNs assigned to linked job steps, including unknown access. Rows carry dsn, job, step, step_name (bare step), ddname and access_type; filter access_type for reads or writes. SYSOUT without a DSN is not a dataset.'),
    'jcl_reads': ('JCL input datasets', 'Recorded DD read evidence linked to this program and job step; inspect access classification and warnings.'),
    'jcl_writes': ('JCL output datasets', 'Recorded DD write evidence linked to this program and job step; DISP alone is not proof of production.'),
    'jcl_sysout': ('JCL SYSOUT records', 'Recorded print/output destinations linked to this program and job step.'),
    'jcl_unknowns': ('JCL DDs with uncertain access', 'Recorded datasets whose read/write direction could not be established.'),
    'jcl_deletes': ('JCL delete records', 'Recorded delete/disposition evidence linked to this program and job step.'),
    'copybooks': ('COPY inclusions', 'Included copy members: copybook, line, section, division, categories, classification_note. Where review analysis exists, needs_review and proven_unused are booleans with review_source and review_limitations. Filter needs_review eq true for candidates; missing review fields mean unknown, not false. Categories are heuristic hints; filter categories with contains then inspect source to establish purpose.'),
    'edges': ('control-flow edges', 'from, to, type, condition, evidence, line. Query destination to find incoming conditions.'),
    'paragraphs': ('source procedure paragraphs', 'Source paragraph names and source_file; excludes the implicit program entry node.'),
    'graph_nodes': ('control-flow graph nodes', 'Graph node names including implicit program entry; not a source paragraph count.'),
    'metrics': ('source metric records', 'physical_source_lines, source_procedure_paragraphs, mapa_paragraphs, graph_nodes; these measure different things.'),
    'literals': ('literal assignments', 'variable, value, paragraph, line_start, statement; includes initialization and forced values.'),
    'comments': ('classified comments', 'classification, text, paragraph, line. Disabled code: classification=commented_out_code. Do not search for the word comment.'),
    'summary': ('program overview records', 'Program identity, source header/purpose comments, recorded size, calls and CICS commands.'),
    'quality': ('quality-analysis records', 'Recorded commented-code and graph-reachability findings; absence of an incoming edge is not compiler proof of dead code.'),
    'copybook_review': ('copybook-review records', 'Copybook review candidates and analysis limitations; candidates are not proven unused.'),
    'files': ('source members per program', 'name, source_file, extension, recorded_lines. Includes main source and analyzed copybook source members.'),
    'source_operations': ('source statement starts', 'program, operation, statement, source_file, line, line_end, paragraph. Filter operation by EXEC SQL, EXEC SQL INCLUDE, EXEC CICS, FILE STATUS, OPEN, CLOSE, READ, WRITE, REWRITE, DELETE, START, RETURN or PERFORM. Source locations, not proof of execution.'),
    'source': ('physical source lines', 'source_file, line, text, paragraph, is_comment. Prefer the source tool for exact spans or paragraph bodies.'),
    'artifacts': ('analysis artifacts', 'name: generated analysis files, not COBOL source members.'),
}


def obj(properties, required=()):
    return dict(type='object', properties=properties, required=list(required), additionalProperties=False)


S = {'type': 'string'}
STRINGS = {'type': 'array', 'items': S}
TARGET = {'anyOf': [S, {'type': 'array', 'items': S, 'minItems': 1}]}
CALL_RELATION = obj({'direction': {'enum': ['incoming', 'outgoing']},
                    'callers': STRINGS, 'targets': STRINGS, 'target': S}, ['direction'])
REQUEST = obj({'resolved_question': S,
    'depth': {'enum': ['brief', 'standard', 'detailed']},
    'explanation_goals': STRINGS,
    'scope': {'enum': ['corpus', 'general', 'conversational']},
    'output': {'enum': ['list', 'count', 'summary', 'other']},
    'limit': {'type': ['integer', 'null'], 'minimum': 1},
    'offset': {'type': 'integer', 'minimum': 0},
    'order_by': S,
    'measure': {'enum': ['physical_source_lines', 'source_procedure_paragraphs', 'mapa_loc',
                         'mapa_paragraphs', 'graph_nodes', 'CALL', 'CICSLINK', 'CICSXCTL']},
    'aggregation': {'enum': ['value', 'sum', 'maximum', 'minimum']},
    'measurement_scope': {'enum': ['named', 'whole_corpus']},
    'jcl_scope': {'enum': ['step', 'job'], 'description': 'Use job only if the request asks about the whole job, e.g. other programs in that job, not merely which job contains a step.'},
    'jcl_detail': {'enum': ['exec', 'parm', 'dds', 'sysout'], 'description': 'The requested step detail. sysout means output class/destination, not the DD name. Omit for dataset filters, job/step names, and unrelated requests.'},
    'job_inventory': {'type': 'boolean', 'description': 'True only for exhaustive whole-job execution/absence claims, not a positive job-and-step lookup.'},
    'collection_semantics': {'enum': ['inventory', 'set_comparison', 'sections', 'narrative'], 'description': 'narrative means explaining behavior using supporting observations, not enumerating all retrieved rows. sections means separate inventories; set_comparison means shared/exclusive/union membership.'},
    'analysis_checks': {'type': 'array', 'uniqueItems': True, 'items': {'enum': ['condition_scope', 'flow_destinations', 'storage_effects', 'execution_environment']}},
    'call_relation': CALL_RELATION,
    'call_relations': {'type': 'array', 'items': CALL_RELATION, 'minItems': 1,
                       'description': 'Separate explicitly requested relationship dimensions, such as incoming AND outgoing. Omit call_relation when using this list.'}},
    ['resolved_question', 'output', 'limit'])
FILTER = obj({'field': S, 'op': {'type': 'string', 'enum': ['eq', 'neq', 'in', 'contains', 'gt', 'gte', 'lt', 'lte'],
                                  'description': 'gt/gte/lt/lte compare numbers, e.g. physical_source_lines gt 2000.'},
              'value': {'type': ['string', 'number', 'boolean', 'array', 'null', 'object'],
                        'description': 'For op in, an object {"result_id": "<id>", "field": "<field>"} takes the values from an earlier result.'}}, ['field', 'op', 'value'])
PAGE = {'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 0, 'maximum': 100}}
QUERY = {'programs': STRINGS, 'table': {'type': 'string', 'enum': list(TABLE_INFO)},
         'where': {'type': 'array', 'items': FILTER}, 'order_by': S, **PAGE}
TOOL_SCHEMAS = {
    'connections': obj({'where': QUERY['where'], 'order_by': S, **PAGE}),
    'data_dependencies': obj({'programs': STRINGS, 'source': S, 'target': S,
        'max_depth': {'type': 'integer', 'minimum': 1, 'maximum': 6}}, ['programs', 'source', 'target']),
    'flow_edges': obj({'programs': STRINGS, 'paragraph': S,
        'direction': {'enum': ['incoming', 'outgoing']}, **PAGE}, ['programs']),
    'inventory': obj(PAGE),
    'files': obj({'programs': STRINGS, 'where': QUERY['where'], 'order_by': S, **PAGE}),
    'callers': obj({'target': TARGET, 'programs': STRINGS, **PAGE}, ['target']),
    'callees': obj({'programs': STRINGS, 'target': TARGET, **PAGE}, ['programs']),
    'variable_access': obj({'programs': STRINGS, 'variables': STRINGS,
        'access_kind': {'enum': ['read', 'write', 'read_write', 'control', 'subscript']}, **PAGE}, ['programs', 'variables']),
    'quality': obj({'programs': STRINGS}, ['programs']),
    'describe': obj({'identifier': S, 'programs': STRINGS, 'depth': {'enum': ['brief', 'standard', 'detailed']}}, ['identifier']),
    'copybooks': obj({'programs': STRINGS, 'where': QUERY['where'], 'order_by': S, **PAGE}, ['programs']),
    'source_range': obj({'program': S, 'source_file': S, 'start': {'type': 'integer', 'minimum': 1},
                         'end': {'type': 'integer', 'minimum': 1}}, ['program', 'start', 'end']),
    'source_outline': obj({'program': S, 'source_file': S, 'terms': STRINGS,
        'verbs': {'type': 'array', 'items': {'enum': ['COMPUTE', 'ADD', 'SUBTRACT', 'MULTIPLY', 'DIVIDE',
            'OPEN', 'READ', 'WRITE', 'CLOSE', 'CALL', 'PERFORM', 'IF', 'EVALUATE', 'MOVE', 'EXEC']}},
        **PAGE}, ['program']),
    'jcl_details': obj({'evidence_id': S, 'jcl_scope': {'enum': ['step', 'job']}}, ['evidence_id']),
    'group_context': obj({'program': S, 'group': S, 'source_prefix': S}, ['program', 'group']),
    'query': obj(QUERY, ['table']),  # programs: required except for jcl_* (whole library)
    'shared_elsewhere': obj({'result_id': S, 'basis': {'enum': ['collection', 'displayed']},
                             **PAGE}, ['result_id', 'basis']),
    'select': obj({'result_id': S, 'basis': {'enum': ['collection', 'displayed']},
                   'where': QUERY['where'], 'order_by': S, **PAGE}, ['result_id', 'basis']),
    'compare': obj({'left_id': S, 'right_id': S, 'field': S,
                    'operation': {'enum': ['intersection', 'difference', 'union']}, **PAGE}, ['left_id', 'right_id', 'operation']),
    'compare_groups': obj({'result_id': S, 'group_by': S, 'left_value': S, 'right_value': S, 'field': S,
                    'operation': {'enum': ['intersection', 'difference', 'union']}, **PAGE},
                    ['result_id', 'group_by', 'left_value', 'right_value', 'operation']),
    'compare_programs': obj({'table': QUERY['table'], 'left_value': S, 'right_value': S, 'field': S,
                    'where': QUERY['where'], 'operation': {'enum': ['intersection', 'difference', 'union']}, **PAGE},
                    ['table', 'left_value', 'right_value', 'operation']),
    'compare_many': obj({'table': QUERY['table'],
                    'programs': {'type': 'array', 'items': S, 'minItems': 2, 'maxItems': 6, 'uniqueItems': True},
                    'field': S, 'where': QUERY['where'],
                    'operation': {'enum': ['intersection', 'difference', 'union']}, **PAGE},
                    ['table', 'programs', 'operation']),
    'inspect': obj({'evidence_id': S, 'program': S, 'artifact': S, 'field': S, **PAGE}),
    'source': obj({'program': S, 'source_file': S, 'paragraph': S,
                  'spans': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 2, 'maxItems': 2}}}, ['program']),
    'search': obj({'programs': STRINGS, 'text': S, 'mode': {'enum': ['literal', 'hybrid']}, 'limit': PAGE['limit']}, ['programs', 'text']),
}


TOOL_BATCH_LIMIT = 6


def decision_schema():
    # A flat envelope avoids recursive unions in inference-server grammars.
    # Per-tool arguments are still strictly validated before execution.
    argument_fields = {key: value for spec in TOOL_SCHEMAS.values() for key, value in spec['properties'].items()}
    calls = {'type': 'array', 'minItems': 1, 'maxItems': TOOL_BATCH_LIMIT, 'items': obj({
        'tool': {'enum': list(TOOL_SCHEMAS)}, 'args': obj(argument_fields)}, ['tool', 'args'])}
    schema = obj({'action': {'enum': ['tools', 'final']}, 'calls': calls, 'answer': S,
                'mode': {'enum': ['technical', 'general', 'conversational', 'clarification']},
                'status': {'enum': ['complete', 'partial']}, 'requirements': STRINGS,
                'evidence_ids': STRINGS, 'result_id': {'type': ['string', 'null']},
                'collection_output': {'enum': ['list', 'count', 'summary'],
                                      'description': 'Optional presentation label. Put all facts and members in answer.'},
                'request_contract': REQUEST,
                'coverage': {'type': 'array', 'items': obj({'requirement': S, 'status': {'enum': ['answered', 'unavailable']}}, ['requirement', 'status'])}}, ['action'])
    schema['allOf'] = [
        {'if': {'required': ['action'], 'properties': {'action': {'const': 'tools'}}}, 'then': {'required': ['calls']}},
        {'if': {'required': ['action'], 'properties': {'action': {'const': 'final'}}}, 'then': {'required': ['answer', 'mode', 'status', 'evidence_ids']}},
    ]
    return schema


def drop_unknown_fields(value, schema, path=''):
    """Remove fields a closed schema does not define; return (value, dropped paths).

    16 Dec: reviewers added fields nobody asked for (an "evidence" note beside
    passed/issues) and the whole answer was discarded as review_protocol_invalid.
    The verdict lives in passed, issues and source_claim_checks, which stay
    untouched; only undefined keys go, and every one is reported.
    """
    dropped = []
    if isinstance(value, dict) and isinstance(schema, dict):
        props = schema.get('properties', {})
        if schema.get('additionalProperties') is False:
            for key in [k for k in value if k not in props]:
                dropped.append(path + key)
            value = {k: v for k, v in value.items() if k in props}
        for key, spec in props.items():
            if key in value:
                value[key], inner = drop_unknown_fields(value[key], spec, path + key + '.')
                dropped += inner
    elif isinstance(value, list) and isinstance(schema, dict) and isinstance(schema.get('items'), dict):
        items = []
        for item in value:
            item, inner = drop_unknown_fields(item, schema['items'], path + '[].')
            items.append(item)
            dropped += inner
        value = items
    return value, sorted(set(dropped))


def normalize_optional_nulls(value, schema):
    """Omit invalid optional null metadata and an empty optional role list.

    Required fields, explicit null predicates, empty filters and unknown keys
    remain untouched and must pass normal validation. Never invent defaults.
    """
    from copy import deepcopy
    from jsonschema import Draft202012Validator
    value = deepcopy(value)
    if isinstance(value, dict):
        required = schema.get('required', [])
        for key, spec in schema.get('properties', {}).items():
            if key not in value:
                continue
            if key == 'call_relations' and key not in required and value[key] == [] and spec.get('minItems') == 1:
                # No optional relationship dimensions is equivalent to omission.
                # Never remove empty filters, required lists, or invalid roles.
                del value[key]
            elif value[key] is None and key not in required and not Draft202012Validator(spec).is_valid(None):
                del value[key]
            else:
                value[key] = normalize_optional_nulls(value[key], spec)
    elif isinstance(value, list) and isinstance(schema.get('items'), dict):
        value = [normalize_optional_nulls(item, schema['items']) for item in value]
    return value


def tool_help():
    lines = ['Read-only tools (use the tool name and an args object):']
    for name, schema in TOOL_SCHEMAS.items():
        fields = []
        for key, spec in schema['properties'].items():
            kind = '|'.join(spec['enum']) if 'enum' in spec else str(spec.get('type', 'value'))
            if spec.get('type') == 'array' and spec.get('items', {}).get('type') == 'string':
                kind = 'string[]'
            fields.append(key + (':' if key in schema['required'] else '?:') + kind)
        lines.append(name + '(' + ', '.join(fields) + ')')
    lines.extend(['inventory lists analyzed PROGRAMS, not files. For a corpus-wide count of analyzed source members, call files with limit=0 and omit programs. The unit is source members per program, including recorded copybook members; do not call it a distinct physical-file or program count.',
                  'connections reads the published corpus graph without guessing a program list. Each row has kind, source, target, program, evidence and source_artifact. Filter kind=program_call for cross-program call topology or kind=jcl_exec for job-step execution; DD edges are separate. Missing artifact coverage blocks global absence claims.',
                  'query reads a table for explicit programs; limit:0 counts, limit:N pages. For the whole corpus omit programs on calls, copybooks, files, metrics, paragraphs or cics, e.g. query(table=metrics, where physical_source_lines gt 2000, limit=0) counts programs over 2000 lines. jcl_* tables may omit programs to read the whole JCL library: query(table=jcl_jobs) lists every known job and the analyzed programs it runs; query(table=jcl_steps, where job=X) lists its steps. To filter by the names of an earlier result, use where field in {"result_id": "<id>", "field": "<field>"}; e.g. which other programs include the copybooks of result R: query(table=copybooks, where copybook in {"result_id": "R", "field": "copybook"}).',
                  'For JCL questions, query jcl_jobs, jcl_steps, jcl_datasets, jcl_reads, jcl_writes, jcl_sysout, jcl_unknowns, or jcl_deletes for the named program. To list datasets assigned to steps executing a program, use the single jcl_datasets table, not a comparison of step, read and write results. These are linked job-step records, not a complete inventory of every supplied JCL member. Preserve job, step, DD and source provenance; do not infer dataset direction from DD presence alone.',
                  'flow_edges(programs) lists program-wide static CFG edges; paginate if incomplete. flow_edges(programs,paragraph,direction) restricts to incoming/outgoing edges of one paragraph. Do not use an empty paragraph for a whole-program question.',
                  'source_outline(program, verbs optional, terms optional) locates recorded procedure paragraphs and line ranges. Arithmetic verbs locate computations even when business identifiers are Italian. Read matching source before explaining behavior; an outline is navigation, not proof of an execution path.',
                  'data_dependencies(programs,source,target,max_depth) traces indirect static read/write dependency paths between named variables. Prefer it for propagation questions, then inspect source/definitions for formatting and conditions. No path is not a proof of global absence.',
                  'describe(identifier) resolves a program or entity and reads its evidence for explanations. Use it rather than answering from old citations.',
                  'copybooks(programs) reads actual COPY inclusions. Filename extensions do NOT identify all copybooks.',
                  'source_range(program,start,end) reads an inclusive line range; prefer this flat form for consecutive lines.',
                  'After querying jcl_steps, use jcl_details(evidence_id, jcl_scope="step") on the returned step row (not the collection ID) for exact EXEC source, PARM, and all DD entries, including DDs without a DSN. Use jcl_scope="job" on that same row for other steps/programs in the same job, including programs outside the analyzed COBOL registry. Never use a program-filtered step search to establish a job-wide negative.',
                  'quality(programs) reads existing dead-code findings and copybook review evidence, including limitations. This analysis is available; do not claim there is no tool for it.',
                  'callees(programs) lists outgoing calls MADE BY those programs. callers(target, programs optional) finds incoming calls TO target. Their empty results have different meanings. Both preserve caller, target, COMMAREA and parameters.',
                  'callers/callees target accepts one identifier or an array of identifiers for a single batched lookup within the same caller scope.',
                  'select refines a saved result. For pagination use basis=collection and the saved next_offset. Displayed restricts to the visible subset.',
                  'shared_elsewhere(result_id,basis) intersects one program’s copybooks or outgoing call targets with all other analyzed programs. Use displayed for the previously shown subset or collection for all matching rows.',
                  'compare_groups compares two groups inside ONE saved result without intermediate IDs. For shared members across programs use group_by=program, left_value/right_value=the program identifiers, field=name, operation=intersection. Difference is left minus right; union combines both. It works for any table and grouping field.',
                  'For shared or exclusive members of two named programs, use compare_programs directly with table, left_value, right_value, operation and optional field (default name). For shared copybooks use table=copybooks and operation=intersection. This tool needs no result IDs.',
                  'For shared members across three to six programs use compare_many(table,programs,operation,field optional). Intersection requires membership in EVERY program. Difference means the first program minus ALL remaining programs. It returns one derived result with provenance; pairwise intersections are not a three-way intersection.',
                  'order_by is a field string: name for ascending, -name for descending. Sorting precedes pagination.',
                  'source reads spans [[start,end]] or a paragraph body.',
                  'group_context(program,group,source_prefix optional) reads a destination data group declaration, its child fields, and relevant source lines in paragraphs that prepare or transfer the group. Set group to the output record or map-row name and source_prefix to the input interface name. For "fields of SERVICE in SCREEN-ROW", use group=SCREEN-ROW, source_prefix=SERVICE. The returned source text still needs interpretation.',
                  'search mode literal finds source text; mode hybrid retrieves conceptual evidence.',
                  'Filters: {field,op:eq|neq|in|contains,value}. Multiple filters are AND.',
                  'Tables:'])
    lines.extend(f'{name}: {description}' for name, (_, description) in TABLE_INFO.items())
    return '\n'.join(lines)


def validate_tool(name, args):
    from jsonschema import validate, ValidationError
    if name not in TOOL_SCHEMAS:
        raise ValueError('Unknown tool; available: ' + ', '.join(TOOL_SCHEMAS))
    try:
        validate(args, TOOL_SCHEMAS[name])
    except ValidationError as error:
        raise ValueError(f'Invalid {name} arguments at {list(error.absolute_path)}: {error.message}') from error
