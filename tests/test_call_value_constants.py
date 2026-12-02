"""CALL identifier where the identifier is a never-changed VALUE constant.

Real case: PDCBVC declares `01 PXRSEMAF PIC X(08) VALUE 'PXRSEMAF'.` and issues
`CALL PXRSEMAF USING PXCSEMAF-AREA`. There is no MOVE, so the straight-line resolver left it
'unresolved_variable' and the callee was missing from call lists. Resolve only when the
name is provably a constant: one standalone 01/77 item with a VALUE literal that appears
nowhere else except as a CALL operand.
"""
import pytest

from cobol_rag.call_targets import resolve_targets

DECLARATION = "       01 {name} PIC X(08) VALUE '{value}'."
CALL_LINE = '           CALL {name} USING AREA-1.'


def rows(lines, source_file='PROG.CBL'):
    return [dict(program='PROG', source_file=source_file, paragraph='MAIN-PARA', line=i, text=text)
            for i, text in enumerate(lines, 1)]


def call_for(lines, name='WPGM'):
    index = next(i for i, text in enumerate(lines, 1) if f'CALL {name}' in text)
    statement = lines[index - 1].strip()
    return dict(caller='PROG', target=name, call_type='CALL', paragraph='MAIN-PARA', source_file='PROG.CBL',
                line_start=index, line_end=index, statement=statement, parameters=['AREA-1'])


def resolve(lines, name='WPGM'):
    return resolve_targets([call_for(lines, name)], rows(lines))[0]


def program(declaration="       01 WPGM PIC X(08) VALUE 'REALPGM'.", *middle):
    return [declaration, '       01 AREA-1 PIC X(10).', 'MAIN-PARA.', *middle, CALL_LINE.format(name='WPGM')]


def test_a_value_constant_called_by_name_resolves_to_its_literal():
    found = resolve(program())
    assert found['target'] == 'REALPGM'                      # the VALUE, not the variable name
    assert found['target_variable'] == 'WPGM'
    assert found['target_kind'] == 'resolved_variable'
    resolution = found['target_resolution']
    assert resolution['status'] == 'resolved' and resolution['method'] == 'value_clause_constant'
    assert resolution['declaration_source'][0]['line'] == 1
    assert resolution['call_source']['line'] == found['line_start']
    assert resolution['limitation']


def test_the_real_pdcbvc_shape_where_name_and_value_are_equal():
    lines = program("       01 WPGM PIC X(08) VALUE 'WPGM'.")
    assert resolve(lines)['target'] == 'WPGM'
    assert resolve(lines)['target_kind'] == 'resolved_variable'


@pytest.mark.parametrize('middle', [
    ["MOVE 'OTHER' TO WPGM.", 'DISPLAY AREA-1.'],                # changed at run time
    ['MOVE SOME-FIELD TO WPGM.'],
    ['CALL ANOTHER USING WPGM.'],                               # passed to others who may modify it
    ['STRING A B DELIMITED BY SIZE INTO WPGM.'],
    ['INITIALIZE WPGM.'],
])
def test_any_other_mention_of_the_name_keeps_it_unresolved(middle):
    found = resolve(program(None or "       01 WPGM PIC X(08) VALUE 'REALPGM'.", *middle))
    assert found['target_kind'] == 'unresolved_variable' and found['target'] == 'WPGM'
    assert found['target_resolution']['status'] == 'unresolved'


@pytest.mark.parametrize('declaration', [
    "           05 WPGM PIC X(08) VALUE 'REALPGM'.",             # group member, parent may be redefined/moved
    '       01 WPGM PIC X(08).',                                 # no VALUE
    "       01 WPGM PIC X(08) VALUE SPACES.",                    # not a literal
    "       01 WPGM REDEFINES OTHER PIC X(08) VALUE 'REALPGM'.",
    "       01 WPGM PIC X(08)",                                  # declaration continues on the next line
])
def test_only_standalone_one_line_value_declarations_count(declaration):
    assert resolve(program(declaration))['target_kind'] == 'unresolved_variable'


def test_two_declarations_of_the_same_name_are_ambiguous():
    lines = ["       01 WPGM PIC X(08) VALUE 'ONE'.", "       77 WPGM PIC X(08) VALUE 'TWO'.", 'MAIN-PARA.',
             CALL_LINE.format(name='WPGM')]
    assert resolve(lines)['target_kind'] == 'unresolved_variable'


def test_a_second_call_by_the_same_name_is_fine_but_a_mention_in_a_literal_is_ignored():
    lines = program("       01 WPGM PIC X(08) VALUE 'REALPGM'.", "DISPLAY 'WPGM FAILED'.") + [
        CALL_LINE.format(name='WPGM')]
    assert resolve(lines)['target'] == 'REALPGM'


def test_an_unreadable_row_mentioning_the_name_blocks_resolution():
    lines = program()
    lines.insert(3, '      -    WPGM')                         # continuation line: needs a parser
    found = resolve_targets([call_for(lines)], rows(lines))[0]
    assert found['target_kind'] == 'unresolved_variable'


def test_a_declaration_in_another_source_file_is_not_used():
    lines = program('       01 AREA-2 PIC X(08).')
    source = rows(lines)
    source[0]['source_file'] = 'OTHER.CPY'
    assert resolve_targets([call_for(lines)], source)[0]['target_kind'] == 'unresolved_variable'


def test_a_straight_line_move_still_wins_and_keeps_its_method():
    lines = ["       01 WPGM PIC X(08) VALUE 'REALPGM'.", '       01 AREA-1 PIC X(10).', 'MAIN-PARA.',
             "MOVE 'MOVED' TO WPGM.", CALL_LINE.format(name='WPGM')]
    found = resolve(lines)
    assert found['target'] == 'MOVED'
    assert found['target_resolution']['method'] == 'straight_line_literal_move'


def test_the_input_calls_are_not_mutated():
    lines = program()
    call = call_for(lines)
    before = dict(call)
    resolve_targets([call], rows(lines))
    assert call == before


def test_real_call_records_without_source_file_are_located_by_their_line():
    lines = program()
    call = call_for(lines)
    del call['source_file']
    found = resolve_targets([call], rows(lines))[0]
    assert found['target'] == 'REALPGM' and found['target_resolution']['call_source']['source_file'] == 'PROG.CBL'
