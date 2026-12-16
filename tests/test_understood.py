"""16 Dec: show what a follow-up was taken to mean. Synthetic, no LLM."""
from cobol_rag.conversation_memory import understood_summary

MEMORY = {'last_exchange': {'question': 'Which programs call SUBX?'},
          'last_result_id': 'r1',
          'collections': {'r1': {'recipe': {'tool': 'query', 'args': {'programs': ['PROGA', 'PROGB'],
                                                                     'table': 'calls'}}, 'total': 4}}}


def test_a_rewritten_follow_up_names_the_previous_question():
    summary = understood_summary('Which of them is largest?',
                                 {'resolved_question': 'Which of PROGA, PROGB is largest?'}, MEMORY, 2)
    assert summary == {'question': 'Which of PROGA, PROGB is largest?', 'rewritten': True,
                       'previous': {'question': 'Which programs call SUBX?', 'total': 4, 'unit': 'calls',
                                    'used_programs': 2}}


def test_an_unchanged_question_is_not_marked_rewritten():
    summary = understood_summary('How many programs are there?',
                                 {'resolved_question': 'how many programs are there'}, MEMORY)
    assert summary == {'question': 'how many programs are there', 'rewritten': False}


def test_no_resolution_means_nothing_to_show():
    assert understood_summary('Hi', None, MEMORY) is None
    assert understood_summary('Hi', {'resolved_question': ' '}, MEMORY) is None


def test_a_first_question_has_no_previous_answer():
    summary = understood_summary('List them', {'resolved_question': 'List all programs'}, {})
    assert summary == {'question': 'List all programs', 'rewritten': True}
