"""16 Dec: "how voce 4321 is calculated?" was rewritten without 4321, so the answer
listed every value of the field instead of explaining item 4321. No LLM."""
from cobol_rag.investigation import keep_question_terms


def rewrite(text):
    return {'resolved_question': text, 'output': 'other'}


def test_a_dropped_number_keeps_the_original_wording():
    request = keep_question_terms('how voce 4321 is calculated?', rewrite("How is the value 'voce' calculated in PROGA?"))
    assert '4321' in request['resolved_question']
    assert request['resolved_question'].startswith("How is the value 'voce' calculated in PROGA?")
    assert request['output'] == 'other'


def test_dropped_names_and_quoted_text_keep_the_original_wording():
    for question in ('what does WS-TOTAL hold there?', 'where is "SALDO FINALE" set?'):
        assert 'original question' in keep_question_terms(question, rewrite('What does the field hold in PROGA?'))['resolved_question']


def test_a_rewrite_that_keeps_everything_is_unchanged():
    request = rewrite('Which of PROGA, PROGC call PROGB?')
    assert keep_question_terms('which of them call PROGB?', request) == request


def test_italian_apostrophes_are_not_quotes():
    request = rewrite("What is the purpose of l'importo?")
    assert keep_question_terms("qual è lo scopo dell'importo e l'altro?", request) == request


def test_no_rewrite_is_left_alone():
    assert keep_question_terms('how voce 4321 is calculated?', None) is None
    assert keep_question_terms('how voce 4321 is calculated?', {'output': 'other'}) == {'output': 'other'}
