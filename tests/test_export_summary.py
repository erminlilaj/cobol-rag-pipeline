"""Summarize a Download + Debug export without carrying corpus data out of the machine.

The fixture was rendered by the real ui/chat-export.js from synthetic metadata in which
every field that must not leave the machine contains the marker SECRET.
"""
import subprocess
import sys
from pathlib import Path

from cobol_rag import export_summary as summary

FIXTURE = Path(__file__).parent / 'fixtures' / 'debug_export_synthetic.html'


def turns():
    return summary.read_export(FIXTURE.read_text(encoding='utf-8'))


def test_every_answer_is_found_and_paired_with_its_question_number():
    found = turns()
    assert [t['question'] for t in found] == [1, 2, 3]
    assert [t['status'] for t in found] == ['accepted', 'rejected', 'accepted']


def test_metadata_is_kept():
    first, second, greeting = turns()
    assert first['validation'] == 'passed' and first['route'] == 'technical'
    assert first['seconds'] == 97.3 and first['tokens_in'] == 28528 and first['tokens_out'] == 4330
    assert first['evidence'] == 2 and first['cited'] == 1
    assert first['memory'] == 'on (revision 2)'
    assert [c['phase'] for c in first['model_calls']] == ['resolution', 'decision', 'decision', 'review']
    assert first['model_calls'][0] == {'call': 1, 'phase': 'resolution', 'status': 'ok', 'seconds': 28.7,
                                        'tokens_in': 1874, 'tokens_out': 1705, 'stop': 'stop'}
    assert first['tools'] == ['callees ok 5']
    assert second['validation'] == 'failed' and second['stopped'] == ['stopped_no_progress']
    assert second['tools'] == ['describe ok 0', 'query error']
    assert second['model_calls'][0]['stop'] == 'length'
    assert greeting['route'] == 'conversational' and greeting['model_calls'] == []
    assert greeting['memory'] == 'off'                     # from runtime.memory_enabled


def test_reasons_keep_their_kind_but_mask_names_literals_and_paths():
    reasons = turns()[1]['reasons']
    assert reasons[0] == 'unknown_evidence_reference'
    assert reasons[1].startswith('Empty result may reflect a mis-specified filter')
    assert 'Output truncated at the model output limit' in reasons


def test_nothing_from_answers_evidence_arguments_or_questions_leaks():
    report = summary.render(turns())
    assert 'SECRET' not in report
    assert '/workspace' not in report and 'CALL ' not in report
    assert '| 2 | rejected |' in report


def test_questions_appear_only_on_request():
    report = summary.render(turns(), questions=summary.read_questions(FIXTURE.read_text(encoding='utf-8')))
    assert 'SECRET QUESTION ONE' in report


def test_runs_as_a_plain_script_with_no_package_imports(tmp_path):
    script = Path(summary.__file__)
    result = subprocess.run([sys.executable, '-I', str(script), str(FIXTURE)], capture_output=True, text=True,
                            cwd=tmp_path, check=True)
    assert '3 answers' in result.stdout and 'SECRET' not in result.stdout
