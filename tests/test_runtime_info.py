"""The API reports which code and settings it runs (14 Dec: a test round ran stale code)."""
import json

from cobol_rag import export_summary, runtime_info
from cobol_rag.config import AppConfig, _apply_env_overrides, load_config

SHA = 'a' * 40
NEW = 'b' * 40


def repo(tmp_path, head='ref: refs/heads/main', loose=SHA, packed=None):
    git = tmp_path / '.git'
    (git / 'refs' / 'heads').mkdir(parents=True)
    (git / 'HEAD').write_text(head + '\n')
    if loose:
        (git / 'refs' / 'heads' / 'main').write_text(loose + '\n')
    if packed:
        (git / 'packed-refs').write_text('# pack-refs with: peeled\n' + packed + ' refs/heads/main\n')
    return tmp_path


def test_commit_is_read_from_loose_packed_and_detached_heads(tmp_path):
    assert runtime_info.read_commit(repo(tmp_path / 'a')) == {'commit': 'aaaaaaa', 'branch': 'main'}
    assert runtime_info.read_commit(repo(tmp_path / 'b', loose=None, packed=NEW))['commit'] == 'bbbbbbb'
    assert runtime_info.read_commit(repo(tmp_path / 'c', head=NEW)) == {'commit': 'bbbbbbb', 'branch': None}
    assert runtime_info.read_commit(tmp_path / 'none') is None


def test_a_worktree_git_file_is_followed(tmp_path):
    main = repo(tmp_path / 'main')
    worktree_git = main / '.git' / 'worktrees' / 'wt'
    worktree_git.mkdir(parents=True)
    (worktree_git / 'HEAD').write_text('ref: refs/heads/main\n')
    (worktree_git / 'commondir').write_text('../..\n')
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    (checkout / '.git').write_text(f'gitdir: {worktree_git}\n')
    assert runtime_info.read_commit(checkout) == {'commit': 'aaaaaaa', 'branch': 'main'}


def test_a_pull_after_start_is_reported_as_restart_needed(tmp_path):
    root = repo(tmp_path)
    loaded = runtime_info.read_commit(root)
    assert runtime_info.version_info(root, loaded, 'T')['restart_needed'] is False
    (root / '.git' / 'refs' / 'heads' / 'main').write_text(NEW + '\n')          # git pull, no restart
    version = runtime_info.version_info(root, loaded, 'T')
    assert version == {'running_commit': 'aaaaaaa', 'branch': 'main', 'commit_on_disk': 'bbbbbbb',
                       'started_at': 'T', 'restart_needed': True}


def test_settings_show_thinking_profile_and_time_limits(monkeypatch):
    monkeypatch.setenv('COBOL_RAG_INVESTIGATION_PROFILE', 'large')
    monkeypatch.setenv('COBOL_RAG_STREAM_THINKING', 'true')
    from pathlib import Path
    config = load_config(Path('config/default.yaml'))
    settings = runtime_info.settings_info(config)
    assert settings['live_thinking'] is True and settings['investigation_profile'] == 'large'
    assert settings['timeout_seconds'] == 480 and settings['answer_extension_seconds'] == 300
    assert settings['context_window'] == 32768
    version = {'running_commit': 'aaaaaaa', 'commit_on_disk': 'bbbbbbb', 'restart_needed': True}
    assert runtime_info.label(version, settings) == \
        'code aaaaaaa (restart needed: bbbbbbb on disk) · thinking on · large 480+300 s'
    assert runtime_info.label({'running_commit': None}, runtime_info.settings_info(AppConfig())) == \
        'code unknown · thinking off · standard 240+120 s'


def test_health_reports_version_and_settings():
    from cobol_rag import api
    health = api.health()
    assert set(health['version']) == {'running_commit', 'branch', 'commit_on_disk', 'started_at', 'restart_needed'}
    assert 'live_thinking' in health['settings'] and 'timeout_seconds' in health['settings']
    json.dumps(health)


def test_the_export_summary_names_the_code_that_answered():
    turns = [dict(question=1, runtime_label='code aaaaaaa · thinking off · large 480+300 s'),
             dict(question=2, runtime_label='code aaaaaaa · thinking off · large 480+300 s'),
             dict(question=3, runtime_label=None)]
    assert export_summary.runtime_lines(turns) == [
        'Ran on: code aaaaaaa · thinking off · large 480+300 s (Q1, Q2)',
        'Ran on: code unknown (export from before 14 Dec) (Q3)']
