"""Which code and settings this API process is running.

On 14 December a whole test round ran older code than expected: the repository had
been pulled after the API started, and the live-thinking switch was still on. The
health check and every answer now carry the commit the process loaded, the commit
on disk now, and the settings that decide speed and behaviour.

Reads .git files directly: the container mounts the repository read-only and has no
git binary. Unknown values stay None; nothing here can fail a request.
"""
from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_dir(root):
    marker = root / '.git'
    if marker.is_dir():
        return marker
    if marker.is_file():  # a worktree: "gitdir: <path>"
        text = marker.read_text(encoding='utf-8').strip()
        if text.startswith('gitdir:'):
            path = Path(text.split(':', 1)[1].strip())
            return path if path.is_absolute() else (root / path).resolve()
    return None


def _ref_commit(git_dir, ref):
    for base in (git_dir, _common_dir(git_dir)):
        loose = base / ref
        if loose.is_file():
            return loose.read_text(encoding='utf-8').strip()
        packed = base / 'packed-refs'
        if packed.is_file():
            for line in packed.read_text(encoding='utf-8').splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and not line.startswith(('#', '^')):
                    return parts[0]
    return None


def _common_dir(git_dir):
    common = git_dir / 'commondir'
    if common.is_file():
        path = Path(common.read_text(encoding='utf-8').strip())
        return path if path.is_absolute() else (git_dir / path).resolve()
    return git_dir


def read_commit(root=REPO_ROOT):
    """{'commit': short sha, 'branch': name or None}, or None when unknown."""
    try:
        git_dir = _git_dir(Path(root))
        if git_dir is None:
            return None
        head = (git_dir / 'HEAD').read_text(encoding='utf-8').strip()
        if head.startswith('ref:'):
            ref = head.split(':', 1)[1].strip()
            sha = _ref_commit(git_dir, ref)
            branch = ref.removeprefix('refs/heads/')
        else:
            sha, branch = head, None
        if not sha or len(sha) < 7:
            return None
        return {'commit': sha[:7], 'branch': branch}
    except (OSError, UnicodeDecodeError):
        return None


# Captured once, when the API process imports this module.
_LOADED = read_commit()
_STARTED_AT = datetime.now(timezone.utc).isoformat(timespec='seconds')


def version_info(root=REPO_ROOT, loaded=None, started_at=None):
    """Loaded commit, commit on disk now, and whether a restart is needed to load it."""
    loaded = _LOADED if loaded is None else loaded
    on_disk = read_commit(root)
    running = (loaded or {}).get('commit')
    disk = (on_disk or {}).get('commit')
    return {'running_commit': running, 'branch': (loaded or {}).get('branch'),
            'commit_on_disk': disk, 'started_at': started_at or _STARTED_AT,
            'restart_needed': bool(running and disk and running != disk)}


def settings_info(config):
    """The settings that decide speed and behaviour, as the process sees them."""
    llm, investigation = config.llm, config.investigation
    phases = list(getattr(llm, 'thinking_phases', ()) or ())
    return {
        'live_thinking': bool(getattr(llm, 'stream_thinking', False)),
        'live_thinking_source': 'ui' if live_thinking_override() is not None else 'env',
        'llm_thinking': bool(getattr(llm, 'thinking', False)),
        'thinking_phases': 'all' if 'all' in phases else phases,
        'thinking_token_cap': getattr(llm, 'thinking_token_cap', None),
        'investigation_profile': investigation.profile,
        'timeout_seconds': investigation.timeout_seconds,
        'answer_extension_seconds': getattr(investigation, 'answer_extension_seconds', None),
        'context_window': max(investigation.context_window, llm.context_window),
        'max_model_calls': investigation.max_model_calls,
        'memory_enabled': bool(investigation.enabled and investigation.memory_enabled),
    }


def label(version, settings):
    """One short line for an answer's metadata: 'code 973989d · thinking off · large 480+300 s'."""
    code = version.get('running_commit') or 'unknown'
    if version.get('restart_needed'):
        code += f" (restart needed: {version.get('commit_on_disk')} on disk)"
    thinking = 'thinking on' if settings.get('live_thinking') or settings.get('llm_thinking') else 'thinking off'
    extension = settings.get('answer_extension_seconds')
    limit = f"{settings.get('timeout_seconds')}" + (f"+{extension}" if extension else '') + ' s'
    return f"code {code} · {thinking} · {settings.get('investigation_profile')} {limit}"


# --- Live thinking switch from the UI ---------------------------------------------------
# None keeps the .env value (COBOL_RAG_STREAM_THINKING). A UI choice lasts until it is
# reset or the API restarts. A question already running keeps the setting it started with.
_thinking_lock = threading.Lock()
_live_thinking_override = None


def set_live_thinking(enabled):
    """True or False from the UI; None returns to the .env value."""
    global _live_thinking_override
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError('enabled must be true, false or null')
    with _thinking_lock:
        _live_thinking_override = enabled
    return enabled


def live_thinking_override():
    with _thinking_lock:
        return _live_thinking_override


def apply_overrides(config):
    """The config with the UI's live-thinking choice applied, if any."""
    override = live_thinking_override()
    if override is None or config.llm.stream_thinking == override:
        return config
    return replace(config, llm=replace(config.llm, stream_thinking=override))
