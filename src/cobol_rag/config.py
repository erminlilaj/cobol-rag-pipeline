from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathConfig:
    chroma_dir: Path = Path(".chroma")
    inbox_dir: Path = Path("data/inbox")
    archive_dir: Path = Path("data/archive")
    manifest_dir: Path = Path("data/manifests")
    trace_dir: Path = Path("data/traces")
    feedback_dir: Path = Path("data/feedback")
    eval_dir: Path = Path("data/eval")

    def __post_init__(self) -> None:
        object.__setattr__(self, "chroma_dir", Path(self.chroma_dir))
        object.__setattr__(self, "inbox_dir", Path(self.inbox_dir))
        object.__setattr__(self, "archive_dir", Path(self.archive_dir))
        object.__setattr__(self, "manifest_dir", Path(self.manifest_dir))
        object.__setattr__(self, "trace_dir", Path(self.trace_dir))
        object.__setattr__(self, "feedback_dir", Path(self.feedback_dir))
        object.__setattr__(self, "eval_dir", Path(self.eval_dir))


@dataclass(frozen=True)
class LlmConfig:
    provider: str = "ollama"
    model: str = "qwen3.6:35b"
    base_url: str = "http://localhost:11434"
    context_window: int = 4096
    request_timeout: int = 300
    temperature: float = 0.1
    max_output_tokens: int = 256
    thinking: bool = False
    # Opt-in: stream the model's thinking to the UI while it works (investigation calls).
    stream_thinking: bool = False
    # With stream_thinking, only these investigation steps think. Rewriting the
    # question (resolution), reviewing, and repairing a tool call are routine
    # JSON tasks: on 4 Dec they spent 44 s and 41 s per call mostly thinking.
    # "all" in COBOL_RAG_THINKING_PHASES restores thinking everywhere.
    thinking_phases: tuple = ('decision', 'final_synthesis', 'answer_repair', 'evidence_recovery',
                              'partial_synthesis', 'focused_partial_synthesis')
    # Thinking longer than this (about tokens) is stopped and the same step is
    # asked again without thinking. Six calls on 4 Dec thought until the
    # 6,144-token output limit (about 105 s each) and returned nothing.
    thinking_token_cap: int = 2500
    # Below this many seconds left, steps answer without thinking so the
    # answer and its review can still finish before the deadline.
    thinking_min_remaining_seconds: int = 150


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = "ollama"
    model: str = "mxbai-embed-large:latest"
    base_url: str = "http://localhost:11434"


@dataclass(frozen=True)
class IndexConfig:
    collection: str = "cobol-dev"
    chunk_mode: str = "pre_chunked"
    batch_size: int = 64
    include_non_indexable: bool = False


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 6
    filters: dict[str, Any] = field(default_factory=dict)
    similarity_cutoff: float | None = None
    mode: str = "hybrid"  # vector | bm25 | hybrid
    bm25_top_k: int = 12


@dataclass(frozen=True)
class AnswerConfig:
    require_citations: bool = True
    show_sources: bool = True
    system_prompt_path: str | None = "config/system_prompt.md"
    max_context_chars: int = 6000


@dataclass(frozen=True)
class ObservabilityConfig:
    enabled: bool = False
    include_hit_previews: bool = False


@dataclass(frozen=True)
class InvestigationConfig:
    enabled: bool = False
    memory_enabled: bool = False
    italian_adapter_enabled: bool = False
    profile: str = "standard"
    max_model_calls: int = 16
    max_tool_calls: int = 20
    timeout_seconds: int = 240
    # Extra time for the answer once investigating ends: writing, reviewing and one
    # repair of a partial answer. The total stays below timeout + this extension.
    # On 14 Dec a reviewed answer (5 of 6 claims supported) lost its repair to the
    # 480 s deadline with 15 s left.
    answer_extension_seconds: int = 120
    context_window: int = 16384
    source_line_limit: int = 120
    preview_chars: int = 10000

    def __post_init__(self):
        if self.profile not in {"standard", "large"}:
            raise ValueError('Investigation profile requires standard or large.')
        if not 8192 <= self.context_window <= 131072:
            raise ValueError('Investigation context_window requires 8192..131072 tokens.')
        if not 3 <= self.max_model_calls <= 32 or not 1 <= self.max_tool_calls <= 60 or not 10 <= self.timeout_seconds <= 900:
            raise ValueError('Investigation limits require 3..32 model calls, 1..60 tool calls and 10..900 seconds.')
        if not 0 <= self.answer_extension_seconds <= 600:
            raise ValueError('Investigation answer_extension_seconds requires 0..600 seconds.')
        if not 20 <= self.source_line_limit <= 500 or not 1000 <= self.preview_chars <= 50000:
            raise ValueError('Investigation source/preview limits are out of range.')


@dataclass(frozen=True)
class AppConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    answers: AnswerConfig = field(default_factory=AnswerConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    investigation: InvestigationConfig = field(default_factory=InvestigationConfig)
    raw: dict[str, Any] = field(default_factory=dict)


def load_config(path: Path = Path("config/default.yaml")) -> AppConfig:
    data = _read_yaml(path)
    data = _apply_env_overrides(data)
    return AppConfig(
        paths=PathConfig(**data.get("paths", {})),
        llm=LlmConfig(**data.get("llm", {})),
        embedding=EmbeddingConfig(**data.get("embedding", {})),
        index=IndexConfig(**data.get("index", {})),
        retrieval=RetrievalConfig(**data.get("retrieval", {})),
        answers=AnswerConfig(**data.get("answers", {})),
        observability=ObservabilityConfig(**data.get("observability", {})),
        investigation=InvestigationConfig(**data.get("investigation", {})),
        raw=data,
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML object: {path}")
    return loaded


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    result = dict(data)
    _set_nested(result, ("paths", "chroma_dir"), os.getenv("COBOL_RAG_CHROMA_DIR"))
    _set_nested(result, ("paths", "inbox_dir"), os.getenv("COBOL_RAG_INBOX_DIR"))
    _set_nested(result, ("paths", "trace_dir"), os.getenv("COBOL_RAG_TRACE_DIR"))
    _set_nested(result, ("paths", "feedback_dir"), os.getenv("COBOL_RAG_FEEDBACK_DIR"))
    _set_nested(result, ("index", "collection"), os.getenv("COBOL_RAG_COLLECTION"))
    _set_nested(result, ("llm", "model"), os.getenv("COBOL_RAG_LLM_MODEL"))
    _set_nested(result, ("llm", "base_url"), os.getenv("COBOL_RAG_LLM_BASE_URL"))
    if thinking := os.getenv("COBOL_RAG_LLM_THINKING"):
        _set_nested(result, ("llm", "thinking"), thinking.strip().lower() in {"1", "true", "yes", "on"})
    if stream := os.getenv("COBOL_RAG_STREAM_THINKING"):
        _set_nested(result, ("llm", "stream_thinking"), stream.strip().lower() in {"1", "true", "yes", "on"})
    if phases := os.getenv("COBOL_RAG_THINKING_PHASES"):
        names = tuple(name.strip() for name in phases.split(",") if name.strip())
        _set_nested(result, ("llm", "thinking_phases"), names)
    if cap := os.getenv("COBOL_RAG_THINKING_TOKEN_CAP"):
        _set_nested(result, ("llm", "thinking_token_cap"), int(cap))
    _set_nested(result, ("embedding", "model"), os.getenv("COBOL_RAG_EMBEDDING_MODEL"))
    _set_nested(result, ("embedding", "base_url"), os.getenv("COBOL_RAG_EMBEDDING_BASE_URL"))

    if top_k := os.getenv("COBOL_RAG_TOP_K"):
        _set_nested(result, ("retrieval", "top_k"), int(top_k))
    if context_window := os.getenv("COBOL_RAG_LLM_CONTEXT_WINDOW"):
        _set_nested(result, ("llm", "context_window"), int(context_window))
    if investigation := os.getenv("COBOL_RAG_INVESTIGATION"):
        _set_nested(result, ("investigation", "enabled"), investigation.lower() in {"1", "true", "yes", "on"})
    if memory := os.getenv("COBOL_RAG_MEMORY_ENABLED"):
        _set_nested(result, ("investigation", "memory_enabled"), memory.lower() in {"1", "true", "yes", "on"})
    if italian := os.getenv("COBOL_RAG_ITALIAN_ADAPTER_ENABLED"):
        _set_nested(result, ("investigation", "italian_adapter_enabled"), italian.strip().lower() in {"1", "true", "yes", "on"})
    if profile := os.getenv("COBOL_RAG_INVESTIGATION_PROFILE"):
        profile = profile.strip().lower()
        if profile == "large":
            result.setdefault("investigation", {}).update({
                "profile": "large", "max_model_calls": 24, "max_tool_calls": 40,
                "timeout_seconds": 480, "answer_extension_seconds": 300, "context_window": 32768,
                "source_line_limit": 240, "preview_chars": 18000,
            })
        else:
            _set_nested(result, ("investigation", "profile"), profile)
    if extension := os.getenv("COBOL_RAG_ANSWER_EXTENSION_SECONDS"):
        _set_nested(result, ("investigation", "answer_extension_seconds"), int(extension))
    return result


def _set_nested(data: dict[str, Any], keys: tuple[str, str], value: Any | None) -> None:
    if value is None:
        return
    section, name = keys
    data.setdefault(section, {})
    data[section][name] = value
