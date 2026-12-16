from __future__ import annotations

import os
from contextlib import asynccontextmanager
import re
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cobol_rag.chat import ChatSession
from cobol_rag import progress
from cobol_rag.config import load_config
from cobol_rag import investigation_tools, runtime_info
from cobol_rag.index import collection_count, open_index
from cobol_rag.loaders import LoaderError, load_path
from cobol_rag.observability import (
    list_feedback,
    list_traces,
    load_trace,
    write_feedback,
)
from cobol_rag.query import QueryError
from cobol_rag.remove import apply_remove_plan, build_remove_plan
from cobol_rag.reset import apply_reset_plan, build_reset_plan
from cobol_rag.retrieve import clear_retrieval_cache, retrieve as retrieve_documents
from cobol_rag.sync import apply_sync_plan, build_sync_plan

@asynccontextmanager
async def lifespan(_app: FastAPI) -> Any:
    try:
        start_corpus_warmup()
    except Exception:  # noqa: BLE001 - warm-up only affects speed
        pass
    yield


app = FastAPI(title="COBOL RAG API", lifespan=lifespan)


def start_corpus_warmup() -> None:
    """Index the analyzed corpus in the background once per process (16 Dec: 36-76 s scans).

    COBOL_RAG_WARM_CORPUS=0 turns it off; questions then build the same caches on first use.
    """
    if os.environ.get("COBOL_RAG_WARM_CORPUS", "1").strip() == "0":
        investigation_tools.WARM_STATUS.update(state="disabled")
        return
    if investigation_tools.WARM_STATUS.get("state") != "not_started":
        return
    investigation_tools.WARM_STATUS.update(state="starting")
    config = runtime_info.apply_overrides(load_config(CONFIG_PATH))
    threading.Thread(target=investigation_tools.warm_corpus, args=(config,),
                     name="corpus-warmup", daemon=True).start()


@app.middleware("http")
async def prevent_stale_ui_assets(request: Request, call_next: Any) -> Any:
    """Never let the browser reuse an old UI file.

    Every UI file must come from the same version: a cached chat-export.js
    next to a fresh app.js broke answer rendering, so this covers every
    page, script and stylesheet rather than a hand-kept list.
    """
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Mount the static files for the UI
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
UI_DIR = PROJECT_ROOT / "ui"

# Conversation memory must never leak between browsers or users.  The browser
# supplies an opaque conversation id; clients without an ID are stateless.
_MAX_CHAT_SESSIONS = 256
_CHAT_SESSION_TTL_SECONDS = 2 * 60 * 60
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_chat_sessions: "OrderedDict[str, tuple[float, ChatSession]]" = OrderedDict()
_chat_sessions_lock = threading.RLock()

# A long answer can finish after the browser stopped waiting for its HTTP response, and the
# worker keeps running regardless. Keep each finished answer briefly, by (conversation,
# request id), so the browser can fetch it instead of losing it. Bounded in count and age.
_MAX_CHAT_RESULTS = 16
_CHAT_RESULT_TTL_SECONDS = 2 * 60 * 60
_chat_results: "OrderedDict[tuple[str, str], tuple[float, dict]]" = OrderedDict()
_chat_results_lock = threading.Lock()


def _remember_chat_result(owner: str, request_id: str, payload: dict) -> None:
    with _chat_results_lock:
        now = time.monotonic()
        for key, (stored_at, _) in list(_chat_results.items()):
            if now - stored_at >= _CHAT_RESULT_TTL_SECONDS:
                del _chat_results[key]
        _chat_results[(owner, request_id)] = (now, payload)
        while len(_chat_results) > _MAX_CHAT_RESULTS:
            _chat_results.popitem(last=False)


def _recall_chat_result(owner: str, request_id: str) -> dict | None:
    with _chat_results_lock:
        stored = _chat_results.get((owner, request_id))
        if stored is None or time.monotonic() - stored[0] >= _CHAT_RESULT_TTL_SECONDS:
            return None
        return stored[1]


def _normalize_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None  # Clients without an ID are stateless, never a shared chat.
    candidate = session_id.strip()
    if not _SESSION_ID_PATTERN.fullmatch(candidate):
        raise HTTPException(status_code=400, detail='Invalid conversation ID.')
    return candidate


def _request_session_id(request: Request, body_session_id: str | None = None) -> str | None:
    return _normalize_session_id(body_session_id if body_session_id is not None else request.headers.get("X-Session-ID"))


def get_chat_session(session_id: str | None = None) -> ChatSession:
    key = _normalize_session_id(session_id)
    if key is None:
        return ChatSession(config=load_config(CONFIG_PATH))
    with _chat_sessions_lock:
        now = time.monotonic()
        cached = _chat_sessions.pop(key, None)
        if cached is not None and (now - cached[0] < _CHAT_SESSION_TTL_SECONDS or cached[1].is_busy()):
            session = cached[1]
            _chat_sessions[key] = (now, session)
            return session
        for expired, (accessed, session) in list(_chat_sessions.items()):
            if now - accessed >= _CHAT_SESSION_TTL_SECONDS and not session.is_busy():
                del _chat_sessions[expired]
        if len(_chat_sessions) >= _MAX_CHAT_SESSIONS:
            idle = next((sid for sid, (_, session) in _chat_sessions.items() if not session.is_busy()), None)
            if idle is None:
                raise HTTPException(status_code=503, detail='All conversation slots are active; retry later.')
            del _chat_sessions[idle]
        settings = load_config(CONFIG_PATH)
        session = ChatSession(config=settings)
        _chat_sessions[key] = (now, session)
        return session

class ChatRequest(BaseModel):
    message: str
    program: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None

class SyncRequest(BaseModel):
    paths: Optional[List[str]] = None

class InspectRequest(BaseModel):
    target: str

class RetrieveRequest(BaseModel):
    query: str
    top_k: Optional[int] = None

class FeedbackRequest(BaseModel):
    trace_id: str
    rating: str
    labels: List[str] = []
    note: str = ""

@app.get("/api/health")
def health() -> Any:
    settings = runtime_info.apply_overrides(load_config(CONFIG_PATH))
    return {
        "status": "ok",
        "collection": settings.index.collection,
        "inbox_dir": str(settings.paths.inbox_dir),
        "llm": settings.llm.model,
        "embedding": settings.embedding.model,
        "investigation_enabled": settings.investigation.enabled,
        "investigation_profile": settings.investigation.profile,
        "italian_adapter_enabled": settings.investigation.italian_adapter_enabled,
        "memory_enabled": settings.investigation.enabled and settings.investigation.memory_enabled,
        "version": runtime_info.version_info(),
        "settings": runtime_info.settings_info(settings),
        "corpus_cache": dict(investigation_tools.WARM_STATUS),
    }

class ThinkingRequest(BaseModel):
    enabled: Optional[bool] = None


@app.post("/api/settings/thinking")
def set_thinking(req: ThinkingRequest) -> Any:
    """Turn live thinking on or off for the next questions; null returns to the .env value."""
    runtime_info.set_live_thinking(req.enabled)
    return {"settings": runtime_info.settings_info(runtime_info.apply_overrides(load_config(CONFIG_PATH)))}


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request) -> Any:
    owner = _request_session_id(request, req.session_id)
    request_id = _normalize_session_id(req.request_id)
    if request_id and not owner:
        raise HTTPException(status_code=400, detail='Activity tracking requires a conversation ID.')
    session = get_chat_session(owner)
    if not getattr(session, 'is_busy', lambda: False)():
        # Only the live-thinking switch changes; the session keeps the rest of its config.
        wanted = runtime_info.live_thinking_override()
        if wanted is None:
            wanted = load_config(CONFIG_PATH).llm.stream_thinking
        if session.config.llm.stream_thinking != wanted:
            session.config = replace(session.config, llm=replace(session.config.llm, stream_thinking=wanted))
    started = time.monotonic()
    try:
        with progress.track(owner, request_id):
            progress.emit('execution', 'Starting request processing.')
            answer = session.ask(req.message, target_program=req.program)
            progress.emit('result', 'Answer discarded after cancellation.' if answer.execution_mode == 'cancelled'
                          else 'Answer ready.', execution_mode=answer.execution_mode)
        sources = [
            {
                "source_id": s.metadata.get("source_id", ""),
                "source_path": s.metadata.get("source_path", ""),
                "source_format": s.metadata.get("source_format", ""),
                "source_file": s.metadata.get("source_file", ""),
                "evidence_path": s.metadata.get("evidence_path", ""),
                "chunk_type": s.metadata.get("chunk_type", ""),
                "program": s.metadata.get("program", ""),
                "variable": s.metadata.get("variable", ""),
                "paragraph": s.metadata.get("paragraph", ""),
                "entity_key": s.metadata.get("entity_key", ""),
                "intent_domain": s.metadata.get("intent_domain", ""),
                "context_role": s.metadata.get("context_role", ""),
                "score": float(s.score) if s.score is not None else None,
            }
            for s in answer.sources
        ]
        version, settings = runtime_info.version_info(), runtime_info.settings_info(session.config)
        payload = {
            "answer": answer.answer,
            "sources": sources,
            "route": answer.route,
            "scope": answer.scope.as_dict(),
            "session_state": session.state.as_dict(),
            "session_context": answer.debug.get('session_context', session.context_snapshot()),
            "trace_id": answer.trace_id,
            "guard_status": answer.guard_status,
            "plan": answer.plan.as_dict() if answer.plan else {},
            "execution_mode": answer.execution_mode,
            "debug": answer.debug,
            "understood": answer.debug.get("understood"),
            "runtime": {
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_ms": round((time.monotonic() - started) * 1000),
                "token_usage": answer.debug.get('investigation', {}).get('token_usage'),
                "llm": session.config.llm.model,
                "embedding": session.config.embedding.model,
                "collection": session.config.index.collection,
                "investigation_enabled": session.config.investigation.enabled,
                "memory_enabled": session.config.investigation.enabled and session.config.investigation.memory_enabled,
                "version": version,
                "settings": settings,
                "label": runtime_info.label(version, settings),
            },
        }
        if owner and request_id:
            _remember_chat_result(owner, request_id, payload)
        return payload
    except QueryError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except progress.ProgressConflict as error:
        raise HTTPException(status_code=409, detail=str(error))


@app.get('/api/chat/progress/{request_id}')
def chat_progress(request_id: str, request: Request, after: int = 0, thought_after: int = 0) -> Any:
    owner = _request_session_id(request)
    request_id = _normalize_session_id(request_id)
    result = progress.snapshot(owner, request_id, max(0, after), max(0, thought_after)) if owner else None
    if result is None:
        raise HTTPException(status_code=404, detail='Activity is not available for this conversation.')
    return result


@app.get('/api/chat/result/{request_id}')
def chat_result(request_id: str, request: Request) -> Any:
    """Return an answer the browser never received, or say whether it is still being produced.

    200 with the same body /api/chat returns; 202 while the request is running (or just
    finished); 404 when nothing is known for this conversation and request ID, or it failed.
    """
    owner = _request_session_id(request)
    request_id = _normalize_session_id(request_id)
    if owner and request_id:
        result = _recall_chat_result(owner, request_id)
        if result is not None:
            return result
        run = progress.snapshot(owner, request_id, 1 << 62)
        if run is not None and run['status'] != 'error':
            return JSONResponse(status_code=202, content={'status': run['status']})
    raise HTTPException(status_code=404, detail='No answer is available for this request.')


@app.post("/api/chat/cancel")
def chat_cancel(request: Request) -> Any:
    """Stop waiting on the current question and keep it out of chat memory.

    The worker thread cannot be interrupted mid-generation, so the request runs
    to completion; what this changes is that its result is discarded instead of
    becoming the context the next question is resolved against.
    """
    session = get_chat_session(_request_session_id(request))
    generation = session.cancel()
    return {
        "status": "ok",
        "generation": generation,
        "message": "Stopped. The answer in progress will be discarded.",
    }


@app.post("/api/chat/reset")
def chat_reset(request: Request) -> Any:
    session = get_chat_session(_request_session_id(request))
    session.cancel()
    session.reset()
    return {"status": "ok", "message": "Chat memory cleared."}

@app.get("/api/config")
def get_config_endpoint() -> Any:
    settings = load_config(CONFIG_PATH)
    return {
        "paths": {
            "chroma_dir": str(settings.paths.chroma_dir),
            "inbox_dir": str(settings.paths.inbox_dir),
            "manifest_dir": str(settings.paths.manifest_dir),
            "trace_dir": str(settings.paths.trace_dir),
            "feedback_dir": str(settings.paths.feedback_dir),
        },
        "llm": {
            "provider": settings.llm.provider,
            "model": settings.llm.model,
            "context_window": settings.llm.context_window,
        },
        "embedding": {
            "provider": settings.embedding.provider,
            "model": settings.embedding.model,
        },
        "index": {
            "collection": settings.index.collection,
        },
        "retrieval": {
            "top_k": settings.retrieval.top_k,
        },
        "answers": {
            "require_citations": settings.answers.require_citations,
        },
        "observability": {"enabled": settings.observability.enabled},
        "investigation": {"enabled": settings.investigation.enabled,
                          "memory_enabled": settings.investigation.memory_enabled},
    }

@app.get("/api/index-info")
def get_index_info() -> Any:
    settings = load_config(CONFIG_PATH)
    resources = open_index(settings)
    return {
        "chroma_dir": str(settings.paths.chroma_dir),
        "collection": settings.index.collection,
        "documents": collection_count(resources),
        "llm": settings.llm.model,
        "embedding": settings.embedding.model,
    }

@app.get("/api/inbox")
def get_inbox() -> Any:
    settings = load_config(CONFIG_PATH)
    inbox_dir = settings.paths.inbox_dir
    
    def _build_tree(dir_path: Path) -> dict:
        tree = {"name": dir_path.name, "path": str(dir_path), "is_dir": True, "children": []}
        if dir_path.exists() and dir_path.is_dir():
            for item in dir_path.iterdir():
                if item.is_dir():
                    tree["children"].append(_build_tree(item))
                else:
                    tree["children"].append({
                        "name": item.name,
                        "path": str(item),
                        "is_dir": False
                    })
        # sort directories first, then files
        tree["children"].sort(key=lambda x: (not x["is_dir"], x["name"]))
        return tree

    return _build_tree(inbox_dir)

@app.post("/api/sync")
def sync_inbox(req: SyncRequest) -> Any:
    settings = load_config(CONFIG_PATH)
    plan = build_sync_plan(settings, dry_run=False)
    
    # Filter items if specific paths are provided
    if req.paths is not None:
        selected_paths = {Path(p).resolve() for p in req.paths}
        filtered_items = []
        for item in plan.items:
            item_path = Path(item.source_path).resolve()
            # Include if item path matches a selected path or is under a selected path (directory)
            if any(item_path == sp or sp in item_path.parents for sp in selected_paths):
                filtered_items.append(item)
        plan = replace(plan, items=filtered_items)

    apply_sync_plan(settings, plan)
    clear_retrieval_cache()
    
    return {
        "collection": plan.collection,
        "documents_processed": len(plan.items),
        "added": plan.count("add"),
        "updated": plan.count("update"),
        "skipped": plan.count("skip"),
    }

@app.post("/api/reset")
def reset_collection() -> Any:
    settings = load_config(CONFIG_PATH)
    plan = build_reset_plan(settings, dry_run=False)
    apply_reset_plan(settings, plan)
    clear_retrieval_cache()
    return {"status": "ok", "message": f"Collection {plan.collection} reset."}

@app.post("/api/inspect")
def inspect_target(req: InspectRequest) -> Any:
    settings = load_config(CONFIG_PATH)
    target = Path(req.target)
    try:
        loaded = load_path(target, config=settings)
    except LoaderError as error:
        raise HTTPException(status_code=400, detail=str(error))
    
    docs = []
    for item in loaded:
        document = item.document
        docs.append({
            "loader": item.loader_name,
            "source_id": str(document.metadata.get("source_id", "")),
            "source_path": str(document.metadata.get("source_path", item.source_path)),
            "chars": len(document.text),
            "preview": document.text[:120] + "..." if len(document.text) > 120 else document.text
        })
        
    return {
        "target": req.target,
        "documents": len(loaded),
        "items": docs
    }

@app.post("/api/retrieve")
def retrieve_raw(req: RetrieveRequest) -> Any:
    settings = load_config(CONFIG_PATH)
    results = retrieve_documents(query=req.query, config=settings, top_k=req.top_k)
    
    docs = []
    for r in results:
        docs.append({
            "score": float(r.score) if r.score is not None else None,
            "source_format": str(r.metadata.get("source_format", "")),
            "source_id": str(r.metadata.get("source_id", "")),
            "source_path": str(r.metadata.get("source_path", "")),
            "source_file": str(r.metadata.get("source_file", "")),
            "evidence_path": str(r.metadata.get("evidence_path", "")),
            "chunk_type": str(r.metadata.get("chunk_type", "")),
            "program": str(r.metadata.get("program", "")),
            "variable": str(r.metadata.get("variable", "")),
            "paragraph": str(r.metadata.get("paragraph", "")),
            "preview": r.text[:180] + "..." if len(r.text) > 180 else r.text
        })
        
    return {
        "query": req.query,
        "results_count": len(results),
        "items": docs
    }

@app.get("/api/traces")
def traces(limit: int = 20) -> Any:
    settings = load_config(CONFIG_PATH)
    return {"items": list_traces(settings, limit=limit)}

@app.get("/api/traces/{trace_id}")
def trace_detail(trace_id: str) -> Any:
    settings = load_config(CONFIG_PATH)
    try:
        trace = load_trace(settings, trace_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if trace is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return trace

@app.post("/api/feedback")
def feedback(req: FeedbackRequest) -> Any:
    settings = load_config(CONFIG_PATH)
    try:
        return write_feedback(
            settings,
            trace_id=req.trace_id,
            rating=req.rating,
            labels=req.labels,
            note=req.note,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

@app.get("/api/feedback")
def feedback_list(limit: int = 50) -> Any:
    settings = load_config(CONFIG_PATH)
    return {"items": list_feedback(settings, limit=limit)}

app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")

def run():
    uvicorn.run("cobol_rag.api:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    run()
