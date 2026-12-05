"""Gemini response cache, keyed by a hash of the full request.

Controller layer. The same (model, contents, tools, config) always maps to the
same stored response, so re-running a seed is reproducible and free, and the
demo seed's cache can ship inside the image (runs/cache.json).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

from memory import RUNS_DIR

CACHE_PATH = Path(os.environ.get("AGENT_CACHE_PATH", RUNS_DIR / "cache.json"))
_lock = threading.Lock()
_mem: dict[str, Any] | None = None


def _jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, (list, tuple)):
        return [_jsonable(o) for o in obj]
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    return obj


def request_key(model: str, contents: Any, tools: Any, extra: Any = None) -> str:
    blob = json.dumps({"model": model, "contents": _jsonable(contents), "tools": _jsonable(tools),
                       "extra": _jsonable(extra)}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _load() -> dict:
    global _mem
    if _mem is None:
        try:
            _mem = json.loads(CACHE_PATH.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            _mem = {}
    return _mem


def get(key: str) -> Any | None:
    with _lock:
        return _load().get(key)


def _read_disk() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def put(key: str, response: Any) -> Any:
    """Store a response unless one is already stored for this key; return the stored one.

    First writer wins. Parallel runs that send an identical request (e.g. every
    seed's first wake-up looks the same) then all continue from the same answer,
    so every run stays replayable from the cache. The file is merged under an
    OS lock, so concurrent processes never erase each other's entries.
    """
    import fcntl

    with _lock:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH.with_suffix(".lock"), "w") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                data = _load()
                for k, v in _read_disk().items():   # pick up other processes' entries
                    data.setdefault(k, v)
                stored = data.setdefault(key, _jsonable(response))
                tmp = CACHE_PATH.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(data))
                tmp.replace(CACHE_PATH)
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)
        return stored


def enabled() -> bool:
    return os.environ.get("AGENT_CACHE", "1") not in ("0", "false", "no")


def cached_call(fn: Callable[[], Any], model: str, contents: Any, tools: Any,
                extra: Any = None) -> tuple[Any, bool]:
    """Return (stored_json_response, hit). `fn` makes the real call on a miss."""
    key = request_key(model, contents, tools, extra)
    if enabled():
        hit = get(key)
        if hit is not None:
            return hit, True
    resp = _jsonable(fn())
    if enabled():
        stored = put(key, resp)
        if stored is not resp:      # another run stored an answer first: follow it
            return stored, True
    return resp, False
