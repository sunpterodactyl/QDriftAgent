"""Gemini response cache, keyed by a hash of the full request.

Controller layer. The same (model, contents, tools, config) always maps to the
same stored response, so re-running a seed is reproducible and free, and the
demo seed's cache can ship inside the image (runs/cache.json.gz).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

from memory import RUNS_DIR

# Stored gzip-compressed: about 5x smaller, and opaque model output (base64
# thought signatures) can't trip secret scanners looking for key-like strings.
CACHE_PATH = Path(os.environ.get("AGENT_CACHE_PATH", RUNS_DIR / "cache.json.gz"))


def _read_file(path: Path) -> dict:
    """Read a cache file (.gz or plain JSON); {} if missing or unreadable."""
    import gzip

    try:
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        return json.loads(raw)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}


def _write_file(path: Path, data: dict) -> None:
    import gzip

    # Keep key order exactly as received: the agent's digest quotes earlier tool
    # arguments in that order, so reordering would change later request keys.
    blob = json.dumps(data).encode()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(gzip.compress(blob, mtime=0) if path.suffix == ".gz" else blob)
    tmp.replace(path)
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
        _mem = _read_file(CACHE_PATH)
        legacy = CACHE_PATH.with_name("cache.json")      # older plain-JSON cache, if any
        if CACHE_PATH.suffix == ".gz" and legacy.exists():
            for k, v in _read_file(legacy).items():
                _mem.setdefault(k, v)
    return _mem


def get(key: str) -> Any | None:
    with _lock:
        return _load().get(key)


def _read_disk() -> dict:
    return _read_file(CACHE_PATH)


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
        with open(CACHE_PATH.with_name("cache.lock"), "w") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                data = _load()
                for k, v in _read_disk().items():   # pick up other processes' entries
                    data.setdefault(k, v)
                stored = data.setdefault(key, _jsonable(response))
                _write_file(CACHE_PATH, data)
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
