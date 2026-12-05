"""Run log (JSONL, one Step per line) and the agent's notebook.

Model layer. Steps on disk include `truth_at_step` (for scoring and replay),
but anything handed to a policy goes through `public()`, which strips it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Iterable

RUNS_DIR = Path(os.environ.get("RUNS_DIR", Path(__file__).resolve().parent.parent / "runs"))

HIDDEN_KEYS = ("truth_at_step",)


def public(step: dict) -> dict:
    """A copy of a step with hidden truth removed (safe for policies/agent)."""
    return {k: v for k, v in step.items() if k not in HIDDEN_KEYS}


def new_run_id(method: str, seed: int, hours: float, qubit: str = "Q0") -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{method}-s{seed}-{qubit}-{hours:g}h-{stamp}"


class RunLog:
    """Append-only step log for one run, mirrored to runs/<run_id>.jsonl."""

    def __init__(self, run_id: str, method: str, seed: int, runs_dir: Path | None = None,
                 persist: bool = True):
        self.run_id, self.method, self.seed = run_id, method, int(seed)
        self.dir = Path(runs_dir or RUNS_DIR)
        self.path = self.dir / f"{run_id}.jsonl"
        self.persist = persist
        self._steps: list[dict] = []
        if persist:
            self.dir.mkdir(parents=True, exist_ok=True)

    def append(self, step: dict) -> None:
        self._steps.append(step)
        if self.persist:
            with self.path.open("a") as fh:
                fh.write(json.dumps(step, default=float) + "\n")

    @property
    def steps(self) -> list[dict]:
        return list(self._steps)

    def last(self, n: int = 5, include_hidden: bool = False) -> list[dict]:
        out = self._steps[-n:] if n > 0 else []
        return out if include_hidden else [public(s) for s in out]

    def query(self, filter: dict | Callable[[dict], bool] | None = None,
              include_hidden: bool = False) -> list[dict]:
        """Filter steps. A dict matches on `tool`, `since` (sim h) and `kind`."""
        if filter is None:
            pred = lambda s: True  # noqa: E731
        elif callable(filter):
            pred = filter
        else:
            f = dict(filter)

            def pred(s):
                if "tool" in f and s.get("tool") != f["tool"]:
                    return False
                if "since" in f and s.get("sim_time", 0) < float(f["since"]):
                    return False
                if "kind" in f and (s.get("result_summary") or {}).get("kind") != f["kind"]:
                    return False
                return True
        out = [s for s in self._steps if pred(s)]
        return out if include_hidden else [public(s) for s in out]


class Notebook:
    """Free-text notes the agent keeps across episodes (its long-term memory)."""

    MAX_CHARS = 600

    def __init__(self):
        self._entries: list[dict] = []

    def write(self, text: str, sim_time: float) -> dict:
        text = str(text).strip()
        if not text:
            raise ValueError("note text is empty")
        entry = {"sim_time": round(float(sim_time), 3), "text": text[: self.MAX_CHARS]}
        self._entries.append(entry)
        return entry

    def read(self, last: int | None = None) -> list[dict]:
        return list(self._entries[-last:] if last else self._entries)

    def as_text(self, last: int | None = 12) -> str:
        if not self._entries:
            return "(empty)"
        return "\n".join(f"[t={e['sim_time']:.2f} h] {e['text']}" for e in self.read(last))

    @classmethod
    def from_steps(cls, steps: Iterable[dict]) -> "Notebook":
        nb = cls()
        for s in steps:
            if s.get("tool") == "write_note" and not (s.get("result_summary") or {}).get("error"):
                nb.write(s["args"].get("text", ""), s.get("sim_time", 0.0))
        return nb


def load_run(run_id: str, runs_dir: Path | None = None) -> list[dict]:
    path = Path(runs_dir or RUNS_DIR) / f"{run_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no saved run {run_id!r}")
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def list_runs(runs_dir: Path | None = None) -> list[dict]:
    """Saved runs, newest first, with light metadata from the start step."""
    out = []
    for p in sorted(Path(runs_dir or RUNS_DIR).glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with p.open() as fh:
                first = json.loads(fh.readline())
        except (json.JSONDecodeError, OSError):
            continue
        args = first.get("args", {})
        out.append({"run_id": p.stem, "method": first.get("method"), "seed": first.get("seed"),
                    "hours": args.get("hours"), "profile": args.get("profile"),
                    "qubit": args.get("qubit"), "model": args.get("model"), "mtime": p.stat().st_mtime})
    return out


# --------------------------------------------------------------------------
# Operator chats (persisted so past conversations can be reopened)
# --------------------------------------------------------------------------


def _chats_dir(runs_dir: Path | None = None) -> Path:
    return Path(runs_dir or RUNS_DIR) / "chats"


def new_chat(run_id: str | None = None) -> dict:
    now = time.time()
    return {"id": f"chat-{time.strftime('%Y%m%d-%H%M%S')}-{int(now * 1000) % 1000:03d}",
            "title": "New chat", "run_id": run_id, "created": now, "updated": now, "messages": []}


def save_chat(chat: dict, runs_dir: Path | None = None) -> dict:
    d = _chats_dir(runs_dir)
    d.mkdir(parents=True, exist_ok=True)
    chat["updated"] = time.time()
    tmp = d / f"{chat['id']}.tmp"
    tmp.write_text(json.dumps(chat))
    tmp.replace(d / f"{chat['id']}.json")
    return chat


def load_chat(chat_id: str, runs_dir: Path | None = None) -> dict:
    path = _chats_dir(runs_dir) / f"{chat_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no saved chat {chat_id!r}")
    return json.loads(path.read_text())


def list_chats(runs_dir: Path | None = None) -> list[dict]:
    """Saved chats, most recently updated first (without their messages)."""
    out = []
    for p in _chats_dir(runs_dir).glob("*.json"):
        try:
            c = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        out.append({k: c.get(k) for k in ("id", "title", "run_id", "created", "updated")}
                   | {"n_messages": len(c.get("messages", []))})
    return sorted(out, key=lambda c: c["updated"] or 0, reverse=True)


# --------------------------------------------------------------------------
# Decisions and predictions (computed from public steps only; no truth)
# --------------------------------------------------------------------------


def decisions(steps: list[dict]) -> list[dict]:
    """record_decision steps, each with the outcome of its prediction.

    A prediction "the next quick_check reads at least X" is checked against the
    first quick_check after the decision (outcome None while still pending).
    """
    out = []
    for i, s in enumerate(steps):
        if s.get("tool") != "record_decision" or "error" in (s.get("result_summary") or {}):
            continue
        d = {"sim_time": s["sim_time"], **s["args"], "thoughts": s.get("thoughts", ""),
             "checked_p1": None, "checked_at": None, "prediction_hit": None}
        if "expect_p1_min" in d:
            nxt = next((x for x in steps[i + 1:] if x.get("tool") == "quick_check"
                        and "p1" in (x.get("result_summary") or {})), None)
            if nxt:
                p1 = nxt["result_summary"]["p1"]
                d.update(checked_p1=p1, checked_at=nxt["sim_time"], prediction_hit=p1 >= d["expect_p1_min"])
        out.append(d)
    return out
