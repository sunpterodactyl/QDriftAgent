"""Event bus for streaming tool calls while a run is in progress.

Controller layer. Every tool call goes through tools.act, which publishes two
events on the run's bus:

    {"type": "tool_call", "phase": "started",  "seq", "run_id", "method",
     "sim_time", "tool", "args", "reason", "wall_time"}
    {"type": "tool_call", "phase": "finished", ...same keys..., "ok",
     "summary", "duration_s"}

`started` fires as soon as the orchestrator (the Gemini agent or a baseline)
commits to a call, before the experiment runs; `finished` fires when it
returns. Subscribers (the live UI, a logger) are called synchronously in
publish order. A failing subscriber is dropped from that event and recorded,
never allowed to break the run. Only tool calls are published, and every
string in an event is stripped of emojis before it is delivered.

The bus is ephemeral: the durable record of a run is still the step log.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any, Callable

Subscriber = Callable[[dict], None]

# Emoji and pictograph ranges (plus variation selectors). Text such as the
# agent's free-text reason is cleaned before it goes on the bus.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u3030\uFE0E\uFE0F\u200D]")


def strip_emoji(value: Any) -> Any:
    """Recursively remove emoji characters from strings in a payload."""
    if isinstance(value, str):
        return _EMOJI.sub("", value).strip() if _EMOJI.search(value) else value
    if isinstance(value, dict):
        return {k: strip_emoji(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(strip_emoji(v) for v in value)
    return value


class EventBus:
    def __init__(self, history: int = 500):
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()
        self._seq = 0
        self.history: deque[dict] = deque(maxlen=history)
        self.errors: list[str] = []

    def subscribe(self, fn: Subscriber, replay: bool = False) -> Callable[[], None]:
        """Register `fn`; returns an unsubscribe function.

        With replay=True, `fn` first receives the events already published.
        """
        with self._lock:
            self._subs.append(fn)
            past = list(self.history) if replay else []
        for ev in past:
            self._deliver(fn, ev)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._subs:
                    self._subs.remove(fn)
        return unsubscribe

    def publish(self, event: dict) -> dict:
        event = strip_emoji(event)
        with self._lock:
            self._seq += 1
            event = {**event, "bus_seq": self._seq}
            self.history.append(event)
            subs = list(self._subs)
        for fn in subs:
            self._deliver(fn, event)
        return event

    def _deliver(self, fn: Subscriber, event: dict) -> None:
        try:
            fn(event)
        except Exception as exc:  # a broken viewer must never stop a run
            self.errors.append(f"{getattr(fn, '__name__', 'subscriber')}: {type(exc).__name__}: {exc}")

    # Convenience for tools.act ---------------------------------------------

    def tool_started(self, base: dict) -> dict:
        return self.publish({"type": "tool_call", "phase": "started", "wall_time": time.time(), **base})

    def tool_finished(self, base: dict, ok: bool, summary: str, t0: float) -> dict:
        return self.publish({"type": "tool_call", "phase": "finished", "wall_time": time.time(),
                             "ok": ok, "summary": summary, "duration_s": round(time.time() - t0, 3), **base})
