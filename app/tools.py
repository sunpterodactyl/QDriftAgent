"""Tools: schemas, argument validation and dispatch.

Controller layer. This is the ONE path through which any policy (the Gemini
agent or a baseline) touches the twin, so all methods get the same tools, the
same limits and the same Step format (rule 3).

Every tool takes a `reason` string. For the agent it becomes the step's
one-line reason. Baselines pass a fixed description.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator

import fitting
from memory import Notebook, RunLog
from twin import Result, Twin


class ToolError(ValueError):
    """Bad tool call (unknown tool, bad args, unknown experiment...)."""


_REASON = {"type": "string", "description": "One short sentence: why you are doing this."}

TOOL_SCHEMAS: list[dict] = [
    {"name": "quick_check",
     "description": "Apply the current pi pulse once with many shots and read P(1). Cheap health check.",
     "parameters": {"type": "object", "properties": {"reason": _REASON}, "required": ["reason"]}},
    {"name": "run_spectroscopy",
     "description": "Sweep drive frequency from start to stop (GHz) and measure P(1). Finds the qubit line.",
     "parameters": {"type": "object", "properties": {
         "start": {"type": "number", "description": "Start frequency, GHz."},
         "stop": {"type": "number", "description": "Stop frequency, GHz (> start)."},
         "points": {"type": "integer", "description": "Number of sweep points."},
         "reason": _REASON}, "required": ["start", "stop", "points", "reason"]}},
    {"name": "run_rabi",
     "description": "Sweep pulse amplitude from 0 to max_amp at the current drive frequency. Finds the pi amplitude.",
     "parameters": {"type": "object", "properties": {
         "max_amp": {"type": "number", "description": "Largest amplitude in the sweep."},
         "points": {"type": "integer"},
         "reason": _REASON}, "required": ["max_amp", "points", "reason"]}},
    {"name": "run_ramsey",
     "description": ("Ramsey: two pi/2 pulses separated by 0..max_wait us at the current drive frequency, "
                     "with extra_detuning MHz added. Fringe frequency = |extra_detuning + (f_q - f_drive)|. "
                     "Precise frequency correction."),
     "parameters": {"type": "object", "properties": {
         "max_wait": {"type": "number", "description": "Longest wait, microseconds."},
         "points": {"type": "integer"},
         "extra_detuning": {"type": "number", "description": "Deliberate detuning, MHz."},
         "reason": _REASON}, "required": ["max_wait", "points", "extra_detuning", "reason"]}},
    {"name": "fit",
     "description": ("Fit an experiment. Models: lorentzian (spectroscopy), rabi, ramsey. Returns params, "
                     "standard errors, residual, R^2, ok flag, and derived calibration candidates."),
     "parameters": {"type": "object", "properties": {
         "experiment_id": {"type": "string", "description": "e.g. exp-0003"},
         "model": {"type": "string", "enum": sorted(fitting.MODELS)},
         "reason": _REASON}, "required": ["experiment_id", "model", "reason"]}},
    {"name": "update_params",
     "description": "Set the calibration used by all later pulses. Give frequency (GHz), pi_amp, or both.",
     "parameters": {"type": "object", "properties": {
         "frequency": {"type": "number", "description": "Drive frequency, GHz."},
         "pi_amp": {"type": "number", "description": "Pi-pulse amplitude."},
         "reason": _REASON}, "required": ["reason"]}},
    {"name": "write_note",
     "description": "Append a short note to your notebook. Your only memory across wake-ups.",
     "parameters": {"type": "object", "properties": {
         "text": {"type": "string"}, "reason": _REASON}, "required": ["text", "reason"]}},
    {"name": "read_log",
     "description": "Read past steps of this run (no raw data). Optionally filter by tool name.",
     "parameters": {"type": "object", "properties": {
         "last_n": {"type": "integer", "description": "How many recent steps (default 10, max 50)."},
         "tool": {"type": "string", "description": "Only steps of this tool."},
         "reason": _REASON}, "required": ["reason"]}},
    {"name": "wait",
     "description": "Let time pass until your next wake-up. Ends this episode.",
     "parameters": {"type": "object", "properties": {
         "hours": {"type": "number", "description": "Hours to wait (0.1 to 12)."},
         "reason": _REASON}, "required": ["hours", "reason"]}},
]

TOOL_NAMES = [t["name"] for t in TOOL_SCHEMAS]
EXPERIMENT_TOOLS = {"quick_check", "run_spectroscopy", "run_rabi", "run_ramsey"}
MAX_WAIT_H, MIN_WAIT_H = 12.0, 0.1


@dataclass
class Context:
    """Everything a tool call can touch. No hidden truth is reachable from here
    except through the twin's experiment methods."""

    twin: Twin
    log: RunLog
    notebook: Notebook
    run_id: str
    method: str
    seed: int
    hours: float
    results: dict[str, Result] = field(default_factory=dict)
    fits: dict[str, dict] = field(default_factory=dict)

    @property
    def remaining_h(self) -> float:
        return max(0.0, self.hours - self.twin.now())

    @property
    def done(self) -> bool:
        return self.remaining_h <= 1e-9


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _num(args: dict, key: str, required: bool = True) -> float | None:
    if key not in args or args[key] is None:
        if required:
            raise ToolError(f"missing argument '{key}'")
        return None
    v = args[key]
    if isinstance(v, bool):
        raise ToolError(f"'{key}' must be a number")
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ToolError(f"'{key}' must be a number, got {args[key]!r}") from None
    if not math.isfinite(v):
        raise ToolError(f"'{key}' must be finite")
    return v


def _int(args: dict, key: str, lo: int, hi: int, default: int | None = None) -> int:
    if key not in args or args[key] is None:
        if default is None:
            raise ToolError(f"missing argument '{key}'")
        return default
    v = _num(args, key)
    if v != int(v):
        raise ToolError(f"'{key}' must be a whole number, got {args[key]!r}")
    v = int(v)
    if not lo <= v <= hi:
        raise ToolError(f"'{key}' must be between {lo} and {hi}, got {v}")
    return v


def validate_args(name: str, args: dict, ctx: Context | None = None) -> dict:
    """Return cleaned args (without `reason`) or raise ToolError."""
    if name not in TOOL_NAMES:
        raise ToolError(f"unknown tool '{name}'. Tools: {', '.join(TOOL_NAMES)}")
    args = dict(args or {})
    args.pop("reason", None)
    lim = (ctx.twin.instrument()["limits"] if ctx else
           {"min_points": 5, "max_points": 401, "max_rabi_amp": 2.0,
            "max_ramsey_wait_us": 200.0, "spec_window_ghz": [4.5, 5.7]})
    p_lo, p_hi = lim["min_points"], lim["max_points"]
    w_lo, w_hi = lim["spec_window_ghz"]

    if name == "quick_check":
        return {}
    if name == "run_spectroscopy":
        start, stop = _num(args, "start"), _num(args, "stop")
        if not w_lo <= start < stop <= w_hi:
            raise ToolError(f"need {w_lo} <= start < stop <= {w_hi} GHz (got {start}, {stop})")
        return {"start": start, "stop": stop, "points": _int(args, "points", p_lo, p_hi)}
    if name == "run_rabi":
        a = _num(args, "max_amp")
        if not 0 < a <= lim["max_rabi_amp"]:
            raise ToolError(f"max_amp must be in (0, {lim['max_rabi_amp']}]")
        return {"max_amp": a, "points": _int(args, "points", p_lo, p_hi)}
    if name == "run_ramsey":
        w = _num(args, "max_wait")
        if not 0 < w <= lim["max_ramsey_wait_us"]:
            raise ToolError(f"max_wait must be in (0, {lim['max_ramsey_wait_us']}] us")
        d = _num(args, "extra_detuning", required=False) or 0.0
        if abs(d) > 50:
            raise ToolError("extra_detuning must be within +/-50 MHz")
        return {"max_wait": w, "points": _int(args, "points", p_lo, p_hi), "extra_detuning": d}
    if name == "fit":
        eid, model = args.get("experiment_id"), args.get("model")
        if not isinstance(eid, str) or not eid:
            raise ToolError("missing argument 'experiment_id'")
        if model not in fitting.MODELS:
            raise ToolError(f"model must be one of {sorted(fitting.MODELS)}")
        if ctx is not None:
            if eid not in ctx.results:
                known = ", ".join(list(ctx.results)[-5:]) or "none yet"
                raise ToolError(f"unknown experiment '{eid}' (recent: {known})")
            kind = ctx.results[eid].kind
            if fitting.MODEL_FOR_KIND.get(kind) != model:
                raise ToolError(f"{eid} is a {kind} experiment; fit it with "
                                f"'{fitting.MODEL_FOR_KIND.get(kind, 'nothing')}'")
        return {"experiment_id": eid, "model": model}
    if name == "update_params":
        f, a = _num(args, "frequency", required=False), _num(args, "pi_amp", required=False)
        if f is None and a is None:
            raise ToolError("give frequency, pi_amp, or both")
        if f is not None and not w_lo <= f <= w_hi:
            raise ToolError(f"frequency must be within [{w_lo}, {w_hi}] GHz")
        if a is not None and not 0 < a <= lim["max_rabi_amp"]:
            raise ToolError(f"pi_amp must be in (0, {lim['max_rabi_amp']}]")
        return {k: v for k, v in (("frequency", f), ("pi_amp", a)) if v is not None}
    if name == "write_note":
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ToolError("write_note needs non-empty 'text'")
        return {"text": text.strip()[: Notebook.MAX_CHARS]}
    if name == "read_log":
        out = {"last_n": _int(args, "last_n", 1, 50, default=10)}
        if args.get("tool"):
            if args["tool"] not in TOOL_NAMES:
                raise ToolError(f"unknown tool filter '{args['tool']}'")
            out["tool"] = args["tool"]
        return out
    if name == "wait":
        h = _num(args, "hours")
        if not MIN_WAIT_H <= h <= MAX_WAIT_H:
            raise ToolError(f"hours must be between {MIN_WAIT_H} and {MAX_WAIT_H}")
        return {"hours": h}
    raise ToolError(f"no validator for {name}")  # pragma: no cover


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------

_X_DECIMALS = {"spectroscopy": 6, "rabi": 4, "ramsey": 4, "quick_check": 4}


def _experiment_summary(r: Result) -> dict:
    nd = _X_DECIMALS.get(r.kind, 4)
    out = {"experiment_id": r.id, "kind": r.kind, "sim_time": round(r.sim_time, 3),
           "cost_min": round(r.cost_min, 2), "settings": r.params,
           "x_label": r.x_label, "x": [round(v, nd) for v in r.x], "y": [round(v, 3) for v in r.y]}
    if r.kind == "quick_check":
        out["p1"] = out["y"][0]
        del out["x"], out["y"]
    else:
        i = max(range(len(r.y)), key=r.y.__getitem__)
        out["max_y"], out["x_at_max_y"] = out["y"][i], out["x"][i]
    return out


def _derived(r: Result, f: dict) -> dict:
    """Calibration candidates computed from a fit (the code does the arithmetic)."""
    if not f["params"]:
        return {}
    p = f["params"]
    if r.kind == "spectroscopy":
        return {"frequency_ghz": p["f0"]}
    if r.kind == "rabi":
        return {"pi_amp": p["pi_amp"]}
    if r.kind == "ramsey":
        drive, extra = r.params["drive_freq_ghz"], r.params["extra_detuning"]
        return {
            "frequency_ghz_if_fringe_positive": drive + (p["freq"] - extra) * 1e-3,
            "frequency_ghz_if_fringe_negative": drive + (-p["freq"] - extra) * 1e-3,
            "note": "positive branch is right when |f_q - f_drive| < extra_detuning",
        }
    return {}


def _compact(step: dict) -> dict:
    rs = dict(step.get("result_summary") or {})
    for k in ("x", "y"):
        rs.pop(k, None)
    return {"sim_time": round(step.get("sim_time", 0.0), 3), "tool": step.get("tool"),
            "args": step.get("args"), "result": rs, "reason": step.get("reason", "")}


def dispatch(name: str, args: dict, ctx: Context) -> dict:
    """Validate and run one tool. Returns a JSON-able result. Raises ToolError."""
    a = validate_args(name, args, ctx)
    tw = ctx.twin
    try:
        if name == "quick_check":
            r = tw.quick_check()
        elif name == "run_spectroscopy":
            r = tw.spectroscopy(a["start"], a["stop"], a["points"])
        elif name == "run_rabi":
            r = tw.rabi(a["max_amp"], a["points"])
        elif name == "run_ramsey":
            r = tw.ramsey(a["max_wait"], a["points"], a["extra_detuning"])
        else:
            r = None
    except ValueError as exc:  # twin-level limits
        raise ToolError(str(exc)) from None
    if r is not None:
        ctx.results[r.id] = r
        return _experiment_summary(r)

    if name == "fit":
        r = ctx.results[a["experiment_id"]]
        f = fitting.fit(a["model"], r.x, r.y)
        ctx.fits[r.id] = f
        return {"experiment_id": r.id, "kind": r.kind, **f, "derived": _derived(r, f)}
    if name == "update_params":
        old = tw.params()
        new = tw.set_params(freq=a.get("frequency"), pi_amp=a.get("pi_amp"))
        return {"old": old, "new": new}
    if name == "write_note":
        return {"saved": ctx.notebook.write(a["text"], tw.now())}
    if name == "read_log":
        flt = {"tool": a["tool"]} if "tool" in a else None
        steps = ctx.log.query(flt)[-a["last_n"]:]
        return {"steps": [_compact(s) for s in steps]}
    if name == "wait":
        h = min(a["hours"], ctx.remaining_h)
        tw.advance(h)
        return {"waited_h": round(h, 3), "now_h": round(tw.now(), 3), "episode_ended": True}
    raise ToolError(f"unhandled tool {name}")  # pragma: no cover


def make_step(ctx: Context, tool: str, args: dict, result: dict, reason: str = "",
              model_usage: dict | None = None) -> dict:
    step = {"run_id": ctx.run_id, "method": ctx.method, "seed": ctx.seed,
            "sim_time": ctx.twin.now(), "tool": tool, "args": args,
            "result_summary": result, "reason": reason, "plot_path": None,
            "current_params": ctx.twin.params()}
    if model_usage:
        step["model_usage"] = model_usage
    return step


def act(ctx: Context, tool: str, args: dict, reason: str = "",
        model_usage: dict | None = None) -> Iterator[dict]:
    """Run a tool and yield its Step. Use with `result = yield from act(...)`.

    Bad calls are recorded as steps with an `error` result instead of raising,
    so the agent can see and correct them.
    """
    clean = dict(args or {})
    clean.pop("reason", None)
    try:
        result = dispatch(tool, clean, ctx)
    except ToolError as exc:
        result = {"error": str(exc)}
    yield make_step(ctx, tool, clean, result, reason, model_usage)
    return result
