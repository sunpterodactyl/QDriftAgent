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

import time

import fitting
from bus import EventBus
from memory import Notebook, RunLog
from twin import Result, Twin


class ToolError(ValueError):
    """Bad tool call (unknown tool, bad args, unknown experiment...)."""


_REASON = {"type": "string", "description": "One short sentence: why you are doing this."}

# Diagnoses the agent can commit to with record_decision (fixed before any run).
HYPOTHESES = ["healthy", "slow_drift", "frequency_jump", "transient_noise", "readout_degradation",
              "tls_defect", "amplitude_drift", "coherence_loss", "unknown"]

TOOL_SCHEMAS: list[dict] = [
    {"name": "quick_check",
     "description": "Apply the current pi pulse once with many shots and read P(1). Cheap health check.",
     "parameters": {"type": "object", "properties": {"reason": _REASON}, "required": ["reason"]}},
    {"name": "readout_check",
     "description": ("Measure with NO pulse (qubit in |0>) and read P(1). Directly measures the readout's "
                     "false-1 rate (p1_given_0). Cheap. Use it to tell a readout problem from a qubit problem."),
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
     "description": ("Fit an experiment. Models: lorentzian or double_lorentzian (spectroscopy; the second "
                     "tests for a split line), rabi, ramsey. Returns params, standard errors, residual, R^2, "
                     "ok flag, and derived calibration candidates. Compare residuals to choose between models."),
     "parameters": {"type": "object", "properties": {
         "experiment_id": {"type": "string", "description": "e.g. exp-0003"},
         "model": {"type": "string", "enum": sorted(fitting.MODELS)},
         "reason": _REASON}, "required": ["experiment_id", "model", "reason"]}},
    {"name": "update_params",
     "description": ("Set the calibration used by all later pulses: drive frequency (GHz), pi_amp, and/or "
                     "flux_mhz (bias offset that moves the qubit frequency by roughly the same number of MHz; "
                     "re-measure the frequency afterwards). Give at least one."),
     "parameters": {"type": "object", "properties": {
         "frequency": {"type": "number", "description": "Drive frequency, GHz."},
         "pi_amp": {"type": "number", "description": "Pi-pulse amplitude."},
         "flux_mhz": {"type": "number", "description": "Flux bias offset, MHz (0 = sweet spot)."},
         "reason": _REASON}, "required": ["reason"]}},
    {"name": "record_decision",
     "description": ("Commit to a diagnosis before acting on an anomaly, and when it is resolved. State what "
                     "you observed, your hypothesis, confidence, plan, and a checkable prediction for the next "
                     "quick_check. Shown to the operator as your decision stream and scored later."),
     "parameters": {"type": "object", "properties": {
         "observation": {"type": "string", "description": "What the data shows (numbers from tools)."},
         "hypothesis": {"type": "string", "enum": HYPOTHESES},
         "confidence": {"type": "number", "description": "0 to 1."},
         "plan": {"type": "string", "description": "What you will do and why."},
         "expect_p1_min": {"type": "number",
                           "description": "Prediction: the next quick_check after your plan reads at least this P(1)."},
         "reason": _REASON},
         "required": ["observation", "hypothesis", "confidence", "plan", "reason"]}},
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
EXPERIMENT_TOOLS = {"quick_check", "readout_check", "run_spectroscopy", "run_rabi", "run_ramsey"}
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
    bus: EventBus | None = None          # streams tool calls while the run is in progress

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

    if name in ("quick_check", "readout_check"):
        return {}
    if name == "record_decision":
        out = {}
        for k in ("observation", "plan"):
            v = args.get(k)
            if not isinstance(v, str) or not v.strip():
                raise ToolError(f"record_decision needs non-empty '{k}'")
            out[k] = v.strip()[:500]
        if args.get("hypothesis") not in HYPOTHESES:
            raise ToolError(f"hypothesis must be one of {HYPOTHESES}")
        out["hypothesis"] = args["hypothesis"]
        c = _num(args, "confidence")
        if not 0.0 <= c <= 1.0:
            raise ToolError("confidence must be between 0 and 1")
        out["confidence"] = c
        e = _num(args, "expect_p1_min", required=False)
        if e is not None:
            if not 0.0 <= e <= 1.0:
                raise ToolError("expect_p1_min must be between 0 and 1")
            out["expect_p1_min"] = e
        return out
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
            allowed = fitting.MODELS_FOR_KIND.get(kind, ())
            if model not in allowed:
                raise ToolError(f"{eid} is a {kind} experiment; fit it with "
                                f"{' or '.join(repr(m) for m in allowed) or 'nothing (no model)'}")
        return {"experiment_id": eid, "model": model}
    if name == "update_params":
        f, a = _num(args, "frequency", required=False), _num(args, "pi_amp", required=False)
        fl = _num(args, "flux_mhz", required=False)
        if f is None and a is None and fl is None:
            raise ToolError("give frequency, pi_amp and/or flux_mhz")
        fmax = lim.get("max_flux_mhz", 20.0)
        if fl is not None and not -fmax <= fl <= fmax:
            raise ToolError(f"flux_mhz must be within [-{fmax}, {fmax}]")
        if f is not None and not w_lo <= f <= w_hi:
            raise ToolError(f"frequency must be within [{w_lo}, {w_hi}] GHz")
        if a is not None and not 0 < a <= lim["max_rabi_amp"]:
            raise ToolError(f"pi_amp must be in (0, {lim['max_rabi_amp']}]")
        return {k: v for k, v in (("frequency", f), ("pi_amp", a), ("flux_mhz", fl)) if v is not None}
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

_X_DECIMALS = {"spectroscopy": 6, "rabi": 4, "ramsey": 4, "quick_check": 4, "readout_check": 4}


def _experiment_summary(r: Result) -> dict:
    nd = _X_DECIMALS.get(r.kind, 4)
    out = {"experiment_id": r.id, "kind": r.kind, "sim_time": round(r.sim_time, 3),
           "cost_min": round(r.cost_min, 2), "settings": r.params,
           "x_label": r.x_label, "x": [round(v, nd) for v in r.x], "y": [round(v, 3) for v in r.y]}
    if r.kind in ("quick_check", "readout_check"):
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
    if r.kind == "spectroscopy" and f["model"] == "double_lorentzian":
        tot = (p["a1"] + p["a2"]) or 1.0
        return {"line_frequencies_ghz": [p["f1"], p["f2"]], "splitting_mhz": (p["f2"] - p["f1"]) * 1e3,
                "relative_heights": [p["a1"] / tot, p["a2"] / tot]}
    if r.kind == "spectroscopy":
        return {"frequency_ghz": p["f0"], "linewidth_hwhm_mhz": p["hwhm"] * 1e3}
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
        elif name == "readout_check":
            r = tw.readout_check()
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
        new = tw.set_params(freq=a.get("frequency"), pi_amp=a.get("pi_amp"), flux=a.get("flux_mhz"))
        return {"old": old, "new": new}
    if name == "record_decision":
        n = sum(1 for st in ctx.log.steps if st.get("tool") == "record_decision") + 1
        return {"recorded": True, "decision_id": n}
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
              model_usage: dict | None = None, thoughts: str = "") -> dict:
    step = {"run_id": ctx.run_id, "method": ctx.method, "seed": ctx.seed,
            "sim_time": ctx.twin.now(), "tool": tool, "args": args,
            "result_summary": result, "reason": reason, "plot_path": None,
            "current_params": ctx.twin.params()}
    if model_usage:
        step["model_usage"] = model_usage
    if thoughts:
        step["thoughts"] = thoughts
    return step


def brief(tool: str, result: dict) -> str:
    """One-line result for the tool-call stream."""
    if "error" in result:
        return f"rejected: {result['error']}"
    if tool in ("quick_check", "readout_check"):
        return f"P(1) = {result['p1']:.3f} ({result['cost_min']:.1f} min)"
    if tool in ("run_spectroscopy", "run_rabi", "run_ramsey"):
        return f"{result['experiment_id']}: {len(result['x'])} points ({result['cost_min']:.1f} min)"
    if tool == "fit":
        main = ", ".join(f"{k}={v:.6g}" for k, v in list(result["params"].items())[:2])
        return f"{'ok' if result['ok'] else 'suspect'}, {main}, R2={result['r2']:.3f}"
    if tool == "update_params":
        changed = {k: v for k, v in result["new"].items() if result["old"].get(k) != v}
        return "set " + (", ".join(f"{k}={v:.6g}" for k, v in changed.items()) or "nothing changed")
    if tool == "record_decision":
        return f"decision #{result['decision_id']} recorded"
    if tool == "wait":
        return f"slept {result['waited_h']:.2f} h, now t = {result['now_h']:.2f} h"
    if tool == "write_note":
        return "note saved"
    if tool == "read_log":
        return f"{len(result['steps'])} steps read"
    return "done"


def act(ctx: Context, tool: str, args: dict, reason: str = "",
        model_usage: dict | None = None, thoughts: str = "") -> Iterator[dict]:
    """Run a tool and yield its Step. Use with `result = yield from act(...)`.

    Bad calls are recorded as steps with an `error` result instead of raising,
    so the agent can see and correct them.
    """
    clean = dict(args or {})
    clean.pop("reason", None)
    base = {"run_id": ctx.run_id, "method": ctx.method, "sim_time": round(ctx.twin.now(), 4),
            "tool": tool, "args": clean, "reason": reason}
    t0 = time.time()
    if ctx.bus:
        ctx.bus.tool_started(base)
    try:
        result = dispatch(tool, clean, ctx)
    except ToolError as exc:
        result = {"error": str(exc)}
    if ctx.bus:
        ctx.bus.tool_finished(base, "error" not in result, brief(tool, result), t0)
    yield make_step(ctx, tool, clean, result, reason, model_usage, thoughts)
    return result
