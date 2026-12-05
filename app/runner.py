"""Runner: the only entry point the view (app.py) may call (rule 8).

* Runs:     POLICIES, start_run (live, yields Steps), replay_run, run_report
* Chat:     chat (operator questions to the agent about a run)
* Explorer: explore_twin, calibrate_once, device_view (developer views)

Truth exposure: hidden truth reaches Steps only through score.annotate, and
reaches the view only through run_report and the explorer functions (for
display and replay). Nothing returned here is ever fed back to a policy;
the chat gets memory.public() steps.

CLI:
    python app/runner.py preview --seed 1 --hours 48 --at 8    # PNGs to runs/preview/
    python app/runner.py run --method fixed_schedule --seed 1 --hours 12
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

import numpy as np

import agent
import baselines
import fitting
import memory
import score
from bus import EventBus
from tools import Context, make_step
from twin import DEFAULT_PROFILE, device_layout, load_profile, make_twin, qubit_ids

ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT / "profiles"
RUNS_DIR = memory.RUNS_DIR
MAX_STEPS = 5000  # safety stop for a runaway policy

POLICIES = {
    "agent": agent.run_agent,
    "fixed_schedule": baselines.fixed_schedule,
    "threshold": baselines.threshold_policy,
}
METHOD_LABELS = {"agent": "Gemini agent", "fixed_schedule": "Fixed schedule (every 4 h)",
                 "threshold": "Threshold trigger (P1 < 0.9)"}


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------


def list_profiles() -> list[str]:
    return sorted(p.name for p in PROFILES_DIR.glob("*.yaml"))


def _profile(profile: str | None) -> dict:
    return load_profile(PROFILES_DIR / profile if profile else DEFAULT_PROFILE)


def profile_qubits(profile: str | None = None) -> list[str]:
    return qubit_ids(_profile(profile))


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------


def agent_available() -> tuple[bool, str]:
    """Whether a Gemini key is configured (does not call the API)."""
    import os

    if agent.cache_only():
        return True, f"{agent.model_name()} (cache only: no live Gemini calls)"
    if (os.environ.get("GEMINI_API_KEY") or "").strip():
        return True, agent.model_name()
    return False, "GEMINI_API_KEY is not set"


def start_run(method: str, seed: int, hours: float, profile: str | None = None,
              qubit: str | None = None, persist: bool = True, model=None,
              on_tool_event=None, **policy_kwargs) -> Iterator[dict]:
    """Run a policy live. Yields each Step (with truth_at_step) as it happens.

    Steps are appended to runs/<run_id>.jsonl as they are produced. If the
    model fails mid-run, an `error` step is yielded and the run stops.
    `on_tool_event(event)` is subscribed to the run's event bus and receives
    each tool call as it starts and finishes (see bus.py).
    """
    if method not in POLICIES:
        raise ValueError(f"unknown method {method!r}; choose from {list(POLICIES)}")
    prof_name = profile or DEFAULT_PROFILE.name
    twin = make_twin(_profile(profile), seed, qubit)
    model_id = None
    if method == "agent":
        model_id = agent.model_name() if model is None else getattr(model, "model", "custom")
    run_id = memory.new_run_id(method if not model_id else f"agent-{model_id}", seed, hours, twin.qubit)
    log = memory.RunLog(run_id, method, seed, persist=persist)
    ctx = Context(twin=twin, log=log, notebook=memory.Notebook(), run_id=run_id,
                  method=method, seed=int(seed), hours=float(hours), bus=EventBus())
    if on_tool_event is not None:
        ctx.bus.subscribe(on_tool_event)

    def emit(step: dict) -> dict:
        step["truth_at_step"] = score.annotate(twin)
        log.append(step)
        return step

    yield emit(make_step(ctx, "start", {"method": method, "hours": float(hours), "profile": prof_name,
                                        "qubit": twin.qubit, **({"model": model_id} if model_id else {}),
                                        **policy_kwargs},
                         {"instrument": twin.instrument()}))
    if method == "agent":
        policy = agent.run_agent(ctx, model)
    else:
        policy = POLICIES[method](ctx, **policy_kwargs)
    try:
        for i, step in enumerate(policy):
            yield emit(step)
            if i >= MAX_STEPS:
                break
    except agent.AgentError as exc:
        yield emit(make_step(ctx, "error", {}, {"error": str(exc)}, "run stopped: model unavailable"))


def run_to_end(method: str, seed: int, hours: float, **kw) -> list[dict]:
    return list(start_run(method, seed, hours, **kw))


def replay_run(run_id: str) -> Iterator[dict]:
    """Yield the saved Steps of a run, in order, for the same view path as live."""
    yield from memory.load_run(run_id)


def replay_stream(run_id: str, on_tool_event=None, delay_s: float = 0.15) -> Iterator[dict]:
    """Play a saved run back as if live: no Gemini, no cache, same on any machine.

    Each saved tool call is re-published on an event bus (started, a short
    pause, finished) before its Step is yielded, so the live view streams it
    exactly like a new run.
    """
    import time

    from tools import brief

    bus = EventBus()
    if on_tool_event is not None:
        bus.subscribe(on_tool_event)
    prev_t = 0.0
    for s in memory.load_run(run_id):
        if s.get("tool") not in ("start", "error"):
            rs = s.get("result_summary") or {}
            base = {"run_id": s.get("run_id"), "method": s.get("method"), "sim_time": round(prev_t, 4),
                    "tool": s["tool"], "args": s.get("args", {}), "reason": s.get("reason", ""), "replay": True}
            t0 = time.time()
            bus.tool_started(base)
            time.sleep(delay_s)
            try:
                summary = brief(s["tool"], rs)
            except (KeyError, TypeError, ValueError):
                summary = "done"
            bus.tool_finished(base, "error" not in rs, summary, t0)
        prev_t = s.get("sim_time", prev_t)
        yield s


def load_steps(run_id: str) -> list[dict]:
    return memory.load_run(run_id)


def list_runs() -> list[dict]:
    return memory.list_runs()


def run_card(run_id: str) -> dict:
    """Summary for the past-sessions list: settings, length reached, headline score."""
    steps = memory.load_run(run_id)
    a = steps[0].get("args", {}) if steps else {}
    card = {"run_id": run_id, "method": a.get("method"), "model": a.get("model"),
            "seed": steps[0].get("seed") if steps else None, "hours": a.get("hours"),
            "profile": a.get("profile"), "qubit": a.get("qubit"), "n_steps": len(steps),
            "reached_h": steps[-1].get("sim_time", 0.0) if steps else 0.0,
            "error": steps[-1].get("tool") == "error" if steps else False,
            "in_spec_pct": None, "overhead_pct": None}
    if steps and steps[0].get("tool") == "start" and a.get("hours"):
        try:
            sc = score.score_run(steps)
            card.update(in_spec_pct=sc["in_spec_pct"], overhead_pct=sc["overhead_pct"])
        except Exception:  # a malformed or truncated log should not break the list
            pass
    return card


def run_report(steps: list[dict]) -> dict:
    """Score and truth-vs-estimate timeline (reveals truth: end of run / replay only)."""
    return {"score": score.score_run(steps), "timeline": score.timeline(steps)}


def live_timeline(steps: list[dict]) -> dict:
    """Truth vs estimate up to the latest step (for drawing a run in progress)."""
    return score.timeline(steps, until=steps[-1]["sim_time"])


def decisions_of(steps: list[dict]) -> list[dict]:
    """The agent's record_decision cards with prediction outcomes (no truth)."""
    return memory.decisions(steps)


def thoughts_before(steps: list[dict], step: dict) -> str:
    """Gemini's thought summary for the model turn that produced `step`."""
    idx = next((i for i, s in enumerate(steps) if s is step), None)
    if idx is None:
        return step.get("thoughts", "")
    for s in reversed(steps[: idx + 1]):
        if s.get("thoughts"):
            return s["thoughts"]
        if s.get("tool") == "wait" and s is not step:
            break
    return ""


def notebook_of(steps: list[dict]) -> list[dict]:
    return memory.Notebook.from_steps(steps).read()


# --------------------------------------------------------------------------
# Evaluation and comparison (read saved runs / results.csv)
# --------------------------------------------------------------------------


def eval_results(profile: str = "superconducting.yaml", qubit: str = "Q0") -> dict:
    """Evaluation rows and per-method summary for one scenario (profile + qubit)."""
    import eval as ev  # local import: eval.py imports this module

    path = ev.results_path(profile, qubit)
    rows = [r for r in ev.read_results(path) if (r["profile"], r["qubit"]) == (profile, qubit)]
    return {"rows": rows, "summary": ev.summarise(rows) if rows else [],
            "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)}


def _variant(r: dict) -> str:
    """One comparable 'method' per saved run: agent runs are split by model."""
    return f"agent:{r.get('model')}" if r["method"] == "agent" else r["method"]


def compare_groups() -> list[dict]:
    """(seed, hours, profile, qubit) settings that have saved runs, with the methods present."""
    groups: dict[tuple, set] = {}
    for r in memory.list_runs():
        if r.get("hours") is None:
            continue
        key = (r["seed"], r["hours"], r["profile"], r["qubit"])
        groups.setdefault(key, set()).add(_variant(r))
    out = [{"seed": k[0], "hours": k[1], "profile": k[2], "qubit": k[3], "variants": sorted(v)}
           for k, v in groups.items()]
    return sorted(out, key=lambda g: (-len(g["variants"]), g["seed"], -g["hours"]))


def compare_runs(seed: int, hours: float, profile: str, qubit: str) -> list[dict]:
    """Newest saved run of each method (agent split by model) for one setting.

    Returns [{method, model, run_id, steps, score, timeline}] (reveals truth).
    """
    newest: dict[str, dict] = {}
    for r in memory.list_runs():  # newest first
        if (r["seed"], r["hours"], r["profile"], r["qubit"]) == (seed, hours, profile, qubit):
            newest.setdefault(_variant(r), r)
    order = {"agent": 0, "threshold": 1, "fixed_schedule": 2}
    out = []
    for r in sorted(newest.values(), key=lambda r: (order.get(r["method"], 9), r.get("model") or "")):
        steps = memory.load_run(r["run_id"])
        rep = run_report(steps)
        out.append({"method": r["method"], "model": r.get("model"), "run_id": r["run_id"],
                    "steps": steps, "score": rep["score"], "timeline": rep["timeline"]})
    return out


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------


def chat(question: str, history: list[dict], run_id: str | None = None,
         steps: list[dict] | None = None) -> tuple[str, dict]:
    """Ask the agent about a run (saved by id, or the in-memory steps of a live one).

    The agent only sees truth-free steps and its notebook.
    """
    if steps is None and run_id:
        steps = memory.load_run(run_id)
    steps = [memory.public(s) for s in (steps or [])]
    nb = memory.Notebook.from_steps(steps).as_text(last=None) if steps else ""
    return agent.chat(question, history, steps, nb)


def list_chats() -> list[dict]:
    return memory.list_chats()


def load_chat(chat_id: str) -> dict:
    return memory.load_chat(chat_id)


def chat_turn(question: str, chat_id: str | None = None, run_id: str | None = None) -> dict:
    """Ask the agent one question inside a saved conversation.

    Starts a new chat (about `run_id`, or general) when chat_id is None. The
    question and answer are saved only if the agent answers, so a failed call
    leaves no half-finished turn. Returns the updated chat.
    """
    convo = memory.load_chat(chat_id) if chat_id else memory.new_chat(run_id)
    history = [{"role": m["role"], "content": m["content"]} for m in convo["messages"]]
    answer, usage = chat(question, history, run_id=convo["run_id"])
    convo["messages"] += [{"role": "user", "content": question.strip()},
                          {"role": "assistant", "content": answer, "usage": usage}]
    if convo["title"] == "New chat":
        q = " ".join(question.split())
        convo["title"] = q[:60] + ("…" if len(q) > 60 else "")
    return memory.save_chat(convo)


# --------------------------------------------------------------------------
# Explorer (developer views; reveal truth)
# --------------------------------------------------------------------------


def explore_twin(seed: int, hours: float, profile: str | None = None,
                 step_min: float = 5.0, qubit: str | None = None) -> dict:
    """Hidden trajectory of a qubit with no calibration updates.

    `series` holds t, f_q_ghz, pi_amp, t1_us, t2_us and fidelity_frozen (the
    starting calibration's fidelity if nobody ever recalibrates).
    """
    twin = make_twin(_profile(profile), seed, qubit)
    p0 = twin.params()
    ts = np.arange(0.0, hours + 1e-9, step_min / 60.0)
    rows = [twin.truth_at(t) for t in ts]
    series = {k: [r[k] for r in rows] for k in ("t", "f_q_ghz", "pi_amp", "t1_us", "t2_us")}
    series["fidelity_frozen"] = [twin.fidelity_at(t, p0["freq_ghz"], p0["pi_amp"]) for t in ts]
    return {
        "qubit": twin.qubit,
        "series": series,
        "events": [e for e in twin.events() if e["t"] <= hours],
        "initial_params": p0,
        "threshold": twin.instrument()["spec"]["fidelity_threshold"],
        "instrument": twin.instrument(),
        "f_ref_ghz": twin.profile["truth"]["f_q_ghz"],
    }


def device_view(seed: int, hour: float, profile: str | None = None) -> dict:
    """Per-qubit state at `hour` for the device graph (no recalibration).

    Nodes: id, pos, true f_q, fidelity of the starting calibration, in-spec,
    T1 and events so far. Edges: couplers with the detuning between the pair.
    """
    prof = _profile(profile)
    layout = device_layout(prof)
    nodes = {}
    for q in layout["qubits"]:
        tw = make_twin(prof, seed, q["id"])
        p0 = tw.params()
        tr = tw.truth_at(hour)
        fid = tw.fidelity_at(hour, p0["freq_ghz"], p0["pi_amp"])
        thr = tw.instrument()["spec"]["fidelity_threshold"]
        evs = [e for e in tw.events() if e["t"] <= hour]
        nodes[q["id"]] = {"id": q["id"], "pos": q["pos"], "f_q_ghz": tr["f_q_ghz"],
                          "freq_error_mhz": (p0["freq_ghz"] - tr["f_q_ghz"]) * 1e3,
                          "pi_amp_error_pct": 100 * (p0["pi_amp"] / tr["pi_amp"] - 1),
                          "t1_us": tr["t1_us"], "fidelity": fid, "in_spec": fid >= thr,
                          "n_jumps": sum(e["kind"] == "freq_jump" for e in evs),
                          "n_t1_drops": sum(e["kind"] == "t1_drop" for e in evs)}
    edges = [{"a": a, "b": b, "detuning_mhz": abs(nodes[a]["f_q_ghz"] - nodes[b]["f_q_ghz"]) * 1e3}
             for a, b in layout["couplers"] if a in nodes and b in nodes]
    return {"nodes": list(nodes.values()), "edges": edges, "hour": hour,
            "threshold": prof["spec"]["fidelity_threshold"]}


def calibrate_once(seed: int, at_hour: float, profile: str | None = None,
                   spec_span_mhz: float = 10.0, spec_points: int = 101,
                   rabi_max_amp: float = 1.2, rabi_points: int = 61,
                   ramsey_max_wait: float = 4.0, ramsey_points: int = 81,
                   ramsey_detuning_mhz: float = 2.0, apply: bool = True,
                   qubit: str | None = None) -> dict:
    """Spectroscopy -> Rabi -> Ramsey at `at_hour`, fitting each (manual walkthrough)."""
    twin = make_twin(_profile(profile), seed, qubit)
    twin.advance(at_hour)
    before = {"params": twin.params(), "fidelity": twin.fidelity_now(), "truth": twin.truth()}
    steps = []

    def record(result, model):
        f = fitting.fit(model, result.x, result.y)
        steps.append({"result": result.to_dict(), "fit": f, "truth": twin.truth_at(result.sim_time),
                      "params_used": twin.params()})
        return f

    centre = twin.params()["freq_ghz"]
    half = spec_span_mhz / 2e3
    r = twin.spectroscopy(centre - half, centre + half, spec_points)
    f = record(r, "lorentzian")
    if apply and f["ok"]:
        twin.set_params(freq=f["params"]["f0"])

    r = twin.rabi(rabi_max_amp, rabi_points)
    f = record(r, "rabi")
    if apply and f["ok"]:
        twin.set_params(pi_amp=f["params"]["pi_amp"])

    r = twin.ramsey(ramsey_max_wait, ramsey_points, ramsey_detuning_mhz)
    f = record(r, "ramsey")
    if f["ok"]:
        correction_ghz = (f["params"]["freq"] - ramsey_detuning_mhz) * 1e-3
        steps[-1]["freq_estimate_ghz"] = r.params["drive_freq_ghz"] + correction_ghz
        if apply:
            twin.set_params(freq=steps[-1]["freq_estimate_ghz"])

    after = {"params": twin.params(), "fidelity": twin.fidelity_now(), "truth": twin.truth()}
    return {"steps": steps, "before": before, "after": after,
            "elapsed_min": sum(s["result"]["cost_min"] for s in steps),
            "threshold": twin.instrument()["spec"]["fidelity_threshold"]}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _cli_preview(args) -> None:
    import plots

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = explore_twin(args.seed, args.hours, args.profile, qubit=args.qubit)
    plots.plot_truth(ex["series"], ex["events"], ex["threshold"], ex["f_ref_ghz"]).savefig(
        out / f"truth_seed{args.seed}.png", dpi=130)
    print(f"seed {args.seed} {ex['qubit']}: {len(ex['events'])} events in {args.hours:g} h")
    for e in ex["events"]:
        print(f"  {e['kind']:<9} t={e['t']:6.2f} h  magnitude={e['magnitude']:+.2f}")
    cal = calibrate_once(args.seed, args.at, args.profile, qubit=args.qubit)
    for s in cal["steps"]:
        r = s["result"]
        plots.plot_result(r, s["fit"], s["truth"]).savefig(
            out / f"{r['kind']}_seed{args.seed}_t{args.at:g}.png", dpi=130)
        print(f"  {r['kind']:<12} ok={s['fit']['ok']!s:<5} {s['fit']['message']}")
    print(f"fidelity at t={args.at:g} h: {cal['before']['fidelity']:.4f} -> "
          f"{cal['after']['fidelity']:.4f}  ({cal['elapsed_min']:.1f} min of measurement)")
    print(f"plots written to {out}")


def _cli_run(args) -> None:
    steps = []
    for s in start_run(args.method, args.seed, args.hours, args.profile, args.qubit):
        steps.append(s)
        if args.verbose:
            print(f"t={s['sim_time']:6.2f} h  {s['tool']:<16} {s.get('reason', '')}")
        if s["tool"] == "error":
            print("ERROR:", s["result_summary"]["error"])
    sc = run_report(steps)["score"]
    print(f"run {steps[0]['run_id']}: {len(steps)} steps")
    print(f"  in spec {sc['in_spec_pct']:.1f}%  overhead {sc['overhead_pct']:.1f}%  "
          f"freq error {sc['freq_error_mhz']:.3f} MHz  mean recovery {sc['mean_recovery_h']}  "
          f"model calls {sc['model_calls']}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Keep It Calibrated runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preview", help="plot the twin and one calibration pass")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hours", type=float, default=48.0)
    p.add_argument("--at", type=float, default=8.0)
    p.add_argument("--profile", default=None)
    p.add_argument("--qubit", default=None)
    p.add_argument("--out", default=str(RUNS_DIR / "preview"))
    r = sub.add_parser("run", help="run a policy and print its score")
    r.add_argument("--method", choices=list(POLICIES), default="fixed_schedule")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--hours", type=float, default=12.0)
    r.add_argument("--profile", default=None)
    r.add_argument("--qubit", default=None)
    r.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    (_cli_preview if args.cmd == "preview" else _cli_run)(args)


if __name__ == "__main__":
    main()
