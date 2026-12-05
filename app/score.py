"""Metrics against hidden truth. Model layer; one of two modules that may read truth.

Because the twin's hidden trajectory is a pure function of (profile, seed,
qubit), the scorer rebuilds it from the run's start step and evaluates the
true fidelity on a fixed grid, using whichever params were in effect at each
moment. In-spec time is therefore integrated over the whole run, not sampled
only when the policy happened to act.

Metric definitions (fixed in advance, see AGENT.md):
  in-spec %        share of time with true pi-pulse fidelity >= threshold
  overhead %       share of time spent measuring
  recovery (h)     event onset -> back in spec (only events that broke spec)
  freq error MHz   mean |estimate - true f_q|
  wasted recal min minutes of sweeps (spectroscopy/Rabi/Ramsey) started while the
                   qubit was already in spec (e.g. chasing a readout false alarm)

Diagnosis metrics (agent only; from record_decision steps). Fixed before any
run on the faults profile:
  An event counts if it is observable: freq_jump, noise_burst, readout_drift or
  tls_defect (t1_drop barely moves fidelity and is excluded), and the policy
  measured something during [onset, onset + max(duration, 2 h)].
  Window for judging the agent: [onset, onset + duration + 2 h].
  detected   any non-"healthy" hypothesis recorded in the window
  latency    hours from onset to that first non-healthy hypothesis
  correct    the LAST non-healthy hypothesis in the window matches the event:
             freq_jump -> frequency_jump, noise_burst -> transient_noise,
             readout_drift -> readout_degradation, tls_defect -> tls_defect
  prediction hit rate: share of decisions with expect_p1_min whose next
             quick_check read at least that value
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from twin import DEFAULT_PROFILE, Event, Twin, load_profile, make_twin

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"
GRID_MIN = 5.0  # evaluation grid (minutes)


def annotate(twin: Twin) -> dict:
    """truth_at_step for a step record (scorer and replay only)."""
    tr = twin.truth()
    fid = twin.fidelity_now()
    thr = twin.profile["spec"]["fidelity_threshold"]
    return {"f_q_ghz": tr["f_q_ghz"], "pi_amp": tr["pi_amp"], "t1_us": tr["t1_us"],
            "t2_us": tr["t2_us"], "fidelity": fid, "in_spec": fid >= thr,
            "active_events": [e["kind"] for e in twin.events() if Event(**e).active(twin.now())]}


def _start(steps: list[dict]) -> dict:
    if not steps or steps[0].get("tool") != "start":
        raise ValueError("run has no start step")
    return steps[0]


def _twin_for(steps: list[dict]) -> Twin:
    a = _start(steps)["args"]
    prof = load_profile(PROFILES_DIR / a["profile"]) if a.get("profile") else load_profile(DEFAULT_PROFILE)
    return make_twin(prof, int(steps[0]["seed"]), a.get("qubit"))


def _horizon(steps: list[dict]) -> float:
    return float(_start(steps)["args"]["hours"])


def timeline(steps: list[dict], grid_min: float = GRID_MIN, until: float | None = None) -> dict:
    """Truth vs estimate on a fixed grid. Scorer and replay only.

    `until` truncates the grid (for drawing a run that is still in progress).
    """
    twin = _twin_for(steps)
    hours = _horizon(steps) if until is None else min(float(until), _horizon(steps))
    t_grid = np.arange(0.0, hours + 1e-9, grid_min / 60.0)
    changes = sorted(((s["sim_time"], s["current_params"]) for s in steps if s.get("current_params")),
                     key=lambda c: c[0])
    ts = [c[0] for c in changes]
    rows = {"t": [], "f_true": [], "f_est": [], "amp_true": [], "amp_est": [], "fidelity": []}
    for t in t_grid:
        i = int(np.searchsorted(ts, t, side="right")) - 1
        p = changes[max(i, 0)][1]
        flux = p.get("flux_mhz", 0.0)
        tr = twin.truth_at(float(t), flux)
        f_s, _ = max(tr["states"], key=lambda st: st[1])   # most qubit-like state
        rows["t"].append(float(t))
        rows["f_true"].append(f_s)
        rows["f_est"].append(p["freq_ghz"])
        rows["amp_true"].append(tr["pi_amp"])
        rows["amp_est"].append(p["pi_amp"])
        rows["fidelity"].append(twin.fidelity_at(float(t), p["freq_ghz"], p["pi_amp"], flux))
    return {**rows, "events": [e for e in twin.events() if e["t"] <= hours],
            "threshold": twin.profile["spec"]["fidelity_threshold"],
            "f_ref_ghz": twin.profile["truth"]["f_q_ghz"]}


def in_spec_fraction(steps: list[dict], tl: dict | None = None) -> float:
    tl = tl or timeline(steps)
    return float(np.mean(np.asarray(tl["fidelity"]) >= tl["threshold"]))


def overhead_fraction(steps: list[dict]) -> float:
    hours = _horizon(steps)
    minutes = sum((s.get("result_summary") or {}).get("cost_min", 0.0) for s in steps)
    return float(minutes / 60.0 / hours) if hours > 0 else 0.0


def recovery_times(steps: list[dict], events: list[dict] | None = None,
                   tl: dict | None = None) -> list[dict]:
    """For each event that pushed the qubit out of spec, hours until back in spec."""
    tl = tl or timeline(steps)
    events = tl["events"] if events is None else events
    t = np.asarray(tl["t"])
    ok = np.asarray(tl["fidelity"]) >= tl["threshold"]
    hours = _horizon(steps)
    out = []
    for e in events:
        after = t >= e["t"]
        if not after.any():
            continue
        i0 = int(np.argmax(after))
        # Only events that break spec within 15 minutes count.
        window = (t >= e["t"]) & (t <= e["t"] + 0.25)
        broke = bool((~ok[window]).any()) if window.any() else False
        if not broke:
            continue
        i_out = i0 + int(np.argmax(~ok[i0:]))
        back = np.nonzero(ok[i_out:])[0]
        if back.size:
            out.append({**e, "recovery_h": float(t[i_out + back[0]] - e["t"]), "recovered": True})
        else:
            out.append({**e, "recovery_h": float(hours - e["t"]), "recovered": False})
    return out


def freq_error(steps: list[dict], tl: dict | None = None) -> float:
    tl = tl or timeline(steps)
    return float(np.mean(np.abs(np.asarray(tl["f_est"]) - np.asarray(tl["f_true"]))) * 1e3)


EVENT_HYPOTHESIS = {"freq_jump": "frequency_jump", "noise_burst": "transient_noise",
                    "readout_drift": "readout_degradation", "tls_defect": "tls_defect"}
SWEEP_TOOLS = ("run_spectroscopy", "run_rabi", "run_ramsey")
MEASURE_TOOLS = SWEEP_TOOLS + ("quick_check", "readout_check")


def wasted_recal_minutes(steps: list[dict]) -> float:
    """Sweep minutes started while the true fidelity was already in spec."""
    twin = _twin_for(steps)
    thr = twin.profile["spec"]["fidelity_threshold"]
    total = 0.0
    for s in steps:
        rs = s.get("result_summary") or {}
        if s.get("tool") not in SWEEP_TOOLS or "error" in rs:
            continue
        p = s["current_params"]
        if twin.fidelity_at(rs["sim_time"], p["freq_ghz"], p["pi_amp"], p.get("flux_mhz", 0.0)) >= thr:
            total += rs.get("cost_min", 0.0)
    return total


def diagnosis(steps: list[dict]) -> dict:
    """How well the agent's recorded hypotheses matched the hidden events."""
    from memory import decisions

    decs = decisions(steps)
    horizon = _horizon(steps)
    twin = _twin_for(steps)
    measured_at = [s["sim_time"] for s in steps if s.get("tool") in MEASURE_TOOLS]
    rows = []
    for e in twin.events():
        if e["kind"] not in EVENT_HYPOTHESIS or e["t"] > horizon:
            continue
        seen_end = e["t"] + max(e["duration_h"], 2.0)
        if not any(e["t"] <= t <= seen_end for t in measured_at):
            continue                                      # nobody looked: not observable
        end = e["t"] + e["duration_h"] + 2.0
        hyps = [d for d in decs if e["t"] <= d["sim_time"] <= end and d["hypothesis"] != "healthy"]
        rows.append({"kind": e["kind"], "t": e["t"], "detected": bool(hyps),
                     "latency_h": (hyps[0]["sim_time"] - e["t"]) if hyps else None,
                     "final_hypothesis": hyps[-1]["hypothesis"] if hyps else None,
                     "correct": bool(hyps) and hyps[-1]["hypothesis"] == EVENT_HYPOTHESIS[e["kind"]]})
    preds = [d for d in decs if d["prediction_hit"] is not None]
    lat = [r["latency_h"] for r in rows if r["latency_h"] is not None]
    return {
        "events": rows, "n_decisions": len(decs),
        "detection_rate": (sum(r["detected"] for r in rows) / len(rows)) if rows else None,
        "diagnosis_accuracy": (sum(r["correct"] for r in rows) / len(rows)) if rows else None,
        "mean_detection_latency_h": float(np.mean(lat)) if lat else None,
        "prediction_hit_rate": (sum(d["prediction_hit"] for d in preds) / len(preds)) if preds else None,
        "n_predictions_checked": len(preds),
    }


def score_run(steps: list[dict]) -> dict:
    tl = timeline(steps)
    rec = recovery_times(steps, tl=tl)
    usage = [s.get("model_usage") or {} for s in steps]
    diag = diagnosis(steps) if any(s.get("tool") == "record_decision" for s in steps) else None
    return {
        "wasted_recal_min": wasted_recal_minutes(steps),
        "diagnosis": diag,
        "hours": _horizon(steps),
        "in_spec_pct": 100.0 * in_spec_fraction(steps, tl),
        "overhead_pct": 100.0 * overhead_fraction(steps),
        "freq_error_mhz": freq_error(steps, tl),
        "recoveries": rec,
        "mean_recovery_h": float(np.mean([r["recovery_h"] for r in rec])) if rec else None,
        "n_experiments": sum(1 for s in steps if (s.get("result_summary") or {}).get("cost_min")),
        "model_calls": sum(u.get("calls", 0) for u in usage),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "output_tokens": sum(u.get("output_tokens", 0) for u in usage),
    }
