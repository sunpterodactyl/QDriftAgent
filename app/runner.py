"""Runner: the only entry point the view (app.py) may call.

So far this holds the twin-explorer functions used to look at the simulation
(hidden-truth trajectory + a manual calibration pass). POLICIES, start_run and
replay_run arrive with baselines.py / agent.py.

Truth exposure: explore_twin and calibrate_once return hidden truth. That is
for the developer view and replay only. Never pass these return values to a
policy.

CLI:
    python app/runner.py --seed 1 --hours 48 --at 8      # writes PNGs to runs/preview/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import fitting
from twin import DEFAULT_PROFILE, Twin, load_profile

ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT / "profiles"
RUNS_DIR = ROOT / "runs"


def list_profiles() -> list[str]:
    return sorted(p.name for p in PROFILES_DIR.glob("*.yaml"))


def _profile(profile: str | None) -> dict:
    return load_profile(PROFILES_DIR / profile if profile else DEFAULT_PROFILE)


def explore_twin(seed: int, hours: float, profile: str | None = None,
                 step_min: float = 5.0) -> dict:
    """Hidden trajectory of a seed with no calibration updates (developer view).

    Returns {series, events, initial_params, threshold, instrument}. `series`
    holds t, f_q_ghz, pi_amp, t1_us, t2_us and fidelity_frozen (fidelity of the
    starting calibration if nobody ever recalibrates).
    """
    twin = Twin(_profile(profile), seed)
    p0 = twin.params()
    ts = np.arange(0.0, hours + 1e-9, step_min / 60.0)
    rows = [twin.truth_at(t) for t in ts]
    series = {k: [r[k] for r in rows] for k in ("t", "f_q_ghz", "pi_amp", "t1_us", "t2_us")}
    series["fidelity_frozen"] = [twin.fidelity_at(t, p0["freq_ghz"], p0["pi_amp"]) for t in ts]
    return {
        "series": series,
        "events": [e for e in twin.events() if e["t"] <= hours],
        "initial_params": p0,
        "threshold": twin.instrument()["spec"]["fidelity_threshold"],
        "instrument": twin.instrument(),
        "f_ref_ghz": twin.profile["truth"]["f_q_ghz"],
    }


def calibrate_once(seed: int, at_hour: float, profile: str | None = None,
                   spec_span_mhz: float = 10.0, spec_points: int = 101,
                   rabi_max_amp: float = 1.2, rabi_points: int = 61,
                   ramsey_max_wait: float = 4.0, ramsey_points: int = 81,
                   ramsey_detuning_mhz: float = 2.0, apply: bool = True) -> dict:
    """Run spectroscopy -> Rabi -> Ramsey at `at_hour` and fit each one.

    This is a manual walkthrough of one full calibration, for looking at the
    curves. When `apply` is set, each fit that comes back ok updates the
    params before the next experiment. Returns the experiments, fits, truth at
    each experiment and fidelity before/after.
    """
    twin = Twin(_profile(profile), seed)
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
        # Fringe = extra + (f_q - f_drive), assuming |error| < extra detuning.
        correction_ghz = (f["params"]["freq"] - ramsey_detuning_mhz) * 1e-3
        steps[-1]["freq_estimate_ghz"] = r.params["drive_freq_ghz"] + correction_ghz
        if apply:
            twin.set_params(freq=steps[-1]["freq_estimate_ghz"])

    after = {"params": twin.params(), "fidelity": twin.fidelity_now(), "truth": twin.truth()}
    return {"steps": steps, "before": before, "after": after,
            "elapsed_min": sum(s["result"]["cost_min"] for s in steps),
            "threshold": twin.instrument()["spec"]["fidelity_threshold"]}


def main(argv: list[str] | None = None) -> None:
    import plots

    ap = argparse.ArgumentParser(description="Preview the digital twin without the UI.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--at", type=float, default=8.0, help="hour to run a calibration pass at")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=str(RUNS_DIR / "preview"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = explore_twin(args.seed, args.hours, args.profile)
    plots.plot_truth(ex["series"], ex["events"], ex["threshold"], ex["f_ref_ghz"]).savefig(
        out / f"truth_seed{args.seed}.png", dpi=130)
    print(f"seed {args.seed}: {len(ex['events'])} events in {args.hours:g} h")
    for e in ex["events"]:
        print(f"  {e['kind']:<9} t={e['t']:6.2f} h  magnitude={e['magnitude']:+.2f}")

    cal = calibrate_once(args.seed, args.at, args.profile)
    for s in cal["steps"]:
        r = s["result"]
        plots.plot_result(r, s["fit"], s["truth"]).savefig(
            out / f"{r['kind']}_seed{args.seed}_t{args.at:g}.png", dpi=130)
        print(f"  {r['kind']:<12} ok={s['fit']['ok']!s:<5} {s['fit']['message']}")
    print(f"fidelity at t={args.at:g} h: {cal['before']['fidelity']:.4f} -> "
          f"{cal['after']['fidelity']:.4f}  ({cal['elapsed_min']:.1f} min of measurement)")
    print(f"plots written to {out}")


if __name__ == "__main__":
    main()
