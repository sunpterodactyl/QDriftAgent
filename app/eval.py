"""Evaluation grid: methods x seeds -> runs/results.csv + headline chart.

Controller layer. Every run goes through runner.start_run, so it is saved in
runs/ like any other run and replays in the UI. A completed saved run that
matches (method, model, seed, hours, profile, qubit) is reused, not re-run, so
re-running the grid after a crash or a code change to eval only costs Gemini
calls for the missing runs (pass --fresh to force new runs).

Usage:
    python app/eval.py                                  # 3 methods x seeds 1-3 x 48 h
    python app/eval.py --methods threshold fixed_schedule --seeds 1 2 3 --hours 12
    python app/eval.py --workers 3                      # agent runs in parallel
    python app/eval.py --status                         # progress of saved runs (while it runs)
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import agent
import memory
import runner
import score

RESULTS_CSV = memory.RUNS_DIR / "results.csv"
CHART_PNG = memory.RUNS_DIR / "eval_chart.png"
DEFAULT_PROFILE_NAME, DEFAULT_QUBIT = "superconducting.yaml", "Q0"


def results_path(profile: str = DEFAULT_PROFILE_NAME, qubit: str = DEFAULT_QUBIT) -> Path:
    """results.csv for the default scenario, results_<profile>_<qubit>.csv otherwise.

    Each scenario keeps its own file, so results for one profile or qubit are
    never shown for another.
    """
    if (profile, qubit) == (DEFAULT_PROFILE_NAME, DEFAULT_QUBIT):
        return RESULTS_CSV
    return memory.RUNS_DIR / f"results_{Path(profile).stem}_{qubit}.csv"


def chart_path(results: Path) -> Path:
    return results.with_name(results.name.replace("results", "eval_chart").replace(".csv", ".png"))
DEFAULT_METHODS = ["agent", "fixed_schedule", "threshold"]
DEFAULT_SEEDS = [1, 2, 3]

COLUMNS = ["method", "model", "seed", "hours", "profile", "qubit", "run_id",
           "in_spec_pct", "overhead_pct", "freq_error_mhz", "mean_recovery_h",
           "n_events_broke_spec", "n_unrecovered", "n_experiments",
           "model_calls", "prompt_tokens", "output_tokens", "wasted_recal_min",
           "detection_rate", "diagnosis_accuracy", "mean_detection_latency_h", "prediction_hit_rate", "wall_s"]


def _complete(steps: list[dict], hours: float) -> bool:
    return (bool(steps) and steps[-1].get("tool") != "error"
            and abs(steps[-1].get("sim_time", 0.0) - hours) < 1e-6)


def find_saved(method: str, seed: int, hours: float, profile: str, qubit: str,
               model: str | None) -> list[dict] | None:
    """Newest completed saved run with exactly these settings, or None."""
    for r in memory.list_runs():
        if (r["method"] == method and r["seed"] == seed and r["hours"] == hours
                and r["profile"] == profile and r["qubit"] == qubit and r.get("model") == model):
            steps = memory.load_run(r["run_id"])
            if _complete(steps, hours):
                return steps
    return None


def run_one(method: str, seed: int, hours: float, profile: str, qubit: str,
            fresh: bool = False) -> dict:
    model = agent.model_name() if method == "agent" else None
    t0 = time.time()
    steps = None if fresh else find_saved(method, seed, hours, profile, qubit, model)
    reused = steps is not None
    if steps is None:
        steps = runner.run_to_end(method, seed, hours, profile=profile, qubit=qubit)
        if not _complete(steps, hours):
            err = (steps[-1].get("result_summary") or {}).get("error", "run did not reach the horizon")
            raise RuntimeError(f"{method} seed {seed}: {err}")
    sc = score.score_run(steps)
    rec = sc["recoveries"]
    return {
        "method": method, "model": model or "", "seed": seed, "hours": hours,
        "profile": profile, "qubit": qubit, "run_id": steps[0]["run_id"],
        "in_spec_pct": round(sc["in_spec_pct"], 3), "overhead_pct": round(sc["overhead_pct"], 3),
        "freq_error_mhz": round(sc["freq_error_mhz"], 4),
        "mean_recovery_h": "" if sc["mean_recovery_h"] is None else round(sc["mean_recovery_h"], 3),
        "n_events_broke_spec": len(rec), "n_unrecovered": sum(not r["recovered"] for r in rec),
        "n_experiments": sc["n_experiments"], "model_calls": sc["model_calls"],
        "prompt_tokens": sc["prompt_tokens"], "output_tokens": sc["output_tokens"],
        "wasted_recal_min": round(sc["wasted_recal_min"], 2),
        **{k: ("" if not sc["diagnosis"] or sc["diagnosis"][k] is None else round(sc["diagnosis"][k], 3))
           for k in ("detection_rate", "diagnosis_accuracy", "mean_detection_latency_h", "prediction_hit_rate")},
        "wall_s": 0.0 if reused else round(time.time() - t0, 1),
        "_reused": reused,
    }


def run_grid(methods=DEFAULT_METHODS, seeds=DEFAULT_SEEDS, hours: float = 48.0,
             profile: str = "superconducting.yaml", qubit: str = "Q0",
             workers: int = 1, fresh: bool = False, log=print) -> list[dict]:
    """Run (or reuse) every method x seed and return one result row per run."""
    jobs = [(m, s) for m in methods for s in seeds]
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(run_one, m, s, hours, profile, qubit, fresh): (m, s) for m, s in jobs}
        for fut in as_completed(futs):
            m, s = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:  # keep the rest of the grid going
                log(f"  FAILED {m:<15} seed {s}: {exc}")
                continue
            rows.append(row)
            tag = "reused" if row.pop("_reused") else f"{row['wall_s']:.0f}s"
            log(f"  {m:<15} seed {s}: in spec {row['in_spec_pct']:5.1f}%  overhead "
                f"{row['overhead_pct']:5.2f}%  calls {row['model_calls']:<4} ({tag})")
    order = {m: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (order.get(r["method"], 99), r["seed"]))
    return rows


def write_results(rows: list[dict], path: Path = RESULTS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def read_results(path: Path = RESULTS_CSV) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    num = {c for c in COLUMNS if c not in ("method", "model", "profile", "qubit", "run_id")}
    for r in rows:
        for c in num:
            r[c] = float(r[c]) if r.get(c) not in (None, "") else None
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Mean and spread per method (the table under the headline chart)."""
    import numpy as np

    out = []
    for m in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == m]
        def stat(k):
            v = [r[k] for r in rs if r[k] is not None]
            return (float(np.mean(v)), float(np.std(v))) if v else (None, None)
        ins, ovh, ferr, rec = stat("in_spec_pct"), stat("overhead_pct"), stat("freq_error_mhz"), stat("mean_recovery_h")
        diag = {k: stat(k)[0] for k in ("detection_rate", "diagnosis_accuracy", "mean_detection_latency_h",
                                        "prediction_hit_rate", "wasted_recal_min")}
        out.append({"method": m, "model": rs[0].get("model") or "", "runs": len(rs), **diag,
                    "in_spec_mean": ins[0], "in_spec_std": ins[1],
                    "overhead_mean": ovh[0], "overhead_std": ovh[1],
                    "freq_error_mhz_mean": ferr[0], "recovery_h_mean": rec[0],
                    "unrecovered": int(sum(r["n_unrecovered"] or 0 for r in rs)),
                    "model_calls": int(sum(r["model_calls"] or 0 for r in rs)),
                    "tokens": int(sum((r["prompt_tokens"] or 0) + (r["output_tokens"] or 0) for r in rs))})
    return out


def print_status() -> None:
    """Progress of every saved run (safe to call while an eval is running)."""
    import os

    runs = memory.list_runs()
    if not runs:
        print("no runs in", memory.RUNS_DIR)
        return
    now = time.time()
    print(f"{'run':<52}{'progress':>16}  {'last write':>11}  status")
    for r in sorted(runs, key=lambda r: r["run_id"]):
        steps = memory.load_run(r["run_id"])
        last, hours = steps[-1], r.get("hours") or 0
        t = last.get("sim_time", 0.0)
        age = now - os.path.getmtime(memory.RUNS_DIR / f"{r['run_id']}.jsonl")
        if last.get("tool") == "error":
            state = "ERROR: " + (last.get("result_summary") or {}).get("error", "")[:80]
        elif hours and t >= hours - 1e-6:
            state = "done"
        else:
            state = "running" if age < 180 else "stalled? (no write for 3+ min)"
        print(f"{r['run_id'][:51]:<52}{t:>7.1f} / {hours:<5g} h  {age:>8.0f} s  {state}")
    files = sorted(p.name for p in memory.RUNS_DIR.glob("results*.csv"))
    print("results files:", ", ".join(files) if files else "none yet (written when a grid finishes)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the evaluation grid.")
    ap.add_argument("--status", action="store_true", help="show progress of saved runs and exit")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=list(runner.POLICIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--profile", default="superconducting.yaml")
    ap.add_argument("--qubit", default="Q0")
    ap.add_argument("--workers", type=int, default=1, help="parallel runs (useful for agent runs)")
    ap.add_argument("--fresh", action="store_true", help="ignore matching saved runs")
    ap.add_argument("--out", default=None, help="results file (default: one per profile/qubit)")
    args = ap.parse_args(argv)
    if args.status:
        print_status()
        return

    if "agent" in args.methods:
        ok, info = runner.agent_available()
        if not ok:
            raise SystemExit(f"agent requested but {info}")
        print(f"agent model: {info}")
    print(f"grid: {args.methods} x seeds {args.seeds} x {args.hours:g} h on {args.profile}/{args.qubit}")
    rows = run_grid(args.methods, args.seeds, args.hours, args.profile, args.qubit,
                    args.workers, args.fresh)
    out = write_results(rows, Path(args.out) if args.out else results_path(args.profile, args.qubit))
    print(f"wrote {out}")

    import plots

    chart = chart_path(out)
    plots.plot_eval(rows).savefig(chart, dpi=150)
    print(f"wrote {chart}\n")
    print(f"{'method':<16}{'in spec %':>14}{'overhead %':>14}{'freq err MHz':>14}{'recovery h':>12}{'calls':>8}")
    for s in summarise(rows):
        rec = "-" if s["recovery_h_mean"] is None else f"{s['recovery_h_mean']:.2f}"
        print(f"{s['method']:<16}{s['in_spec_mean']:>8.1f} ±{s['in_spec_std']:4.1f}"
              f"{s['overhead_mean']:>8.2f} ±{s['overhead_std']:4.2f}{s['freq_error_mhz_mean']:>14.3f}"
              f"{rec:>12}{s['model_calls']:>8}")


if __name__ == "__main__":
    main()
