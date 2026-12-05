"""Plot helpers (view layer). Pure functions: data in, matplotlib Figure out.

Nothing here touches the twin or Gemini; callers pass in plain data.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fitting  # noqa: E402

DATA_COLOR = "#2a6fdb"
FIT_COLOR = "#e4572e"
TRUTH_COLOR = "#222222"
EST_COLOR = "#2a6fdb"
EVENT_COLORS = {"freq_jump": "#e4572e", "t1_drop": "#9b59b6"}


def _get(obj: Any, key: str):
    return obj[key] if isinstance(obj, Mapping) else getattr(obj, key)


def plot_result(result, fit: Mapping | None = None, truth: Mapping | None = None):
    """Sweep data, optional fit curve and (debug only) a truth marker."""
    kind = _get(result, "kind")
    x = np.asarray(_get(result, "x"))
    y = np.asarray(_get(result, "y"))
    fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
    ax.plot(x, y, "o", ms=3.5, color=DATA_COLOR, alpha=0.8, label="data")

    if fit and fit.get("params"):
        fn, names = fitting.MODELS[fit["model"]]
        xs = np.linspace(x.min(), x.max(), 800)
        ax.plot(xs, fn(xs, *[fit["params"][n] for n in names]), color=FIT_COLOR, lw=1.8,
                label=f"fit ({'ok' if fit.get('ok') else 'suspect'})")

    if truth:
        if kind == "spectroscopy":
            ax.axvline(truth["f_q_ghz"], color=TRUTH_COLOR, ls="--", lw=1, label="true f_q")
        elif kind == "rabi":
            ax.axvline(truth["pi_amp"], color=TRUTH_COLOR, ls="--", lw=1, label="true pi amp")

    title = {"spectroscopy": "Qubit spectroscopy", "rabi": "Rabi (amplitude sweep)",
             "ramsey": "Ramsey"}.get(kind, kind)
    ax.set_title(f"{title}  ·  {_get(result, 'id')}  ·  t = {_get(result, 'sim_time'):.2f} h",
                 fontsize=10)
    ax.set_xlabel(_get(result, "x_label") or "x")
    ax.set_ylabel(_get(result, "y_label") or "P(1)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    return fig


def _mark_events(ax, events: Iterable[Mapping], hours: float):
    for e in events:
        if e["t"] > hours:
            continue
        c = EVENT_COLORS.get(e["kind"], "grey")
        if e["kind"] == "t1_drop":
            ax.axvspan(e["t"], min(e["t"] + e["duration_h"], hours), color=c, alpha=0.12, lw=0)
        else:
            ax.axvline(e["t"], color=c, ls=":", lw=1.2)


def plot_truth(series: Mapping[str, Iterable[float]], events: Iterable[Mapping],
               threshold: float, f_ref_ghz: float):
    """Hidden trajectory: f_q, pi amp, T1 and the fidelity of a frozen calibration.

    `series` has keys t, f_q_ghz, pi_amp, t1_us, fidelity_frozen.
    """
    events = list(events)
    t = np.asarray(series["t"])
    hours = float(t.max()) if t.size else 0.0
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(t, (np.asarray(series["f_q_ghz"]) - f_ref_ghz) * 1e3, color=TRUTH_COLOR, lw=1.2)
    ax.set_ylabel(f"f_q − {f_ref_ghz:.4f} GHz\n(MHz)")

    axes[1].plot(t, series["pi_amp"], color=TRUTH_COLOR, lw=1.2)
    axes[1].set_ylabel("true π amp")

    axes[2].plot(t, series["t1_us"], color=TRUTH_COLOR, lw=1.2)
    axes[2].set_ylabel("T1 (µs)")

    ax = axes[3]
    fid = np.asarray(series["fidelity_frozen"])
    ax.plot(t, fid, color=EST_COLOR, lw=1.2, label="fidelity, never recalibrated")
    ax.axhline(threshold, color=FIT_COLOR, ls="--", lw=1, label=f"spec ({threshold})")
    ax.fill_between(t, 0, 1, where=fid < threshold, color=FIT_COLOR, alpha=0.08, lw=0)
    ax.set_ylim(max(0.0, float(fid.min()) - 0.05) if fid.size else 0, 1.005)
    ax.set_ylabel("π-pulse fidelity")
    ax.set_xlabel("simulated time (h)")
    ax.legend(fontsize=8, loc="lower left", frameon=False)

    for a in axes:
        _mark_events(a, events, hours)
        a.grid(alpha=0.25)
    axes[0].set_title("Hidden truth  (dotted: frequency jump · shaded: T1 drop)", fontsize=10)
    return fig


def plot_timeline(steps: list[Mapping], truth_series: Mapping[str, Iterable[float]] | None = None,
                  events: Iterable[Mapping] = (), threshold: float = 0.95):
    """Estimate vs truth over a run, built from Step records.

    Each step needs sim_time and current_params; truth_at_step (if present)
    adds the true frequency and fidelity.
    """
    if not steps:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.text(0.5, 0.5, "no steps yet", ha="center", va="center")
        ax.axis("off")
        return fig
    t = np.array([s["sim_time"] for s in steps])
    est = np.array([s["current_params"]["freq_ghz"] for s in steps])
    ref = float(est[0])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, constrained_layout=True)
    ax1.step(t, (est - ref) * 1e3, where="post", color=EST_COLOR, label="estimate")
    if truth_series is not None:
        ax1.plot(truth_series["t"], (np.asarray(truth_series["f_q_ghz"]) - ref) * 1e3,
                 color=TRUTH_COLOR, lw=1, label="truth")
    ax1.set_ylabel("freq (MHz rel.)")
    ax1.legend(fontsize=8, frameon=False)
    fid = [s.get("truth_at_step", {}).get("fidelity") for s in steps]
    if all(f is not None for f in fid):
        ax2.step(t, fid, where="post", color=EST_COLOR)
        ax2.axhline(threshold, color=FIT_COLOR, ls="--", lw=1)
    ax2.set_ylabel("true fidelity")
    ax2.set_xlabel("simulated time (h)")
    hours = float(t.max())
    for a in (ax1, ax2):
        _mark_events(a, events, hours)
        a.grid(alpha=0.25)
    return fig
