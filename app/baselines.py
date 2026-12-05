"""Standard recalibration policies to benchmark the agent against.

Controller layer. Every policy is a generator that yields Steps, and every
action goes through tools.act: the same tools, limits and Step format as the
agent (rule 3). Policies take a tools.Context (which holds the twin) rather
than a bare twin, so that they share the agent's tool path.
"""

from __future__ import annotations

from typing import Iterator

from tools import MAX_WAIT_H, MIN_WAIT_H, Context, act

SPEC_HALF_SPANS_GHZ = (0.005, 0.020)   # +/-5 MHz, then +/-20 MHz if the line is lost
SPEC_POINTS = (101, 201)
RABI_POINTS = 61
RAMSEY_WAIT_US, RAMSEY_POINTS, RAMSEY_DETUNING_MHZ = 4.0, 81, 2.0


def full_recalibration(ctx: Context) -> Iterator[dict]:
    """Spectroscopy -> Rabi -> Ramsey, applying each fit that comes back ok."""
    lo, hi = ctx.twin.instrument()["limits"]["spec_window_ghz"]
    max_amp_lim = ctx.twin.instrument()["limits"]["max_rabi_amp"]

    # 1. Spectroscopy, widening once if the fit fails.
    for half, pts in zip(SPEC_HALF_SPANS_GHZ, SPEC_POINTS):
        centre = ctx.twin.params()["freq_ghz"]
        args = {"start": max(lo, centre - half), "stop": min(hi, centre + half), "points": pts}
        r = yield from act(ctx, "run_spectroscopy", args, f"scheduled spectroscopy ±{half * 1e3:g} MHz")
        if "error" in r:
            continue
        f = yield from act(ctx, "fit", {"experiment_id": r["experiment_id"], "model": "lorentzian"},
                           "fit spectroscopy")
        if f.get("ok"):
            yield from act(ctx, "update_params", {"frequency": f["derived"]["frequency_ghz"]},
                           "apply spectroscopy frequency")
            break

    # 2. Rabi, sweeping a bit more than two pi amplitudes.
    max_amp = min(max_amp_lim, 2.4 * ctx.twin.params()["pi_amp"])
    r = yield from act(ctx, "run_rabi", {"max_amp": max_amp, "points": RABI_POINTS}, "scheduled Rabi")
    if "error" not in r:
        f = yield from act(ctx, "fit", {"experiment_id": r["experiment_id"], "model": "rabi"}, "fit Rabi")
        if f.get("ok"):
            yield from act(ctx, "update_params", {"pi_amp": f["derived"]["pi_amp"]}, "apply Rabi pi amplitude")

    # 3. Ramsey fine frequency correction (positive branch: after spectroscopy
    #    the residual error is well below the 2 MHz deliberate detuning).
    r = yield from act(ctx, "run_ramsey", {"max_wait": RAMSEY_WAIT_US, "points": RAMSEY_POINTS,
                                           "extra_detuning": RAMSEY_DETUNING_MHZ}, "scheduled Ramsey")
    if "error" not in r:
        f = yield from act(ctx, "fit", {"experiment_id": r["experiment_id"], "model": "ramsey"}, "fit Ramsey")
        if f.get("ok"):
            yield from act(ctx, "update_params",
                           {"frequency": f["derived"]["frequency_ghz_if_fringe_positive"]},
                           "apply Ramsey frequency correction")


def _wait(ctx: Context, hours: float, reason: str) -> Iterator[dict]:
    h = min(MAX_WAIT_H, max(MIN_WAIT_H, hours))
    yield from act(ctx, "wait", {"hours": h}, reason)


def fixed_schedule(ctx: Context, every: float = 4.0) -> Iterator[dict]:
    """Full recalibration every `every` hours, starting at t = 0."""
    every = min(float(every), MAX_WAIT_H)
    while not ctx.done:
        slot = ctx.twin.now()
        yield from full_recalibration(ctx)
        if ctx.done:
            break
        yield from _wait(ctx, slot + every - ctx.twin.now(), f"next scheduled calibration in {every:g} h slot")


def threshold_policy(ctx: Context, p_min: float = 0.9, check_every: float = 1.0) -> Iterator[dict]:
    """Quick check every `check_every` hours; full recalibration when P(1) < p_min."""
    while not ctx.done:
        r = yield from act(ctx, "quick_check", {}, "hourly health check")
        if "error" not in r and r["p1"] < p_min:
            yield from full_recalibration(ctx)
        if ctx.done:
            break
        yield from _wait(ctx, check_every, "wait for next health check")
