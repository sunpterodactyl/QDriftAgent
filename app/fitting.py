"""Curve fitting for calibration experiments.

Model layer. The code computes every number: this module turns raw sweep data
into parameters with uncertainties. The agent decides *whether a fit is
believable*; it never produces the values itself.

Models
------
lorentzian(f, f0, hwhm, amp, offset)          spectroscopy line (f in GHz, hwhm in GHz)
rabi_curve(a, pi_amp, amp, offset)            offset + amp * sin^2(pi a / (2 pi_amp))
ramsey_curve(t, freq, t2, amp, offset, phase) offset + amp * exp(-t/t2) cos(2 pi freq t + phase)
                                              (t in us, freq in MHz)
"""

from __future__ import annotations

import math
import warnings
from typing import Callable

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

# --------------------------------------------------------------------------
# Model functions
# --------------------------------------------------------------------------


def lorentzian(f, f0, hwhm, amp, offset):
    f = np.asarray(f, dtype=float)
    return offset + amp * hwhm**2 / ((f - f0) ** 2 + hwhm**2)


def double_lorentzian(f, f1, f2, hwhm, a1, a2, offset):
    """Two lines of equal width: a split (avoided-crossing) spectroscopy line."""
    f = np.asarray(f, dtype=float)
    return offset + a1 * hwhm**2 / ((f - f1) ** 2 + hwhm**2) + a2 * hwhm**2 / ((f - f2) ** 2 + hwhm**2)


def rabi_curve(a, pi_amp, amp, offset):
    a = np.asarray(a, dtype=float)
    return offset + amp * np.sin(np.pi * a / (2.0 * pi_amp)) ** 2


def ramsey_curve(t, freq, t2, amp, offset, phase):
    t = np.asarray(t, dtype=float)
    return offset + amp * np.exp(-t / t2) * np.cos(2.0 * np.pi * freq * t + phase)


MODELS: dict[str, tuple[Callable, tuple[str, ...]]] = {
    "lorentzian": (lorentzian, ("f0", "hwhm", "amp", "offset")),
    "double_lorentzian": (double_lorentzian, ("f1", "f2", "hwhm", "a1", "a2", "offset")),
    "rabi": (rabi_curve, ("pi_amp", "amp", "offset")),
    "ramsey": (ramsey_curve, ("freq", "t2", "amp", "offset", "phase")),
}

# Which experiment kind each model fits (used by tools for validation).
MODEL_FOR_KIND = {"spectroscopy": "lorentzian", "rabi": "rabi", "ramsey": "ramsey"}
# Models that may be fitted to each experiment kind (first is the default).
MODELS_FOR_KIND = {"spectroscopy": ("lorentzian", "double_lorentzian"), "rabi": ("rabi",), "ramsey": ("ramsey",)}


# --------------------------------------------------------------------------
# Initial guesses
# --------------------------------------------------------------------------


def _dominant_frequency(x: np.ndarray, y: np.ndarray) -> float:
    """Dominant oscillation frequency (cycles per unit x) via zero-padded FFT."""
    n = len(x)
    if n < 4:
        return 0.0
    dx = (x[-1] - x[0]) / (n - 1)
    yc = y - np.mean(y)
    nfft = 1 << int(math.ceil(math.log2(n * 16)))
    spec = np.abs(np.fft.rfft(yc * np.hanning(n), nfft))
    freqs = np.fft.rfftfreq(nfft, dx)
    spec[0] = 0.0
    return float(freqs[int(np.argmax(spec))])


def initial_guess(model: str, x, y) -> list[float]:
    """Data-driven starting point for `fit`."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    span = float(x.max() - x.min()) or 1.0

    if model == "lorentzian":
        offset = float(np.median(y))
        i = int(np.argmax(y))
        amp = float(y[i] - offset)
        half = offset + amp / 2.0
        above = x[y >= half]
        width = float(above.max() - above.min()) if above.size > 1 else span / 20.0
        hwhm = max(width / 2.0, span / (4.0 * len(x)))
        return [float(x[i]), hwhm, max(amp, 1e-3), offset]

    if model == "double_lorentzian":
        from scipy.signal import find_peaks

        offset = float(np.median(y))
        k = max(3, len(x) // 40) | 1
        ys = np.convolve(y, np.ones(k) / k, mode="same")
        step = span / max(len(x) - 1, 1)
        peaks, props = find_peaks(ys, prominence=max(0.02, 0.15 * float(ys.max() - offset)))
        order = peaks[np.argsort(props["prominences"])[::-1]] if len(peaks) else np.array([int(np.argmax(ys))])
        i1 = int(order[0])
        single = initial_guess("lorentzian", x, y)
        hw = max(single[1] / 2.0, 2 * step)
        i2 = int(order[1]) if len(order) > 1 else int(np.clip(i1 + max(2, int(2 * hw / step)), 0, len(x) - 1))
        return [float(x[i1]), float(x[i2]), hw, max(float(y[i1] - offset), 1e-3),
                max(float(y[i2] - offset), 1e-3), offset]

    if model == "rabi":
        f = _dominant_frequency(x, y)  # cos frequency = 1 / (2 pi_amp)
        pi_amp = 1.0 / (2.0 * f) if f > 0 else span / 2.0
        return [pi_amp, float(y.max() - y.min()), float(y.min())]

    if model == "ramsey":
        f = _dominant_frequency(x, y)
        return [f, span / 2.0, float(y.max() - y.min()) / 2.0, float(np.mean(y)), 0.0]

    raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")

#why is y not accessed in this function yet? 
def _bounds(model: str, x: np.ndarray, y: np.ndarray):
    span = float(x.max() - x.min()) or 1.0
    if model == "lorentzian":
        return ([x.min() - 0.1 * span, 1e-6, 0.0, -0.5], [x.max() + 0.1 * span, span, 1.5, 1.5])
    if model == "double_lorentzian":
        return ([x.min(), x.min(), 1e-6, 0.0, 0.0, -0.5], [x.max(), x.max(), span, 1.5, 1.5, 1.5])
    if model == "rabi":
        # pi_amp above 4x the sweep is not constrained by the data.
        return ([span / (2.0 * len(x)), 0.0, -0.5], [4.0 * span, 1.5, 1.5])
    if model == "ramsey":
        nyquist = (len(x) - 1) / (2.0 * span)
        return ([0.0, span / 50.0, 0.0, -0.5, -2 * np.pi], [nyquist, 50.0 * span, 1.0, 1.5, 2 * np.pi])
    raise ValueError(f"unknown model {model!r}")


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------


def _try_fit(fn, x, y, p0, bounds):
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    p0 = np.clip(np.asarray(p0, dtype=float), lo + 1e-12, hi - 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        popt, pcov = curve_fit(fn, x, y, p0=p0, bounds=(lo, hi), maxfev=20000)
    resid = y - fn(x, *popt)
    return popt, pcov, float(np.sqrt(np.mean(resid**2)))


def fit(model: str, x, y, p0: list[float] | None = None) -> dict:
    """Fit `model` to (x, y).

    Returns {model, params, stderr, residual, r2, ok, message}. `ok` means the
    optimiser converged, uncertainties are finite and the result passes basic
    sanity checks. It does not judge whether the fit is *believable*; that is
    the agent's job.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    fn, names = MODELS[model]
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = {"model": model, "params": {}, "stderr": {}, "residual": float("nan"),
           "r2": float("nan"), "ok": False, "message": ""}
    if x.shape != y.shape or x.size < len(names) + 2:
        out["message"] = f"need matching x/y with at least {len(names) + 2} points"
        return out

    bounds = _bounds(model, x, y)
    starts = [p0] if p0 is not None else [initial_guess(model, x, y)]
    if p0 is None and model == "ramsey":
        # Phase is the usual trap: try four starting phases, keep the best.
        base = starts[0]
        starts = [base[:4] + [ph] for ph in (0.0, np.pi / 2, np.pi, -np.pi / 2)]

    best = None
    for start in starts:
        try:
            popt, pcov, rms = _try_fit(fn, x, y, start, bounds)
        except (RuntimeError, ValueError) as exc:
            out["message"] = f"fit failed: {exc}"
            continue
        if best is None or rms < best[2]:
            best = (popt, pcov, rms)
    if best is None:
        return out

    popt, pcov, rms = best
    with np.errstate(invalid="ignore"):
        perr = np.sqrt(np.diag(pcov))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or float("nan")
    r2 = 1.0 - float(np.sum((y - fn(x, *popt)) ** 2)) / ss_tot

    params = {k: float(v) for k, v in zip(names, popt)}
    stderr = {k: float(v) for k, v in zip(names, perr)}
    if model == "ramsey":
        # Fold phase into (-pi, pi] for readability.
        params["phase"] = float((params["phase"] + np.pi) % (2 * np.pi) - np.pi)

    problems = []
    if not all(np.isfinite(perr)):
        problems.append("uncertainties not finite")
    # Signal must stand clear of the noise floor.
    amp_key = "amp" if "amp" in params else None
    if amp_key and (params[amp_key] < 4.0 * rms or params[amp_key] < 3.0 * stderr[amp_key]):
        problems.append(f"low contrast (amp {params['amp']:.3f} vs residual {rms:.3f})")
    if model == "lorentzian":
        step = float(np.median(np.diff(np.sort(x))))
        if params["hwhm"] < 0.5 * step:
            problems.append("peak narrower than point spacing")
        if not (x.min() <= params["f0"] <= x.max()):
            problems.append("peak centre outside sweep")
        if stderr["f0"] > params["hwhm"]:
            problems.append("centre uncertainty larger than linewidth")
    elif model == "double_lorentzian":
        if params["f1"] > params["f2"]:   # report lines in frequency order
            for a, b in (("f1", "f2"), ("a1", "a2")):
                params[a], params[b] = params[b], params[a]
                stderr[a], stderr[b] = stderr[b], stderr[a]
        weak = min(params["a1"], params["a2"])
        if weak < 4.0 * rms or weak < 3.0 * max(stderr["a1"], stderr["a2"]):
            problems.append("second peak not resolved above the noise")
        if (params["f2"] - params["f1"]) < params["hwhm"]:
            problems.append("peaks closer than their width (not resolved)")
    elif model == "rabi":
        if params["pi_amp"] > x.max():
            problems.append("pi amplitude beyond sweep range")
        if stderr["pi_amp"] > 0.2 * params["pi_amp"]:
            problems.append("pi amplitude uncertainty > 20%")
    elif model == "ramsey":
        if stderr["freq"] > 0.5 * max(params["freq"], 1e-9):
            problems.append("fringe frequency poorly determined")

    out.update(params=params, stderr=stderr, residual=rms, r2=r2,
               ok=not problems, message="; ".join(problems) or "converged")
    return out
