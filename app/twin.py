"""Digital twin of a single drifting superconducting qubit.

Model layer. This is one of only two modules allowed to read the hidden truth
(the other is score.py). Everything a policy can learn about the qubit has to
come through the experiment methods, which return noisy `Result` records.

Design notes
------------
* Three independent RNG streams are spawned from the seed: drift, events and
  measurement. The hidden trajectory (drift + events) therefore depends only on
  the seed, never on which experiments a policy chose to run, so every method
  faces exactly the same qubit for a given seed.
* Drift is generated on a fixed time grid (profile `drift.grid_minutes`), so
  the truth at time t is the same whether the clock got there via one long
  `advance` or many short ones.
* Experiments cost simulated time. The clock advances by the cost, and the
  qubit keeps drifting while you measure.

Units: clock in hours, qubit times in us, frequency in GHz (detunings in MHz),
experiment cost in minutes.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# --------------------------------------------------------------------------
# Profile loading
# --------------------------------------------------------------------------

_GRID_BLOCK = 256  # drift grid points generated per RNG draw

DEFAULT_PROFILE = Path(__file__).resolve().parent.parent / "profiles" / "superconducting.yaml"

_REQUIRED_SECTIONS = (
    "truth", "initial_params", "pulse", "drift", "events",
    "readout", "cost", "limits", "spec",
)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_profile(path: str | Path = DEFAULT_PROFILE) -> dict:
    """Load and sanity-check a device profile YAML.

    A profile may say `extends: other.yaml` (relative to its own folder); it is
    deep-merged over that base profile.
    """
    path = Path(path)
    with path.open() as fh:
        profile = yaml.safe_load(fh)
    if not isinstance(profile, dict):
        raise ValueError(f"profile {path} is empty or not a mapping")
    if "extends" in profile:
        base = load_profile(path.parent / profile.pop("extends"))
        base.pop("name", None)
        profile = _deep_merge(base, profile)
    missing = [s for s in _REQUIRED_SECTIONS if s not in profile]
    if missing:
        raise ValueError(f"profile {path} is missing sections: {missing}")
    profile.setdefault("name", path.stem)
    return profile


# --------------------------------------------------------------------------
# Multi-qubit devices
#
# A profile may carry a `device` section listing qubits (id, pos, overrides)
# and couplers. Each qubit is an independent Twin with its own RNG stream; the
# couplers are layout only (two-qubit gates are a non-goal). A profile without
# a `device` section is a single qubit called Q0.
# --------------------------------------------------------------------------


def qubit_ids(profile: dict) -> list[str]:
    dev = profile.get("device") or {}
    return [q["id"] for q in dev.get("qubits", [])] or ["Q0"]


def device_layout(profile: dict) -> dict:
    """Non-hidden layout: qubit ids, positions and couplers."""
    dev = profile.get("device") or {}
    qs = dev.get("qubits") or [{"id": "Q0", "pos": [0, 0]}]
    return {"qubits": [{"id": q["id"], "pos": list(q.get("pos", [i, 0]))} for i, q in enumerate(qs)],
            "couplers": [list(c) for c in dev.get("couplers", [])]}


def qubit_profile(profile: dict, qubit: str | None = None) -> tuple[dict, int]:
    """Single-qubit profile for `qubit` (overrides merged) and its stream index."""
    ids = qubit_ids(profile)
    qubit = qubit or ids[0]
    if qubit not in ids:
        raise ValueError(f"unknown qubit {qubit!r}; device has {ids}")
    idx = ids.index(qubit)
    dev = profile.get("device") or {}
    over = dev["qubits"][idx].get("overrides", {}) if dev.get("qubits") else {}
    merged = _deep_merge({k: v for k, v in profile.items() if k != "device"}, over)
    merged["qubit"] = qubit
    return merged, idx


def make_twin(profile: dict | str | Path | None, seed: int, qubit: str | None = None) -> "Twin":
    """Twin for one qubit of a (possibly multi-qubit) profile."""
    if profile is None or isinstance(profile, (str, Path)):
        profile = load_profile(profile or DEFAULT_PROFILE)
    qp, idx = qubit_profile(profile, qubit)
    return Twin(qp, seed, stream=idx)


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass
class Result:
    """One experiment's output. Contains no hidden truth."""

    id: str
    kind: str                     # spectroscopy | rabi | ramsey | quick_check
    x: list[float]
    y: list[float]
    params: dict[str, Any]        # experiment settings (what was asked for)
    sim_time: float               # clock (h) when the experiment started
    cost_min: float               # simulated minutes it took
    x_label: str = ""
    y_label: str = "P(1)"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Event:
    """A hidden disturbance. Only twin.py and score.py should look at these."""

    kind: str                     # freq_jump | t1_drop
    t: float                      # onset (h)
    magnitude: float              # MHz for freq_jump, T1 factor for t1_drop
    duration_h: float = 0.0       # 0 for permanent events

    def active(self, t: float) -> bool:
        if self.kind == "freq_jump":
            return t >= self.t
        return self.t <= t < self.t + self.duration_h

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Pure physics helpers (no state, no RNG)
# --------------------------------------------------------------------------


def rabi_p1(amp, pi_amp_true: float, detuning_mhz: float, pulse_us: float,
            t1_us: float) -> np.ndarray:
    """Excited population after a square pulse of amplitude `amp`.

    Generalised Rabi formula: Rabi rate scales linearly with amplitude and a
    pulse of `pi_amp_true` is a pi rotation on resonance. Detuning reduces
    contrast and speeds up the oscillation. T1 decay during the pulse is a
    small multiplicative loss.
    """
    amp = np.asarray(amp, dtype=float)
    omega = (amp / pi_amp_true) / (2.0 * pulse_us)          # Rabi freq (MHz)
    omega_eff = np.sqrt(omega**2 + detuning_mhz**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        contrast = np.where(omega_eff > 0, omega**2 / omega_eff**2, 0.0)
    p = contrast * np.sin(np.pi * omega_eff * pulse_us) ** 2
    return p * math.exp(-pulse_us / (2.0 * t1_us))


def spectroscopy_p1(freq_ghz, f_q_ghz: float, hwhm_mhz: float,
                    contrast: float) -> np.ndarray:
    """Lorentzian excitation line (saturated, power-broadened)."""
    d = (np.asarray(freq_ghz, dtype=float) - f_q_ghz) * 1e3
    return contrast * hwhm_mhz**2 / (d**2 + hwhm_mhz**2)


def ramsey_p1(wait_us, fringe_mhz: float, t2_us: float) -> np.ndarray:
    """Ramsey fringes: two pi/2 pulses separated by `wait_us`."""
    t = np.asarray(wait_us, dtype=float)
    return 0.5 * (1.0 - np.exp(-t / t2_us) * np.cos(2 * np.pi * fringe_mhz * t))


# --------------------------------------------------------------------------
# The twin
# --------------------------------------------------------------------------


class Twin:
    """A single drifting qubit with a simulated clock.

    Public (policy-facing): now, advance, params, set_params, spectroscopy,
    rabi, ramsey, quick_check, instrument, measure_hours.
    Hidden (twin/score/replay only): truth, fidelity_now, events, truth_at.
    """

    def __init__(self, profile: dict | str | Path | None = None, seed: int = 0, stream: int = 0):
        if profile is None or isinstance(profile, (str, Path)):
            profile = load_profile(profile or DEFAULT_PROFILE)
        self.profile = copy.deepcopy(profile)
        self.seed = int(seed)
        self.qubit = self.profile.get("qubit", "Q0")

        # Stream 0 keeps single-qubit runs identical to before; other qubits of
        # a device get their own independent streams.
        ss = np.random.SeedSequence(self.seed if stream == 0 else [self.seed, stream])
        drift_ss, event_ss, meas_ss = ss.spawn(3)
        self._drift_rng = np.random.default_rng(drift_ss)
        self._event_rng = np.random.default_rng(event_ss)
        self._meas_rng = np.random.default_rng(meas_ss)

        p = self.profile
        self._grid_dt = float(p["drift"]["grid_minutes"]) / 60.0
        # Drift paths on the fixed grid: freq offset (MHz) and log amp factor.
        self._freq_walk = [0.0]
        self._amp_log = [0.0]

        self._events: list[Event] = self._generate_events()
        self._fired: list[Event] = []

        self._t = 0.0
        self._measure_h = 0.0
        self._n_exp = 0
        ip = p["initial_params"]
        self._params = {"freq_ghz": float(ip["freq_ghz"]), "pi_amp": float(ip["pi_amp"])}

    # ---------------------------------------------------------------- clock

    def now(self) -> float:
        """Current simulated time in hours."""
        return self._t

    @property
    def measure_hours(self) -> float:
        """Total simulated hours spent measuring so far."""
        return self._measure_h

    def advance(self, hours: float) -> float:
        """Let time pass (idle). Returns the new clock time."""
        hours = float(hours)
        if not math.isfinite(hours) or hours < 0:
            raise ValueError(f"advance(hours) needs a finite value >= 0, got {hours}")
        t_old = self._t
        self._drift(hours)
        self._maybe_event(t_old, self._t)
        return self._t

    def _drift(self, dt: float) -> None:
        """Move the clock forward by dt hours, extending the drift grid.

        The grid is extended with the drift RNG in a fixed order, so the
        trajectory is a pure function of the seed.
        """
        self._t += dt
        self._ensure_grid(self._t)

    def _ensure_grid(self, t: float) -> None:
        need = self._grid_index(t) + 2
        d = self.profile["drift"]
        sq = math.sqrt(self._grid_dt)
        # Extend one fixed-size block per RNG draw. The two noise streams are
        # drawn alternately, so any other batching would change the path.
        while len(self._freq_walk) < need:
            f_steps = self._drift_rng.normal(0.0, d["freq_walk_mhz_per_sqrt_h"] * sq, _GRID_BLOCK)
            a_steps = (d["amp_creep_frac_per_h"] * self._grid_dt
                       + self._drift_rng.normal(0.0, d["amp_walk_frac_per_sqrt_h"] * sq, _GRID_BLOCK))
            self._freq_walk.extend((self._freq_walk[-1] + np.cumsum(f_steps)).tolist())
            self._amp_log.extend((self._amp_log[-1] + np.cumsum(a_steps)).tolist())

    def _grid_index(self, t: float) -> int:
        # Small epsilon so float round-off (9.9999999 vs 10.0) lands on one cell.
        return int(math.floor(t / self._grid_dt + 1e-9))

    def _maybe_event(self, t_from: float, t_to: float) -> list[Event]:
        """Record events whose onset falls in (t_from, t_to]. Returns them.

        Events are pre-sampled at construction, so this only bookkeeps which
        ones have happened (used by replay/score, never shown to policies).
        """
        fired = [e for e in self._events if t_from < e.t <= t_to]
        self._fired.extend(fired)
        return fired

    def _generate_events(self) -> list[Event]:
        ev_cfg = self.profile["events"]
        horizon = float(self.profile["drift"]["max_hours"])
        rng = self._event_rng
        events: list[Event] = []

        def poisson_times(rate: float) -> list[float]:
            times, t = [], 0.0
            if rate <= 0:
                return times
            while True:
                t += rng.exponential(1.0 / rate)
                if t > horizon:
                    return times
                times.append(t)

        fj = ev_cfg.get("freq_jump") or {}
        for t in poisson_times(fj.get("rate_per_h", 0.0)):
            mag = rng.uniform(fj["min_mhz"], fj["max_mhz"]) * rng.choice([-1.0, 1.0])
            events.append(Event("freq_jump", t, float(mag)))

        td = ev_cfg.get("t1_drop") or {}
        for t in poisson_times(td.get("rate_per_h", 0.0)):
            dur = rng.uniform(td["min_hours"], td["max_hours"])
            events.append(Event("t1_drop", t, float(td["factor"]), float(dur)))

        # Always draw the forced-jump candidate so the RNG stream is stable
        # whether or not it ends up being used.
        forced = ev_cfg.get("forced_freq_jump")
        if forced and fj:
            t = rng.uniform(forced["min_hour"], forced["max_hour"])
            mag = rng.uniform(fj["min_mhz"], fj["max_mhz"]) * rng.choice([-1.0, 1.0])
            already = any(e.kind == "freq_jump" and forced["min_hour"] <= e.t <= forced["max_hour"]
                          for e in events)
            if not already:
                events.append(Event("freq_jump", float(t), float(mag)))

        events.sort(key=lambda e: e.t)
        return events

    # ------------------------------------------------------ hidden truth

    def truth_at(self, t: float) -> dict:
        """Hidden qubit parameters at time t (h). Twin/score/replay only."""
        self._ensure_grid(t)
        tr = self.profile["truth"]
        i = self._grid_index(t)
        jump_mhz = sum(e.magnitude for e in self._events if e.kind == "freq_jump" and e.active(t))
        t1 = float(tr["t1_us"])
        for e in self._events:
            if e.kind == "t1_drop" and e.active(t):
                t1 *= e.magnitude
        t2 = min(float(tr["t2_us"]), 2.0 * t1)
        return {
            "t": float(t),
            "f_q_ghz": float(tr["f_q_ghz"]) + (self._freq_walk[i] + jump_mhz) * 1e-3,
            "pi_amp": float(tr["pi_amp"]) * math.exp(self._amp_log[i]),
            "t1_us": t1,
            "t2_us": t2,
        }

    def truth(self) -> dict:
        """Hidden qubit parameters now. Twin/score/replay only."""
        return self.truth_at(self._t)

    def fidelity_at(self, t: float, freq_ghz: float, pi_amp: float) -> float:
        """True pi-pulse fidelity at time t for the given calibration."""
        tr = self.truth_at(t)
        det = (freq_ghz - tr["f_q_ghz"]) * 1e3
        pulse_us = self.profile["pulse"]["pi_pulse_ns"] * 1e-3
        return float(rabi_p1(pi_amp, tr["pi_amp"], det, pulse_us, tr["t1_us"]))

    def fidelity_now(self) -> float:
        """True pi-pulse fidelity with the current params. Scorer only."""
        return self.fidelity_at(self._t, self._params["freq_ghz"], self._params["pi_amp"])

    def events(self, fired_only: bool = False) -> list[dict]:
        """Hidden event schedule. Twin/score/replay only."""
        src = self._fired if fired_only else self._events
        return [e.to_dict() for e in src]

    # ------------------------------------------------- calibration params

    def params(self) -> dict:
        """Current calibration (what the controller believes). Not hidden."""
        return dict(self._params)

    def set_params(self, freq: float | None = None, pi_amp: float | None = None) -> dict:
        """Update the calibration used by subsequent pulses. Costs no time."""
        lim = self.profile["limits"]
        if freq is not None:
            freq = float(freq)
            lo, hi = lim["spec_window_ghz"]
            if not (lo <= freq <= hi):
                raise ValueError(f"freq {freq} GHz outside allowed window [{lo}, {hi}]")
            self._params["freq_ghz"] = freq
        if pi_amp is not None:
            pi_amp = float(pi_amp)
            if not (0.0 < pi_amp <= lim["max_rabi_amp"]):
                raise ValueError(f"pi_amp {pi_amp} outside (0, {lim['max_rabi_amp']}]")
            self._params["pi_amp"] = pi_amp
        return self.params()

    def instrument(self) -> dict:
        """Non-hidden facts about the setup: limits, shots, costs, spec."""
        p = self.profile
        return copy.deepcopy({
            "name": p.get("name"),
            "pulse": {"pi_pulse_ns": p["pulse"]["pi_pulse_ns"]},
            # Readout errors are characterised separately in a real lab, so
            # they count as known instrument facts, not hidden truth.
            "readout": {"shots": p["readout"]["shots"],
                        "quick_check_shots": p["readout"]["quick_check_shots"],
                        "p1_given_0": p["readout"]["p1_given_0"],
                        "p0_given_1": p["readout"]["p0_given_1"]},
            "cost": p["cost"],
            "limits": p["limits"],
            "spec": p["spec"],
        })

    # ------------------------------------------------------- experiments

    def _check_points(self, points: int) -> int:
        lim = self.profile["limits"]
        if isinstance(points, bool) or int(points) != points:
            raise ValueError(f"points must be an integer, got {points!r}")
        points = int(points)
        if not (lim["min_points"] <= points <= lim["max_points"]):
            raise ValueError(f"points must be in [{lim['min_points']}, {lim['max_points']}], got {points}")
        return points

    def _measure(self, p1: np.ndarray, shots: int) -> np.ndarray:
        """Apply readout (SPAM) error and binomial shot noise."""
        ro = self.profile["readout"]
        e01, e10 = ro["p1_given_0"], ro["p0_given_1"]
        p_read = np.clip(e01 + (1.0 - e01 - e10) * np.asarray(p1), 0.0, 1.0)
        return self._meas_rng.binomial(shots, p_read) / shots

    def _finish(self, kind: str, x, y, settings: dict, t_start: float,
                cost_min: float, x_label: str) -> Result:
        self._n_exp += 1
        cost_h = cost_min / 60.0
        self._measure_h += cost_h
        self.advance(cost_h)
        return Result(
            id=f"exp-{self._n_exp:04d}", kind=kind,
            x=[float(v) for v in np.asarray(x)], y=[float(v) for v in np.asarray(y)],
            params=settings, sim_time=t_start, cost_min=float(cost_min), x_label=x_label,
        )

    def _cost(self, kind: str, points: int) -> float:
        c = self.profile["cost"]
        return float(c["setup_min"] + points * c["per_point_min"][kind])

    def spectroscopy(self, start: float, stop: float, points: int) -> Result:
        """Sweep drive frequency (GHz) and measure excited population."""
        points = self._check_points(points)
        start, stop = float(start), float(stop)
        lo, hi = self.profile["limits"]["spec_window_ghz"]
        if not (lo <= start < stop <= hi):
            raise ValueError(f"need {lo} <= start < stop <= {hi} GHz, got {start}, {stop}")
        t0 = self._t
        tr = self.truth_at(t0)
        pp = self.profile["pulse"]
        x = np.linspace(start, stop, points)
        p1 = spectroscopy_p1(x, tr["f_q_ghz"], pp["spec_hwhm_mhz"], pp["spec_contrast"])
        shots = self.profile["readout"]["shots"]
        y = self._measure(p1, shots)
        settings = {"start": start, "stop": stop, "points": points, "shots": shots}
        return self._finish("spectroscopy", x, y, settings, t0,
                            self._cost("spectroscopy", points), "drive frequency (GHz)")

    def rabi(self, max_amp: float, points: int) -> Result:
        """Sweep pulse amplitude at the current drive frequency."""
        points = self._check_points(points)
        max_amp = float(max_amp)
        lim = self.profile["limits"]["max_rabi_amp"]
        if not (0.0 < max_amp <= lim):
            raise ValueError(f"max_amp must be in (0, {lim}], got {max_amp}")
        t0 = self._t
        tr = self.truth_at(t0)
        det = (self._params["freq_ghz"] - tr["f_q_ghz"]) * 1e3
        pulse_us = self.profile["pulse"]["pi_pulse_ns"] * 1e-3
        x = np.linspace(0.0, max_amp, points)
        p1 = rabi_p1(x, tr["pi_amp"], det, pulse_us, tr["t1_us"])
        shots = self.profile["readout"]["shots"]
        y = self._measure(p1, shots)
        settings = {"max_amp": max_amp, "points": points, "shots": shots,
                    "drive_freq_ghz": self._params["freq_ghz"]}
        return self._finish("rabi", x, y, settings, t0,
                            self._cost("rabi", points), "pulse amplitude (arb.)")

    def ramsey(self, max_wait: float, points: int, extra_detuning: float = 0.0) -> Result:
        """Ramsey at the current drive frequency, detuned by `extra_detuning` MHz.

        Fringe frequency = extra_detuning + (f_q - f_drive) in MHz, so a fit
        frequency above `extra_detuning` means the qubit sits above the drive.
        Only |fringe| is observable; vary extra_detuning to resolve the sign.
        """
        points = self._check_points(points)
        max_wait, extra = float(max_wait), float(extra_detuning)
        lim = self.profile["limits"]["max_ramsey_wait_us"]
        if not (0.0 < max_wait <= lim):
            raise ValueError(f"max_wait must be in (0, {lim}] us, got {max_wait}")
        if not math.isfinite(extra) or abs(extra) > 50.0:
            raise ValueError(f"extra_detuning must be within +/-50 MHz, got {extra}")
        t0 = self._t
        tr = self.truth_at(t0)
        fringe = extra + (tr["f_q_ghz"] - self._params["freq_ghz"]) * 1e3
        x = np.linspace(0.0, max_wait, points)
        p1 = ramsey_p1(x, fringe, tr["t2_us"])
        shots = self.profile["readout"]["shots"]
        y = self._measure(p1, shots)
        settings = {"max_wait": max_wait, "points": points, "shots": shots,
                    "extra_detuning": extra, "drive_freq_ghz": self._params["freq_ghz"]}
        return self._finish("ramsey", x, y, settings, t0,
                            self._cost("ramsey", points), "wait time (us)")

    def quick_check(self) -> Result:
        """Apply the current pi pulse once (many shots) and read P(1)."""
        t0 = self._t
        tr = self.truth_at(t0)
        det = (self._params["freq_ghz"] - tr["f_q_ghz"]) * 1e3
        pulse_us = self.profile["pulse"]["pi_pulse_ns"] * 1e-3
        p1 = rabi_p1([self._params["pi_amp"]], tr["pi_amp"], det, pulse_us, tr["t1_us"])
        shots = self.profile["readout"]["quick_check_shots"]
        y = self._measure(p1, shots)
        settings = {"shots": shots, **self.params()}
        return self._finish("quick_check", [self._params["pi_amp"]], y, settings, t0,
                            float(self.profile["cost"]["quick_check_min"]), "pi amplitude (arb.)")
