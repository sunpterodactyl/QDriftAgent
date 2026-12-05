"""Plain-language explanations for the view (view helper, no decisions).

Turns fit outputs and metrics into sentences a non-specialist can follow, and
holds the hover/popover help text for every metric and plot. Text only: every
number shown here was already computed by fitting.py or score.py.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Hover help for metrics (st.metric(help=...), column headers)
# --------------------------------------------------------------------------

METRIC_HELP = {
    "fidelity": ("Probability that the π pulse, with the current calibration, actually flips the qubit "
                 "from 0 to 1. Computed from the hidden truth. The spec is ≥ 0.95."),
    "fidelity_before": "True π-pulse fidelity with the calibration the qubit had before this pass.",
    "fidelity_after": "True π-pulse fidelity after applying every fit that passed its checks.",
    "measure_time": ("Simulated lab time spent measuring. The qubit keeps drifting while you measure, "
                     "and measuring time is time the qubit isn't doing useful work."),
    "freq_error_after": ("Calibrated drive frequency minus the true qubit frequency. Errors above "
                         "about 1 MHz break the spec on their own."),
    "in_spec": ("Share of the run during which the true π-pulse fidelity was at least 0.95, sampled "
                "every 5 simulated minutes. Higher is better."),
    "in_spec_frozen": ("Share of the window that would be in spec if nobody ever recalibrated. It shows "
                       "how much damage the drift and events do on their own."),
    "overhead": "Share of the run spent measuring instead of idle (quick checks, sweeps). Lower is better.",
    "freq_error": "Average gap between the calibrated and the true qubit frequency over the run.",
    "recovery": ("For each event that broke spec: hours from the event until fidelity was back "
                 "above 0.95. Lower means faster detection and correction."),
    "model_calls": ("Gemini requests made during the run. Cached replays reuse stored answers and cost "
                    "nothing."),
    "events": ("Hidden disturbances: frequency jumps (the qubit moves a few MHz for good), noise bursts (it moves "
               "and comes back within the hour), readout drift (measurements read low; the qubit is fine), TLS "
               "defects (a defect next to the qubit splits its line), and T1 drops (coherence collapses for hours)."),
    "clock": "Simulated time. The policy decides when to wake up; the harness owns the clock.",
    "residual": "Root-mean-square gap between data and fit. Shot noise alone gives about 0.02.",
    "wasted_recal": ("Minutes of spectroscopy, Rabi or Ramsey started while the qubit was actually still in "
                     "spec: recalibrating a healthy qubit, e.g. chasing a readout false alarm. Lower is better."),
    "detection_rate": ("Share of observable hidden faults (jumps, noise bursts, readout drift, TLS defects) for "
                       "which the agent recorded any non-healthy hypothesis while the fault was relevant."),
    "diagnosis_accuracy": ("Share of observable faults where the agent's final hypothesis named the right "
                           "fault. Fixed before any run; see score.py for the exact rule."),
    "detection_latency": "Average hours from a fault's onset to the agent's first non-healthy hypothesis.",
    "prediction_hit_rate": ("Share of the agent's predictions ('the next quick check will read at least X') "
                            "that came true. Measures whether its model of the qubit is right, not just its actions."),
    "r2": "Fraction of the data's variation the model explains. Close to 1 means the curve fits well.",
}

PLOT_HELP = {
    "spectroscopy": """**Qubit spectroscopy.** The drive frequency is swept and, at each point, we measure how often the
qubit gets excited (P(1)). When the drive matches the qubit's frequency, it absorbs energy and P(1)
peaks. The peak's centre *is* the qubit frequency, and that is what we calibrate the drive to.

*Look for:* one clear peak inside the sweep. A flat line means the qubit is outside the window,
usually after a frequency jump.""",
    "rabi": """**Rabi oscillation.** The pulse strength (amplitude) is swept at a fixed drive frequency. Stronger
pulses rotate the qubit further, so P(1) oscillates between 0 and 1. The amplitude at the
**first maximum** fully flips the qubit: that's the **π-pulse amplitude**.

*Look for:* a clean oscillation that reaches close to 1. Low contrast usually means the drive
frequency is off, so fix the frequency first.""",
    "ramsey": """**Ramsey fringes.** Two half-flip (π/2) pulses separated by a growing wait. Any mismatch between
the drive and the qubit frequency makes the qubit's phase precess, so P(1) oscillates as the wait
grows. We add a deliberate detuning so the fringes are always visible: the fringe frequency minus
that detuning is the remaining frequency error, measured to a few kHz.
The fringes fade with the coherence time T2*.

*Look for:* steady fringes with enough points per period. Fast decay means coherence has dropped.""",
    "quick_check": """**Quick check.** One point: apply the current π pulse many times and read P(1). Imperfect
readout means even a perfect pulse reads about 0.95, not 1.0. It's cheap, but it only says
*whether* something is wrong, not *what*.""",
    "truth": """**Hidden truth.** What the simulated qubit is really doing; policies never see this.
The top panels show the true frequency, π amplitude and T1 drifting, with sudden events marked.
The bottom panel shows the fidelity you'd get if the starting calibration were **never updated**.
Shaded regions are out of spec.""",
    "corrections": """**Corrections timeline.** How the qubit changes and how the policy corrects it.

- **Black line:** the true value (revealed only in this developer view).
- **Blue steps:** the calibration the policy is using.
- **Markers:** experiments (◆ spectroscopy, ■ Rabi, ▲ Ramsey, ● quick check).
- **Stars:** a correction applied with `update_params`.

A frequency jump shows up as the black line leaping away from the blue steps. Fidelity then drops
below the dashed spec line (red shading) until a correction lands the blue line back on the black.
Hover any marker for the reason the policy gave.""",
    "compare": """**Same qubit, different policies.** Every run here uses the same seed, so all methods face the
**identical** hidden drift and events, and differences come only from the decisions.
The top chart overlays the true π-pulse fidelity of each run: dips below the dashed spec line
are time out of spec. Below it, each run's corrections timeline uses the same time axis, so you
can see who noticed the jump first and who spent more time measuring.""",
    "eval": """**Headline result.** Each small marker is one run (s1, s2… are seeds); the large marker is
the method's average, with bars showing ± one standard deviation across seeds.
The **top-left corner is best**: more time in spec for less time measuring.
Thresholds were fixed before any run (spec fidelity 0.95), and every method sees the same
seeds, tools and twin.""",
    "device": """**Device graph.** Each circle is a qubit, positioned as on the chip, and each line is a coupler
between neighbours. Colour shows the π-pulse fidelity of the **starting** calibration at the
chosen hour (green: in spec, red: drifted out). A red ring marks a qubit that is out of spec.
Hover a qubit for its frequency and amplitude errors and its events so far, or a coupler for the
frequency gap between the pair. Click a qubit to inspect it below.""",
}

# --------------------------------------------------------------------------
# Fit verdicts in plain language
# --------------------------------------------------------------------------

_PROBLEM_PLAIN = {
    "second peak not resolved": "there is no clear second line, so this is probably a single peak",
    "peaks closer than their width": "the two lines overlap too much to separate",
    "low contrast": "the signal barely rises above the measurement noise",
    "peak centre outside sweep": "the best-fit peak lies outside the frequencies we scanned",
    "centre uncertainty larger than linewidth": "the peak position is too uncertain to use",
    "peak narrower than point spacing": "the 'peak' is narrower than the gap between points, so it is probably a noise spike",
    "pi amplitude beyond sweep range": "the sweep never reached a full flip, so the π amplitude is a guess",
    "pi amplitude uncertainty > 20%": "the π amplitude is very uncertain",
    "fringe frequency poorly determined": "the fringe frequency is poorly determined, probably too few points per fringe",
    "uncertainties not finite": "the fit could not estimate its own uncertainty",
}


def _plain_problems(message: str) -> str:
    parts = []
    for raw in (message or "").split(";"):
        raw = raw.strip()
        if not raw:
            continue
        key = next((k for k in _PROBLEM_PLAIN if raw.startswith(k)), None)
        parts.append(_PROBLEM_PLAIN[key] if key else raw)
    return "; ".join(parts) or "the optimiser did not converge"


def _snr(fit: dict) -> float | None:
    p, rms = fit.get("params") or {}, fit.get("residual")
    if "amp" in p and rms:
        return p["amp"] / rms
    return None


def explain_fit(kind: str, fit: dict, settings: dict | None = None) -> str:
    """One or two sentences saying what the fit found and whether to trust it."""
    settings = settings or {}
    if not fit or not fit.get("params"):
        return f"**No usable fit.** {fit.get('message', '') if fit else ''}".strip()
    p, se = fit["params"], fit.get("stderr", {})
    if not fit.get("ok"):
        return (f"**Don't trust this fit:** {_plain_problems(fit.get('message', ''))}. "
                "Its numbers should not be applied. Re-measure with a wider or denser sweep.")
    snr = _snr(fit)
    snr_txt = f" The signal is about {snr:.0f}× the noise." if snr else ""
    if kind == "spectroscopy" and "f1" in p:
        return (f"**Two lines: {p['f1']:.6f} and {p['f2']:.6f} GHz**, split by {(p['f2'] - p['f1']) * 1e3:.2f} MHz. "
                "A split line is the signature of a defect (TLS) hybridising with the qubit.")
    if kind == "spectroscopy":
        return (f"**Qubit found at {p['f0']:.6f} GHz** (± {se.get('f0', 0) * 1e6:.0f} kHz), "
                f"line about {2 * p['hwhm'] * 1e3:.2f} MHz wide.{snr_txt} "
                "This is the frequency to drive the qubit at.")
    if kind == "rabi":
        return (f"**A full flip (π pulse) needs amplitude {p['pi_amp']:.4f}** "
                f"(± {se.get('pi_amp', 0):.4f}). Contrast reaches {p['amp']:.2f} "
                f"(ideal ≈ 0.93 after readout error).{snr_txt}")
    if kind == "ramsey":
        extra = settings.get("extra_detuning")
        txt = f"**Fringes at {p['freq']:.3f} MHz** (± {se.get('freq', 0) * 1e3:.0f} kHz)"
        if extra is not None:
            off_khz = (p["freq"] - extra) * 1e3
            side = "above" if off_khz > 0 else "below"
            txt += (f". After removing the deliberate {extra:g} MHz detuning, the qubit sits "
                    f"**{abs(off_khz):.0f} kHz {side}** the drive")
        return txt + f". Coherence T2* ≈ {p['t2']:.1f} µs.{snr_txt}"
    return "Fit passed its checks."


FIT_PARAM_LABELS = {
    "lorentzian": {"f0": "Peak centre (GHz)", "hwhm": "Half-width (GHz)", "amp": "Peak height",
                   "offset": "Baseline"},
    "double_lorentzian": {"f1": "Lower line (GHz)", "f2": "Upper line (GHz)", "hwhm": "Half-width (GHz)",
                          "a1": "Lower height", "a2": "Upper height", "offset": "Baseline"},
    "rabi": {"pi_amp": "π amplitude", "amp": "Contrast", "offset": "Baseline"},
    "ramsey": {"freq": "Fringe frequency (MHz)", "t2": "T2* (µs)", "amp": "Fringe amplitude",
               "offset": "Baseline", "phase": "Phase (rad)"},
}

# --------------------------------------------------------------------------
# Step feed
# --------------------------------------------------------------------------

KIND_OF_TOOL = {"run_spectroscopy": "spectroscopy", "run_rabi": "rabi", "run_ramsey": "ramsey",
                "quick_check": "quick_check", "readout_check": "readout_check"}


def describe_step(step: dict) -> str:
    """Plain one-liner for the step feed."""
    tool, a = step.get("tool"), step.get("args") or {}
    r = step.get("result_summary") or {}
    if "error" in r:
        return f"Rejected call to `{tool}`: {r['error']}"
    if tool == "start":
        return f"Run started: {a.get('method')} on {a.get('qubit')} for {a.get('hours'):g} h."
    if tool == "quick_check":
        return f"Quick check read P(1) = **{r.get('p1', float('nan')):.3f}** ({r.get('cost_min', 0):.1f} min)."
    if tool == "readout_check":
        return (f"Readout check (no pulse) read P(1) = **{r.get('p1', float('nan')):.3f}**: the readout's "
                f"false-1 rate ({r.get('cost_min', 0):.1f} min).")
    if tool == "record_decision":
        return (f"Decision: **{a.get('hypothesis', '?').replace('_', ' ')}** ({a.get('confidence', 0):.0%}): "
                f"{a.get('plan', '')}")
    if tool == "run_spectroscopy":
        return (f"Spectroscopy {a['start']:.4f}–{a['stop']:.4f} GHz, {a['points']} points "
                f"({r.get('cost_min', 0):.1f} min).")
    if tool == "run_rabi":
        return f"Rabi sweep up to amplitude {a['max_amp']:.3f}, {a['points']} points ({r.get('cost_min', 0):.1f} min)."
    if tool == "run_ramsey":
        return (f"Ramsey up to {a['max_wait']:g} µs with {a['extra_detuning']:g} MHz detuning, "
                f"{a['points']} points ({r.get('cost_min', 0):.1f} min).")
    if tool == "fit":
        return explain_fit(r.get("kind", ""), r, None)
    if tool == "update_params":
        old, new = r.get("old", {}), r.get("new", {})
        bits = []
        if old.get("freq_ghz") != new.get("freq_ghz"):
            bits.append(f"frequency {old['freq_ghz']:.6f} → **{new['freq_ghz']:.6f} GHz** "
                        f"({(new['freq_ghz'] - old['freq_ghz']) * 1e6:+.0f} kHz)")
        if old.get("pi_amp") != new.get("pi_amp"):
            bits.append(f"π amp {old['pi_amp']:.4f} → **{new['pi_amp']:.4f}**")
        if old.get("flux_mhz", 0.0) != new.get("flux_mhz", 0.0):
            bits.append(f"flux {old.get('flux_mhz', 0.0):+.2f} → **{new['flux_mhz']:+.2f} MHz**")
        return "Correction applied: " + ("; ".join(bits) or "no change") + "."
    if tool == "write_note":
        return f"Note: “{a.get('text', '')}”"
    if tool == "read_log":
        return f"Read {len(r.get('steps', []))} past steps from the log."
    if tool == "wait":
        return f"Slept {r.get('waited_h', a.get('hours', 0)):.2f} h → now t = {r.get('now_h', 0):.2f} h."
    return tool or "?"
