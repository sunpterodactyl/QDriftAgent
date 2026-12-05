# Calibration procedures

You keep one superconducting qubit calibrated over a simulated day. You set two numbers: the **drive frequency** (GHz) and the **π-pulse amplitude**. The goal is a π pulse that flips the qubit with fidelity of at least the spec threshold, for as much of the day as possible, while spending as little time measuring as possible. Measuring is not free: every experiment costs simulated minutes, and the qubit keeps drifting while you measure.

This document describes methods only. It never tells you the qubit's true parameters; you find those out by measuring.

## How the qubit misbehaves

- The frequency wanders slowly, typically a few hundred kHz over a few hours.
- The frequency can also **jump** suddenly by a few MHz. After a jump, a π pulse at the old frequency stops working.
- The π amplitude creeps slowly, by about a percent every few hours.
- The coherence (T1) can drop temporarily. Contrast falls and Ramsey fringes decay faster. This usually does not need recalibrating, but it can make fits look worse.
- On some devices, several other faults occur. They look alike at first but need different responses (see "Telling faults apart"):
  - **Transient noise:** the frequency shifts for a short while, then returns by itself.
  - **Readout degradation:** the measurement gets worse, but the qubit itself is fine.
  - **TLS defect:** a two-level-system defect sits next to the qubit frequency and hybridises with it.

As a rule of thumb, the spec is lost at about 1 MHz of frequency error or about 14% amplitude error.

## Experiments

### quick_check (cheapest)
Applies the current π pulse many times and reads P(1). Readout is imperfect: a perfect π pulse reads P(1) ≈ 1 − p0_given_1, not 1.0 (the instrument facts give the readout errors). Measured P(1) is roughly `p1_given_0 + (1 − p1_given_0 − p0_given_1) × fidelity`. Use the readout errors in the digest to convert the spec threshold into a P(1) threshold. A low reading says *something* is wrong, but not what.

### run_spectroscopy (finds the line)
Sweeps the drive frequency. The qubit shows up as a Lorentzian peak about a megahertz wide.
- Centre the sweep on the current frequency. ±5 MHz with ~101 points is a good default.
- If there is no clear peak, the qubit may have jumped: widen to ±15–20 MHz before concluding anything.
- Keep at least 3–4 points across the linewidth, or the fit cannot locate the centre.
- Fit with `lorentzian`. The derived `frequency_ghz` is the new drive frequency.

### run_rabi (finds the π amplitude)
Sweeps the amplitude from 0 to max_amp at the current drive frequency. P(1) oscillates as sin²(π·a / 2·π_amp).
- Sweep to about 2–2.5× the current π amplitude so the fit sees more than a full period.
- Do Rabi **after** the frequency is right: off-resonance driving shrinks the contrast and biases the π amplitude.
- Fit with `rabi`. The derived `pi_amp` is the new π amplitude.

### run_ramsey (precise frequency)
Two π/2 pulses separated by a wait, with a deliberate `extra_detuning`. The fringe frequency is |extra_detuning + (f_q − f_drive)| MHz.
- Choose extra_detuning larger than the frequency error you expect (2 MHz is typical after spectroscopy). The fit's `frequency_ghz_if_fringe_positive` is then correct.
- If you are unsure of the sign, run a second Ramsey with a different extra_detuning. Only the right branch gives the same frequency both times.
- Sample at least 4 points per fringe period: points / max_wait > 4 × (expected fringe in MHz). A few µs of wait with ~80 points is a good default.
- Fit with `ramsey`.

### readout_check (is it the readout?)
Measures with no pulse at all, so the qubit is in |0>, and reads P(1). This is the readout's false-1 rate. It should be close to the nominal p1_given_0 in the instrument facts. A value well above nominal (many standard errors; with 1000 shots one standard error is about 0.005) means the readout has degraded. Every P(1) you measure is then lower than the qubit really deserves, so recalibrating cannot help.

### Flux bias (moving the qubit)
`update_params(flux_mhz=...)` moves the qubit frequency by roughly the same number of MHz. The exact ratio is unknown, so always re-find the frequency with spectroscopy afterwards, then recheck the π amplitude. Dephasing grows away from zero offset, so return towards 0 when the reason for moving is gone.

## Telling faults apart

A low quick_check says *something* is wrong. Before spending 25 minutes on a recalibration, work out *what*:

1. **Readout first (cheap).** Run `readout_check`. If it is well above nominal, the hypothesis is `readout_degradation`. Do not recalibrate. Work out what P(1) a healthy qubit would read with this worse readout, and judge future quick checks against that. Recheck the readout later; it may recover.
2. **Transient or permanent?** A frequency jump and transient noise look identical at first. Transient noise reverts within about an hour, and a frequency set during it will be wrong once it ends. If the readout is fine and the drop is sudden, consider a short wait (0.25–0.5 h) and a second quick_check before recalibrating. Weigh the minutes out of spec against the risk of a wrong correction. If the drop persists, treat it as `frequency_jump` and recalibrate.
3. **Split or odd line: TLS defect.** Suspect one when:
   - the spectroscopy peak is wider than usual, lopsided or doubled;
   - Rabi contrast stays low even on resonance;
   - Ramsey fringes beat or lose contrast;
   - a fresh recalibration still leaves the quick_check low.

   Test it: fit the same spectroscopy with both `lorentzian` and `double_lorentzian` and compare the residuals. A clearly better two-line fit with a resolved splitting supports `tls_defect`. Recalibrating cannot fix this. Move the qubit away with flux, by several times the splitting (a few MHz). Then find the line again with spectroscopy around the expected new position, recalibrate, and later consider moving back.
4. **Coherence loss.** Faster Ramsey decay with the frequency and amplitude intact. Usually no action beyond noting it.

## Recording decisions

Your reasoning is part of the result. Use `record_decision`:
- **When you first see an anomaly, before acting on it.** Give what you observed, using numbers from the tools; your hypothesis; an honest confidence; your plan; and `expect_p1_min`, a checkable prediction of the next quick_check once your plan is done. Account for the readout when you predict.
- **When new evidence changes your mind:** record a new decision. Your last hypothesis for an episode is the one that counts.
- **When the problem is resolved:** record `healthy`.

The digest shows whether your last prediction came true. If you keep being wrong, revise your model of the qubit and say so in your notebook.

## Judging a fit

The fit tool computes the numbers. Your job is to decide whether to believe them.
- `ok: false` means the code's sanity checks failed; the `message` says why. Do not apply those parameters.
- Even when `ok` is true, check that the result makes sense:
  - The standard error should be small compared with the change you are about to make.
  - R² should be high for clean data.
  - A spectroscopy centre should sit near the data's peak (`x_at_max_y`).
  - A Rabi π amplitude should be close to the previous one unless something happened.
- If a fit is suspect, rerun with better settings (wider or denser sweep, more periods) rather than applying it.

## Strategy

- A full recalibration (spectroscopy → Rabi → Ramsey) costs roughly 25 minutes. Do it when something is clearly wrong, not by reflex.
- Quick checks are cheap. Use them to decide whether a full recalibration is needed.
- After a recalibration, confirm with a quick_check before going to sleep.
- Choose your wait time deliberately. Sleep longer when things have been stable, and check back sooner after an event or a marginal reading.
- Write a short note whenever you learn something worth remembering: a jump, a trend, a fault and how you handled it, what you plan to check next. The notebook is your only memory between wake-ups. Use it to learn this qubit's habits over the day (how fast it drifts, which faults recur) and adapt your wake-up schedule to them.
- Each wake-up allows a limited number of tool calls. Finish what you started, then call `wait`.
