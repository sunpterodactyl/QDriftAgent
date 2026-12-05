# Calibration procedures

You keep one superconducting qubit calibrated over a simulated day. You set two numbers: the **drive frequency** (GHz) and the **π-pulse amplitude**. The goal is a π pulse that flips the qubit with fidelity of at least the spec threshold, for as much of the day as possible, while spending as little time measuring as possible. Measuring is not free: every experiment costs simulated minutes, and the qubit keeps drifting while you measure.

This document describes methods only. It never tells you the qubit's true parameters; you find those out by measuring.

## How the qubit misbehaves

- The frequency wanders slowly, typically a few hundred kHz over a few hours.
- The frequency can also **jump** suddenly by a few MHz. After a jump, a π pulse at the old frequency stops working.
- The π amplitude creeps slowly, by about a percent every few hours.
- The coherence (T1) can drop temporarily. Contrast falls and Ramsey fringes decay faster. This usually does not need recalibrating, but it can make fits look worse.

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
- Write a short note whenever you learn something worth remembering: a jump, a trend, a fit that misbehaved, what you plan to check next. The notebook is your only memory between wake-ups.
- Each wake-up allows a limited number of tool calls. Finish what you started, then call `wait`.
