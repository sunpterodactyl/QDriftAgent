# Keep It Calibrated (QDriftAgent)

A Gemini agent tries to keep a simulated, drifting qubit in spec for a simulated day. It is benchmarked against two standard recalibration policies, and every result is scored against hidden truth.

> Status: the digital twin, the fitting and a developer viewer are built. The agent, baselines, scoring and evaluation are next (see [AGENT.md](AGENT.md) for the full plan and the rules).

## The problem

Qubits drift. Labs recalibrate all day, either by hand or on a timer. Tools such as Quantum Machines' QUAlibrate run calibration graphs quickly, but experts still write the rules for *when* to recalibrate and *what to do* when something odd happens. This project asks a question:

**Can a general reasoning agent make those decisions, keeping a qubit in spec more of the time and with less measurement overhead than a fixed schedule or a threshold trigger?**

We can only measure that against a system where we know the truth, so the first piece is a digital twin.

## How it works

```
profiles/superconducting.yaml   device profile: hidden truth, drift, events, noise, costs
app/twin.py      Model: the drifting qubit, its clock and its experiments
app/fitting.py   Model: Lorentzian / Rabi / Ramsey fits with uncertainties
app/plots.py     View helper: sweep plots, truth trajectory, timeline
app/runner.py    Controller: the only entry point the UI may call
app/app.py       View: Streamlit
tests/           pytest suite for the twin and the fits
```

### The twin (`app/twin.py`)

A single transmon with four hidden parameters: frequency `f_q`, π-pulse amplitude, `T1` and `T2`.

- **Drift:** a random walk on `f_q` (0.18 MHz/√h), plus a slow systematic creep and a small random walk on the π amplitude.
- **Events:** frequency jumps of 1–3 MHz (Poisson, about one a day) and T1 drops to 15% for 1–4 h. Every seed is guaranteed one jump between hours 3 and 9, so every run has a "something broke" moment.
- **Experiments:** each one returns a `Result` record (`id, kind, x, y, params, sim_time, cost_min`) with binomial shot noise and readout (SPAM) error:
  - `spectroscopy(start, stop, points)`: a Lorentzian line around `f_q`.
  - `rabi(max_amp, points)`: the generalised Rabi formula at the current drive frequency. Frequency error lowers the contrast and shifts the apparent π amplitude, just as on hardware.
  - `ramsey(max_wait, points, extra_detuning)`: the fringe frequency is `extra_detuning + (f_q − f_drive)` in MHz, decaying with `T2`.
  - `quick_check()`: one shot-heavy point using the current π pulse.
- **Cost:** experiments take simulated minutes (setup plus a per-point charge). The clock moves forward while you measure, and the qubit keeps drifting.
- **Fidelity:** the true π-pulse fidelity uses the current `(freq, pi_amp)`. With the 100 ns pulse, the 0.95 spec is lost at about 1.1 MHz of frequency error or about 14% amplitude error.

**Reproducibility.** The seed spawns three independent RNG streams (drift, events, measurement). Drift is generated on a fixed 1-minute grid, in fixed-size blocks. As a result, **the hidden trajectory depends only on the seed**. It does not depend on which experiments a policy runs or on how the clock was advanced, so the agent and the baselines face exactly the same qubit.

**Hidden truth.** `truth()`, `truth_at(t)`, `fidelity_now()` and `events()` exist for the scorer and for replay. Policies only ever receive `Result` records, `params()` and `instrument()` (limits, shot counts, costs).

### Fitting (`app/fitting.py`)

`fit(model, x, y) -> {params, stderr, residual, r2, ok, message}` for `lorentzian`, `rabi` and `ramsey`. Initial guesses are data-driven: peak and half-width for spectroscopy, a zero-padded FFT for the oscillations, and four starting phases for Ramsey. `ok` means the optimiser converged *and* the result passes sanity checks: finite errors, enough contrast above the noise floor, the peak inside the sweep, a determined π amplitude and fringe frequency. Whether a fit is *believable* is left to the agent. The code produces the numbers.

## How to run

Requires Python 3.12+ (tested on 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### View the simulation

**Interactive viewer (Streamlit):**

```bash
streamlit run app/app.py
```

The **Twin explorer** tab shows:
- the hidden trajectory for any seed: `f_q`, π amplitude, T1, and the fidelity you would get if nobody ever recalibrated, with events marked and out-of-spec time shaded;
- a manual calibration pass (spectroscopy → Rabi → Ramsey) at any hour, with adjustable sweep settings. You see the raw data, the fit, the fit's verdict, an optional truth overlay, and fidelity before and after.

The other tabs (Live run, Compare, Evaluation) are placeholders until the agent and baselines land.

**Without a UI:** write PNGs to `runs/preview/`:

```bash
python app/runner.py --seed 1 --hours 48 --at 8
```

### Tests

```bash
pytest
```

The suite covers:
- seed determinism, and truth that stays the same regardless of chunking or which experiments ran;
- the guaranteed demo jump;
- experiment costs;
- argument validation;
- a calibrated qubit sitting above 0.99 fidelity and a jump pushing it below spec;
- a full calibration pass that recovers truth on several seeds: frequency within 100 kHz, π amplitude within 3%, Ramsey fringe within 30 kHz;
- noise-only and out-of-range data being flagged `ok = False`.

## Docker and Cloud Run

The image is `python:3.12-slim`. Streamlit listens on `$PORT` (Cloud Run sets it to 8080) and runs as a non-root user. `.dockerignore` keeps `.env`, `.venv` and the tests out of the image.

```bash
# local (use --platform on Apple Silicon: Cloud Run is amd64)
docker build --platform linux/amd64 -t keep-calibrated .
docker run --rm -p 8080:8080 --env-file .env keep-calibrated   # http://localhost:8080

# deploy
gcloud run deploy keep-calibrated --source . --region asia-southeast1 \
  --allow-unauthenticated --set-secrets GEMINI_API_KEY=gemini-key:latest \
  --memory 1Gi --timeout 3600 --min-instances 1
```

**Storage:** there is no database. Saved runs, `results.csv` and the Gemini cache are committed under `runs/` and shipped inside the image, so replays work on any instance. Runs started live on Cloud Run are written to the container's in-memory filesystem: they last only as long as that instance and are not shared between instances. That is fine for the demo. If you need live runs to persist, mount a Cloud Storage bucket at `runs/` (Cloud Run volume mounts).

## Metrics (fixed before any run)

- **In-spec time (%):** the share of hours where the true π-pulse fidelity with the current params is ≥ 0.95.
- **Overhead (%):** the share of simulated time spent measuring.
- **Recovery time (h):** hours from an event until the qubit is back in spec.
- **Frequency error (MHz):** the mean absolute difference between the estimated and the true `f_q`.
- **Gemini cost:** calls and tokens per run.

## What this can and cannot claim

It can claim a reproducible benchmark with hidden truth, and a clean split in which Gemini decides and the code measures. It cannot claim that it works on real hardware, or that the drift model matches any specific device.

Prior work: Google's Optimus calibration graph (Kelly et al., 2018), Quantum Machines QUAlibrate, Oxford k-agents, NVIDIA Ising Calibration.

## License

See [LICENSE](LICENSE).
