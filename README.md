# Keep It Calibrated (QDriftAgent)

A Gemini agent tries to keep a simulated, drifting qubit in spec for a simulated day. It is benchmarked against two standard recalibration policies, and every result is scored against hidden truth.

> Status: everything in the plan is built: twin, fitting, scoring, both baselines, the Gemini agent with operator chat, the evaluation grid, and all five UI tabs. Still to do: run the evaluation grid with Gemini, then deploy. See [AGENT.md](AGENT.md) for the full plan and the rules.

## The problem

Qubits drift. Labs recalibrate all day, either by hand or on a timer. Tools such as Quantum Machines' QUAlibrate run calibration graphs quickly, but experts still write the rules for *when* to recalibrate and *what to do* when something odd happens. This project asks a question:

**Can a general reasoning agent make those decisions, keeping a qubit in spec more of the time and with less measurement overhead than a fixed schedule or a threshold trigger?**

We can only measure that against a system where we know the truth, so the first piece is a digital twin.

## How it works

```
procedures.md                       the method the agent follows (methods only, no true values)
profiles/superconducting.yaml       single-qubit profile: hidden truth, drift, events, noise, costs
profiles/superconducting_5q.yaml    five-qubit device (extends the single-qubit profile)
app/twin.py       Model: drifting qubits, the clock, experiments
app/fitting.py    Model: Lorentzian / Rabi / Ramsey fits with uncertainties
app/memory.py     Model: RunLog (JSONL) and the agent's Notebook
app/score.py      Model: metrics against hidden truth
app/tools.py      Controller: tool schemas, validation, dispatch (shared by agent and baselines)
app/baselines.py  Controller: full recalibration, fixed schedule, threshold trigger
app/agent.py      Controller: Gemini loop (episodes, wait, step cap) and the operator chat
app/cache.py      Controller: Gemini response cache by request hash
app/runner.py     Controller: the only entry point the UI may call
app/eval.py       Controller: methods × seeds grid -> runs/results.csv + runs/eval_chart.png
app/plots.py      View helper: sweep plots, corrections timeline, device graph
app/explain.py    View helper: plain-language fit verdicts and hover help
app/app.py        View: Streamlit
tests/            pytest suite (no Gemini calls: the agent is tested with a scripted model)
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

The **Live run** tab runs a policy (the Gemini agent, a fixed schedule or a threshold trigger) and streams it:
- **Corrections timeline:** frequency, π amplitude and fidelity over time. The true values (black) sit next to the calibration in use (blue steps). Markers show each spectroscopy, Rabi, Ramsey and quick check, and stars show applied corrections. Hover any marker for the reason the policy gave. You see the qubit jump, fall out of spec (red shading) and get pulled back.
- **Step feed** in plain language, the **latest experiment** with its fit and verdict, the agent's **notebook**, and, at the end, a **scorecard** (in spec, overhead, frequency error, recovery time, Gemini calls).
- **Replay:** any saved run in `runs/` goes through the same view.

The **Ask the agent** tab is a chat with the agent about the current run, a saved run, or calibration in general. It sees the run log and its notebook, never the hidden truth, and it cannot run experiments. Conversations are saved to `runs/chats/` and listed in a searchable pane on the left, so you can reopen and continue any past chat. That folder is kept out of git and the Docker image.

The **Twin explorer** also shows a **device graph** when the profile has several qubits (try `superconducting_5q.yaml`). Nodes are coloured by fidelity and couplers labelled with the frequency gap; click a qubit to inspect it.

**Compare** puts saved runs of the same seed side by side: a fidelity overlay of every policy plus each run's corrections timeline on a shared time axis. **Evaluation** shows the headline chart (in-spec % vs overhead %) and the results table from `runs/results.csv`. The sidebar's **Past sessions** pane lists saved runs with their scores; click one to replay it.

Every metric has a hover explanation and every plot a "What is this?" popover. Fit results are written as plain sentences rather than "ok/converged".

**Without a UI:**

```bash
python app/runner.py preview --seed 1 --hours 48 --at 8           # PNGs to runs/preview/
python app/runner.py run --method threshold --seed 1 --hours 48   # run + score a baseline
python app/runner.py run --method agent --seed 1 --hours 12 -v    # run the Gemini agent
```

### Evaluation

```bash
python app/eval.py --workers 3        # 3 methods × seeds 1-3 × 48 h
python app/eval.py --methods threshold fixed_schedule --hours 12   # baselines only, free
```

This writes `runs/results.csv` and `runs/eval_chart.png`. Completed saved runs with the same settings (and, for the agent, the same model) are reused, so rerunning only pays for missing runs. Pass `--fresh` to force new runs.

### The agent

- Put `GEMINI_API_KEY=...` in `.env` (locally) or use Secret Manager on Cloud Run. `GEMINI_MODEL` overrides the default model (`gemini-4-neon`). Agent runs record the model in their start step and run ID, so runs from different models stay distinguishable.
- At each wake-up the agent gets a digest: clock, current calibration, instrument facts, notebook and recent steps. It then calls tools until it calls `wait(hours)` or reaches the cap of 8 calls.
- Every tool call carries a one-line `reason`, which is what you see in the feed and on chart hovers.
- The agent and the baselines go through the same `tools.act` path, with the same limits and the same Step format.
- Gemini responses are cached in `runs/cache.json` by request hash, so replaying a seed is deterministic and free. Set `AGENT_CACHE=0` to disable the cache.

### Tests

```bash
pytest
```

The suite covers the following, and never calls Gemini:
- seed determinism, and truth that stays the same regardless of chunking or which experiments ran;
- the guaranteed demo jump;
- experiment costs;
- argument validation;
- a calibrated qubit sitting above 0.99 fidelity and a jump pushing it below spec;
- a full calibration pass that recovers truth on several seeds: frequency within 100 kHz, π amplitude within 3%, Ramsey fringe within 30 kHz;
- noise-only and out-of-range data being flagged `ok = False`;
- tool validation, baselines reaching the horizon and recovering from the jump, reproducible runs;
- the agent loop with a scripted model: rejected calls, nudges, the step cap, a missing key;
- no hidden truth in the agent's digest, its log reads or the chat context;
- the multi-qubit profile.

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
