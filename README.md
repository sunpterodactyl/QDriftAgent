# Keep It Calibrated (QDriftAgent)

A Gemini agent tries to keep a simulated, drifting qubit in spec for a simulated day. It is benchmarked against two standard recalibration policies, and every result is scored against hidden truth.

> Status: everything in the plan is built, including a **faults scenario** where problems need diagnosis rather than just recalibration, a **decision stream** (the agent's hypotheses, predictions and reasoning) and a live **tool-call stream**. The base-scenario results are committed. Still to do: the faults-scenario grid, then deploy. See [AGENT.md](AGENT.md) for the full plan and the rules.

## The problem

Qubits drift. Labs recalibrate all day, either by hand or on a timer. Tools such as Quantum Machines' QUAlibrate run calibration graphs quickly, but experts still write the rules for *when* to recalibrate and *what to do* when something odd happens. This project asks a question:

**Can a general reasoning agent make those decisions, keeping a qubit in spec more of the time and with less measurement overhead than a fixed schedule or a threshold trigger?**

We can only measure that against a system where we know the truth, so the first piece is a digital twin.

## How it works

```
procedures.md                       the method the agent follows (methods only, no true values)
profiles/superconducting.yaml       single-qubit profile: hidden truth, drift, events, noise, costs
profiles/superconducting_faults.yaml  faults scenario: noise bursts, readout drift, TLS defects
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
app/bus.py        Controller: event bus that streams every tool call while a run is in progress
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

### The faults scenario: where Gemini earns its keep

In the base scenario every anomaly has the same fix (recalibrate), so a 10-line threshold rule does about as well as Gemini. `superconducting_faults.yaml` adds faults that **look the same at first but need different responses**:

| Fault | What you see | Right response | What a fixed rule does |
|---|---|---|---|
| Noise burst | P(1) drops sharply | Wait and recheck: it reverts within the hour | Recalibrates during the burst, then is wrong once it ends |
| Readout drift | P(1) reads low for hours | `readout_check` shows the readout is bad; leave the qubit alone | Recalibrates a healthy qubit every hour |
| TLS defect | Low P(1); spectroscopy line split or broad | Confirm with a two-line fit, move the qubit with flux, recalibrate | Recalibrates onto a split line; stays out of spec for hours |

The agent has the tools to tell them apart: `readout_check`, a `double_lorentzian` fit, and a flux bias. It also records each diagnosis with `record_decision`: what it saw, its hypothesis, its confidence, its plan, and a **checkable prediction**. The code then checks each prediction against the next measurement and scores each diagnosis against the hidden fault.

In a first 14 h test on seed 1, the agent correctly called two noise bursts (it waited instead of recalibrating) and a frequency jump (it first suspected another transient, then revised after rechecking). The results were 80.5% in spec at 5.5% overhead, against 75% at about 13% for both rules.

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
- **Tool calls:** every call streams in live from the run's event bus, shown with ⏳ as it starts and ✅ or ⛔ when it finishes, along with its arguments, result and the policy's reason.
- **Decisions:** the agent's decision cards: what it saw, its hypothesis and confidence, its plan, its prediction and whether it came true, plus an expandable view of Gemini's reasoning (thought summary). With truth revealed, each card also shows which hidden fault was really active.
- **Step feed** in plain language, the **latest experiment** with its fit and verdict, and the agent's **notebook**.
- At the end, a **scorecard**: in spec, overhead, frequency error, recovery time, wasted recalibration, Gemini calls, and for the agent the diagnosis metrics. It ends with an **event stream** listing each hidden fault, when the agent noticed it, and what it concluded.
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

### Recording the demo without calling Gemini

The faults demo run (Gemini agent, `superconducting_faults.yaml`, seed 1, Q0, 14 h) is committed with its cached responses, so it can be shown two ways at no API cost:

- **Replay:** open it from **Past sessions** in the sidebar. Everything appears at once.
- **Streamed replay (recommended):** in Live run, pick the run under "Or replay a saved run" and press **▶ Replay**. It plays back through the live view, re-streaming every tool call, with no Gemini calls and no cache. It behaves the same everywhere, including Cloud Run.
- **Live re-run from cache:** start the app with `AGENT_CACHE_ONLY=1 streamlit run app/app.py`, pick those exact settings and press **Run**. This only works on the machine type that recorded the run (here, an Apple Silicon Mac): fit results differ in the last few digits between CPU types, which changes later requests. Cache-only mode never calls Gemini; an uncached request stops the run with a message.

### Evaluation

```bash
python app/eval.py --workers 3                                     # base scenario: 3 methods × seeds 1-3 × 48 h
python app/eval.py --profile superconducting_faults.yaml --workers 3   # faults scenario
python app/eval.py --methods threshold fixed_schedule --hours 12   # baselines only, free
python app/eval.py --status                                        # progress, safe while a grid runs
```

The base scenario writes `runs/results.csv` and `runs/eval_chart.png`; other scenarios write `runs/results_<profile>_<qubit>.csv` and a matching chart. The Evaluation and Compare tabs show the scenario selected in the sidebar. Completed saved runs with the same settings (and, for the agent, the same model) are reused, so rerunning only pays for missing runs. Pass `--fresh` to force new runs.

### The agent

- Put `GEMINI_API_KEY=...` in `.env` (locally) or use Secret Manager on Cloud Run. `GEMINI_MODEL` overrides the default model (`gemini-4-neon`). Agent runs record the model in their start step and run ID, so runs from different models stay distinguishable.
- At each wake-up the agent gets a digest: clock, current calibration (including flux), instrument facts, notebook, recent steps, and **its last decision with whether its prediction came true**. It then calls tools until it calls `wait(hours)` or reaches the cap of 10 calls.
- Gemini's thought summaries (`include_thoughts`) are saved with each step and shown in the decision cards.
- Every tool call carries a one-line `reason`, which is what you see in the feed and on chart hovers.
- The agent and the baselines go through the same `tools.act` path, with the same limits and the same Step format.
- Gemini responses are cached in `runs/cache.json.gz` (gzip-compressed JSON) by request hash, so re-running a seed with the same code and prompt is deterministic and free. Changing the prompt or `procedures.md` changes the requests, so they miss the cache. Saved runs always replay in the UI from their `.jsonl` logs, without the cache. Set `AGENT_CACHE=0` to disable the cache.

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
- the multi-qubit profile;
- the faults scenario: each fault in its forced window; a burst reverting; readout drift fooling quick_check but not readout_check; a TLS defect capping fidelity until flux moves the qubit; the two-line fit; the base profile's events unchanged;
- record_decision validation, prediction outcomes, diagnosis scoring, wasted-recalibration minutes;
- the event bus: every call streamed in order as started/finished, a crashing subscriber never stopping a run.

## Docker and Cloud Run

The image is `python:3.12-slim`. Streamlit listens on `$PORT` (Cloud Run sets it to 8080) and runs as a non-root user. `.dockerignore` keeps `.env`, `.venv` and the tests out of the image.

```bash
# local test (native build: fast on Apple Silicon)
docker build -t keep-calibrated:local .
docker run --rm -p 8080:8080 -e AGENT_CACHE_ONLY=1 keep-calibrated:local   # http://localhost:8080
# (Cloud Run is linux/amd64; `gcloud run deploy --source .` builds that remotely on Cloud Build,
#  so you never need the slow emulated `--platform linux/amd64` build locally)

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
- **Wasted recalibration (min):** sweep minutes started while the qubit was already in spec.
- **Diagnosis (agent only, from `record_decision`):** detection rate, detection latency, diagnosis accuracy and prediction hit rate. The exact rules are in [AGENT.md](AGENT.md) and `app/score.py`, and were fixed before any faults-scenario run.

## What this can and cannot claim

It can claim a reproducible benchmark with hidden truth, and a clean split in which Gemini decides and the code measures. It cannot claim that it works on real hardware, or that the drift model matches any specific device.

Prior work: Google's Optimus calibration graph (Kelly et al., 2018), Quantum Machines QUAlibrate, Oxford k-agents, NVIDIA Ising Calibration.

## License

See [LICENSE](LICENSE).
