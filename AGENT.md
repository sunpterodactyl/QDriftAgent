# agent.md: Keep It Calibrated

Read this first. It is the source of truth for what we are building, for me and for any coding assistant working in this repo.

## One-line summary

A Gemini agent keeps a simulated, drifting qubit in spec for a simulated day. It is benchmarked against two standard scripts, with every result scored against hidden truth.

## The problem

Qubits drift. Labs re-calibrate all day, by hand or on a timer. Tools like Quantum Machines' QUAlibrate run calibration graphs fast, but experts still write the rules for when to recalibrate and what to do when something strange happens. This project tests whether a general reasoning agent can make those decisions instead, and measures where it fails.

## Research question

Given experiments, fitting tools and a memory, can a reasoning agent keep a qubit in spec more of the time, with less measurement overhead, than a fixed schedule or a threshold trigger?

## Hard rules (never break these)

1. Only `twin.py` and `score.py` may read the hidden truth. The agent, tools, baselines and UI never see it.
2. The code computes every number. Gemini decides what to measure and whether a fit is believable. `fitting.py` produces the values.
3. The agent and the baselines use the same tools, the same twin, the same seeds and the same Step format.
4. Seeded RNG everywhere. Same seed means same run.
5. No API keys in the repo. Use `.env` locally and Secret Manager on Cloud Run. `.env` is in `.gitignore`.
6. Metric thresholds are fixed before any run (below). Never change them after seeing results.
7. procedures.md describes methods only, never true values or answers.
8. The view (`app.py`) never calls Gemini or the twin directly. It only calls `runner.py`.

## Architecture (MVC)

- **Model:** `twin.py`, `fitting.py`, `memory.py`, `score.py`. State and rules, no UI, no Gemini.
- **Controller:** `tools.py`, `agent.py`, `baselines.py`, `runner.py`, `cache.py`, `eval.py`. Decides what happens next.
- **View:** `app.py`, with `plots.py` and `explain.py` as helpers. Displays, never decides.

Every policy (agent or baseline) is a generator that yields Steps. Live runs and replays share one view path.

Orchestration: the harness owns the clock, and the agent owns episodes. Each simulated wake-up, the agent gets a short digest (clock, current params, its notebook, last few results, overhead so far). It calls tools until it calls `wait(hours)` or hits the step cap (8 per episode). Long-horizon memory lives in the notebook, not in the context window.

## File skeleton

```
keep-calibrated/
  agent.md                   # this file
  procedures.md              # the method Gemini follows
  profiles/superconducting.yaml     # single qubit
  profiles/superconducting_5q.yaml  # 5-qubit device (extends the above; couplers are layout only)
  twin.py        # Model: hidden truth, drift, events, clock, experiments
  fitting.py     # Model: curve fits (lorentzian, rabi, ramsey)
  memory.py      # Model: RunLog (JSONL) and Notebook
  score.py       # Model: metrics vs truth
  tools.py       # Controller: tool schemas + dispatch + arg validation
  cache.py       # Controller: Gemini response cache by request hash
  agent.py       # Controller: Gemini loop (episodes, wait, guardrails)
  baselines.py   # Controller: fixed schedule, threshold trigger
  runner.py      # Controller: start_run, replay_run; the only entry for the view
  eval.py        # Controller: methods x seeds -> results.csv + chart
  plots.py       # View helper: sweep plots, corrections timeline, device graph, eval chart
  explain.py     # View helper: plain-language fit verdicts, hover/popover help
  app.py         # View: Streamlit, five tabs + past-sessions sidebar
  runs/          # one .jsonl per run, cache.json, results.csv, eval_chart.png
  tests/         # pytest; never calls Gemini (agent tested with a scripted model)
  Dockerfile
  requirements.txt
  .gitignore
```

## Functions to implement

**twin.py:** `load_profile(path)` (supports `extends:`), `Twin(profile, seed, stream=0)` with `now()`, `advance(hours)`, `_drift(dt)`, `_maybe_event()`, `spectroscopy(start, stop, points)`, `rabi(max_amp, points)`, `ramsey(max_wait, points, extra_detuning)`, `quick_check()`, `params()`, `set_params(freq, pi_amp)`, `instrument()` (non-hidden facts), and hidden `truth()`, `truth_at(t)`, `fidelity_now()`, `fidelity_at(t, freq, pi_amp)`, `events()`. Plus `Result` and `Event` records. Multi-qubit: `qubit_ids`, `device_layout`, `make_twin(profile, seed, qubit)`; each qubit is an independent Twin with its own RNG stream. The hidden trajectory depends only on (profile, seed, qubit), never on what a policy measures.

**fitting.py:** `lorentzian(...)`, `rabi_curve(...)`, `ramsey_curve(...)`, `initial_guess(model, x, y)`, `fit(model, x, y) -> {params, stderr, residual, r2, ok, message}`.

**memory.py:** `RunLog(run_id, method, seed)` with `append(step)`, `last(n)`, `query(filter)` (both strip `truth_at_step` by default). `Notebook` with `write(text, sim_time)`, `read()`. `public(step)`, `load_run(run_id)`, `list_runs()`.

**score.py:** `annotate(twin)` (builds `truth_at_step`), `timeline(steps, until=None)`, `in_spec_fraction(steps)`, `overhead_fraction(steps)`, `recovery_times(steps, events)`, `freq_error(steps)`, `score_run(steps)`. Metrics are integrated on a 5-minute grid by rebuilding the twin from the run's start step, not sampled only at step times.

**tools.py:** `TOOL_SCHEMAS`, `Context` (twin, log, notebook, run settings), `dispatch(name, args, ctx)`, `validate_args(name, args, ctx)`, `make_step(...)`, `act(ctx, tool, args, reason)`. `act` is the single tool path for the agent and the baselines.

**cache.py:** `request_key(model, contents, tools)`, `get(key)`, `put(key, response)`, `cached_call(fn, model, contents, tools)`.

**agent.py:** `call_model(contents, tools, system, model)` (the only Gemini call; swap point for other models), `build_digest(ctx)`, `run_episode(ctx, model)`, `run_agent(ctx, model=None)`, `handle_bad_call(error)`, and `chat(question, history, steps, notebook)` (read-only operator chat, truth-free context, no tools). Default model `gemini-4-neon`; override with `GEMINI_MODEL`.

**baselines.py:** `full_recalibration(ctx)`, `fixed_schedule(ctx, every=4)`, `threshold_policy(ctx, p_min=0.9, check_every=1)`. They take the tool `Context` (which holds the twin and the horizon) instead of a bare twin, so they go through `tools.act` exactly like the agent. Stretch: `diagnose_policy(ctx)` (Optimus-style).

**runner.py:** `POLICIES`, `start_run(method, seed, hours, profile, qubit)`, `replay_run(run_id)`, `run_report(steps)`, `live_timeline(steps)`, `run_card(run_id)`, `compare_runs(...)`, `eval_results()`, `chat(...)`, plus developer views `explore_twin`, `device_view`, `calibrate_once`.

**eval.py:** `run_grid(methods, seeds, hours)` (reuses matching completed saved runs unless `--fresh`), `write_results`, `read_results`, `summarise`, `main()`.

**plots.py:** `plot_result(result, fit)`, `plot_timeline(steps, truth_series)`, `plot_truth(...)`, `plot_corrections(steps, timeline)`, `plot_device_graph(view)`, `plot_compare_fidelity(entries)`, `plot_eval(rows)`.

**explain.py:** `METRIC_HELP`, `PLOT_HELP`, `explain_fit(kind, fit, settings)`, `describe_step(step)`.

**app.py:** `sidebar_controls()`, `sidebar_past_sessions()`, `render_step(step)`, `render_timeline(steps, reveal, ...)`, `render_scorecard(report)`, `tab_live()`, `tab_chat()`, `tab_twin()`, `tab_compare()`, `tab_eval()`.

## Agent tools (what Gemini can call)

| Tool | Arguments | Returns |
| --- | --- | --- |
| quick_check | none | P1 after the current pi-pulse, time cost |
| run_spectroscopy | start, stop (GHz), points | data + plot |
| run_rabi | max amplitude, points | data + plot |
| run_ramsey | max wait (us), points, extra detuning (MHz) | data + plot |
| fit | experiment id, model name | params, uncertainty, residual, R², ok, derived calibration candidates |
| update_params | frequency, pi amplitude | confirmation |
| write_note | text | confirmation |
| read_log | last n or a filter | past experiments and fits |
| wait | hours | new clock time; ends the episode |

Every tool also takes a required `reason` (one sentence), which becomes the Step's `reason`.

## Step format (one JSON line per step)

run_id, method, seed, sim_time, tool, args, result_summary, reason (Gemini's one line; a fixed description for baselines), plot_path, current_params, truth_at_step (scorer and replay only), model_usage (agent steps only: calls, prompt and output tokens, cache hit).

- The first step of every run is `start`, whose args hold the run settings (method, hours, profile, qubit, and model for agent runs). The scorer rebuilds the twin from it.
- `sim_time` is the clock after the tool finished.
- `plot_path` is always null: experiment steps store x and y in `result_summary`, and the view redraws plots from that data.

## Twin behaviour

- Hidden: frequency f_q (GHz), drive strength k (sets the true pi amplitude), T1, T2.
- Slow drift: random walk on f_q, slow creep on k.
- Events: frequency jump of 1 to 3 MHz at a random hour; T1 drop for a few hours.
- Every experiment costs simulated minutes, scaled by points and shots. Binomial shot noise on every result.

## Metrics (fixed in advance)

- In-spec time (%): share of hours where true pi-pulse fidelity with current params is at least 0.95
- Overhead (%): share of simulated time spent measuring
- Recovery time (h): hours from an event until back in spec
- Frequency error (MHz): mean of the absolute difference between the estimate and the true f_q
- Gemini cost: calls and tokens per run

Run grid: 3 methods x 3 seeds, 48 simulated hours each (demo runs use 12). Headline chart: in-spec % vs overhead %, by method.

## UI (Streamlit, five tabs)

1. **Live run:** controls, Run button, corrections timeline (truth vs calibration in use, experiment markers, correction stars, out-of-spec bands), plain-language step feed with Gemini's reasons, latest sweep with fit verdict, notebook, gauges, scorecard with truth revealed. Replay mode uses the same view.
2. **Ask the agent:** chat with the agent about a run (truth-free, read-only).
3. **Twin explorer:** hidden trajectory, manual calibration pass, device graph for multi-qubit profiles.
4. **Compare:** the same seed run by all three methods, from saved runs, on a shared time axis.
5. **Evaluation:** headline chart and results table.

Sidebar: profile, qubit, seed, agent status, and **Past sessions** (saved runs; click to replay). Every metric has hover help and every plot a "What is this?" popover.

## Deployment

Cloud Run, region asia-southeast1. Deploy with `gcloud run deploy keep-calibrated --source . --region asia-southeast1 --allow-unauthenticated --set-secrets GEMINI_API_KEY=gemini-key:latest --memory 1Gi --timeout 3600 --min-instances 1 --session-affinity`. Streamlit listens on `$PORT`. Saved runs, results.csv and the demo seed's cache ship inside the image.

## Build plan and status

- [ ] 10:45 Hello-world deployed to Cloud Run; secret created
- [x] 11:40 twin.py + fitting.py working; curves look right
- [x] 12:00 baselines.py + score.py; fixed schedule scored on 48 h
- [x] Lunch: write procedures.md
- [x] 2:00 tools, memory, cache, agent; one Gemini run end to end
- [ ] 2:30 eval.py; results.csv and chart committed (eval.py done; grid not yet run)
- [ ] 3:05 app.py live tab; redeployed (app done; not deployed)
- [ ] 3:30 demo video; final deploy; checklist done

Cut order if behind: ablation, Ramsey, T1-drop events, Compare tab, seeds down to 2. Never cut: deploy, baselines, scoring, the frequency-jump demo moment.

## Submission checklist

- [ ] Live Cloud Run URL runs a fresh calibration end to end
- [ ] Public GitHub repo, open-source licence, no keys
- [ ] README: problem, how it works, how it was checked, how to run
- [ ] results.csv and the chart committed
- [ ] Demo video of 3 minutes or less, built around the frequency-jump moment
- [ ] Replay of the demo seed tested on the deployed URL

## Pitch

"Tools like QUAlibrate already run calibration graphs fast. But someone still has to write the rules for when to recalibrate and what to do when something weird happens. I built a twin that drifts like a real qubit and tested whether Gemini can make those calls, against the standard policies, on a system where I know the truth."

Never pitch it as "Gemini reads plots." It runs experiments, decides what to do next, and checks its own result.

## Claims

Can claim: a reproducible benchmark with hidden truth; a measured comparison against standard policies; a clean split where Gemini decides and the code measures.

Cannot claim: it works on real hardware; it beats NVIDIA Ising, k-agents or QUAlibrate; the drift model matches a specific device.

Prior work to credit: Google's Optimus calibration graph (Kelly et al., 2018), Quantum Machines QUAlibrate, Oxford k-agents, NVIDIA Ising Calibration.

## Non-goals

Multi-agent setups, agent frameworks, vector-database memory, real hardware, two-qubit gates, randomized benchmarking, React front end.
