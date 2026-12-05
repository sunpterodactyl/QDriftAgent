"""Streamlit view. Displays, never decides.

Rule 8: this module only calls runner.py (plus the view helpers plots.py and
explain.py). It never imports twin, fitting, score or Gemini.

Run locally:
    streamlit run app/app.py
"""

from __future__ import annotations

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import explain  # noqa: E402
import plots  # noqa: E402
import runner  # noqa: E402
from explain import METRIC_HELP, PLOT_HELP  # noqa: E402

st.set_page_config(page_title="Keep It Calibrated", page_icon="⚛️", layout="wide")

EXPERIMENT_TOOLS = {"run_spectroscopy", "run_rabi", "run_ramsey"}


# --------------------------------------------------------------------------
# Cached runner calls (explorer is deterministic per seed)
# --------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _explore(seed, hours, profile, qubit):
    return runner.explore_twin(seed, hours, profile, qubit=qubit)


@st.cache_data(show_spinner=False)
def _device(seed, hour, profile):
    return runner.device_view(seed, hour, profile)


@st.cache_data(show_spinner=False)
def _calibrate(seed, at_hour, profile, qubit, cfg):
    return runner.calibrate_once(seed, at_hour, profile, qubit=qubit, **dict(cfg))


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def show_figure(fig, clear_figure: bool = True) -> None:
    """Draw a matplotlib figure and free it (live runs redraw plots many times)."""
    import matplotlib.pyplot as plt

    st.pyplot(fig, clear_figure=clear_figure)
    plt.close(fig)


def help_popover(kind: str, label: str = "ℹ️ What is this?") -> None:
    with st.popover(label):
        st.markdown(PLOT_HELP[kind])


def fit_table(model: str, fit: dict) -> None:
    labels = explain.FIT_PARAM_LABELS.get(model, {})
    rows = [{"parameter": labels.get(k, k), "value": v, "± (1σ)": fit["stderr"].get(k)}
            for k, v in fit["params"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "parameter": st.column_config.TextColumn(help="What the fitted number means."),
        "value": st.column_config.NumberColumn(format="%.6g", help="Best-fit value."),
        "± (1σ)": st.column_config.NumberColumn(format="%.2g",
                                                help="Standard error: the true value is within ± this about 68% of the time."),
    })


def render_fit_block(kind: str, result: dict, fit: dict | None, truth: dict | None = None,
                     key: str = "") -> None:
    """Experiment plot, plain-language verdict, parameters (with hover help)."""
    head, pop = st.columns([4, 1])
    head.markdown(f"**{ {'spectroscopy': 'Spectroscopy', 'rabi': 'Rabi', 'ramsey': 'Ramsey'}.get(kind, kind)}**")
    with pop:
        help_popover(kind, "ℹ️")
    show_figure(plots.plot_result(result, fit, truth), clear_figure=True)
    if fit:
        st.markdown(explain.explain_fit(kind, fit, result.get("settings") or result.get("params")))
        with st.expander("Fit details"):
            fit_table(fit["model"], fit)
            c1, c2, c3 = st.columns(3)
            c1.metric("Residual", f"{fit['residual']:.3f}", help=METRIC_HELP["residual"])
            c2.metric("R²", f"{fit['r2']:.3f}", help=METRIC_HELP["r2"])
            c3.metric("Cost", f"{result.get('cost_min', 0):.1f} min", help=METRIC_HELP["measure_time"])
    else:
        st.caption("Not fitted yet.")


@st.cache_data(show_spinner=False, max_entries=500)
def _run_card(run_id: str, mtime: float) -> dict:  # mtime busts the cache when a run grows
    return runner.run_card(run_id)


def _ago(ts: float) -> str:
    import time

    d = max(0, time.time() - ts)
    for unit, sec in (("d", 86400), ("h", 3600), ("min", 60)):
        if d >= sec:
            return f"{int(d // sec)} {unit} ago"
    return "just now"


METHOD_ICON = {"agent": "🤖", "fixed_schedule": "🗓️", "threshold": "🩺"}


def sidebar_past_sessions(limit: int = 12) -> None:
    """Saved runs, newest first. Clicking one opens it in the Live run tab."""
    st.sidebar.divider()
    st.sidebar.subheader("Past sessions")
    runs = runner.list_runs()
    if not runs:
        st.sidebar.caption("No runs yet. Runs you start are saved here automatically.")
        return
    methods = sorted({r["method"] for r in runs if r.get("method")})
    pick = st.sidebar.multiselect("Show", methods, default=methods, format_func=plots.method_label,
                                  label_visibility="collapsed", placeholder="Filter by policy")
    shown = [r for r in runs if r.get("method") in pick][:limit]
    active = st.session_state.get("live_run_id")
    for r in shown:
        c = _run_card(r["run_id"], r["mtime"])
        icon = METHOD_ICON.get(c["method"], "•")
        name = plots.method_label(c["method"], c["model"])
        score_txt = (f"{c['in_spec_pct']:.0f}% in spec · {c['overhead_pct']:.1f}% overhead"
                     if c["in_spec_pct"] is not None else "not scored")
        status = ("⛔ stopped early" if c["error"]
                  else "" if c["hours"] and c["reached_h"] >= c["hours"] - 1e-6 else "⏸ incomplete")
        label = (f"{icon} **{name}**  \nseed {c['seed']} · {c['hours']:g} h · {c['qubit']} · "
                 f"{_ago(r['mtime'])}  \n{score_txt} {status}")
        if st.sidebar.button(label, key=f"past_{r['run_id']}", width="stretch",
                             type="primary" if r["run_id"] == active else "secondary",
                             help=f"Open {r['run_id']} in the Live run tab"):
            st.session_state["live_steps"] = runner.load_steps(r["run_id"])
            st.session_state["live_run_id"] = r["run_id"]
            # Show it under its own profile / qubit / seed, so nothing from
            # another qubit is displayed against this selection.
            st.session_state["profile_pick"] = c["profile"]
            st.session_state["qubit_pick"] = c["qubit"]
            st.session_state["seed_pick"] = int(c["seed"])
            st.toast(f"Opened {name} ({c['qubit']}, seed {c['seed']}) in Live run", icon=icon)
            st.rerun()
    if len(runs) > len(shown):
        st.sidebar.caption(f"Showing {len(shown)} of {len([r for r in runs if r.get('method') in pick])}. "
                           "All runs are listed in Compare.")


def sidebar_controls() -> dict:
    st.sidebar.header("Simulation")
    profiles = runner.list_profiles()
    # Pending selections from Past sessions / the device graph are applied
    # before the widgets exist (Streamlit forbids changing them afterwards).
    for k in ("profile", "qubit", "seed"):
        if f"{k}_pick" in st.session_state:
            st.session_state[k] = st.session_state.pop(f"{k}_pick")
    if st.session_state.get("profile") not in profiles:
        st.session_state["profile"] = "superconducting.yaml" if "superconducting.yaml" in profiles else profiles[0]
    profile = st.sidebar.selectbox("Device profile", profiles, key="profile",
                                   help="Single qubit, the faults scenario, or a multi-qubit device (superconducting_5q).")
    qubits = runner.profile_qubits(profile)
    if len(qubits) > 1:
        if st.session_state.get("qubit") not in qubits:
            st.session_state["qubit"] = qubits[0]
        qubit = st.sidebar.selectbox("Qubit", qubits, key="qubit",
                                     help="Runs and the explorer act on this qubit. You can also click it in the device graph.")
    else:
        qubit = qubits[0]
    st.session_state.setdefault("seed", 1)
    seed = st.sidebar.number_input("Seed", min_value=0, max_value=10_000, step=1, key="seed",
                                   help="Same seed means the same hidden drift and events, for every method.")
    st.sidebar.divider()
    ok, info = runner.agent_available()
    if ok:
        st.sidebar.success(f"Gemini: `{info}`", icon="🤖")
    else:
        st.sidebar.warning(f"Agent unavailable: {info}", icon="🔑")
    sidebar_past_sessions()
    return {"profile": profile, "qubit": qubit, "seed": int(seed), "multi": len(qubits) > 1,
            "qubits": qubits, "agent_ok": ok}


# --------------------------------------------------------------------------
# Live run
# --------------------------------------------------------------------------


def _experiment_pairs(steps: list[dict]) -> list[tuple[dict, dict | None]]:
    """(experiment step, its last fit step or None), in order."""
    fits = {}
    for s in steps:
        if s["tool"] == "fit" and "error" not in s["result_summary"]:
            fits[s["result_summary"]["experiment_id"]] = s
    return [(s, fits.get(s["result_summary"]["experiment_id"])) for s in steps
            if s["tool"] in EXPERIMENT_TOOLS and "error" not in s["result_summary"]]


def render_step(step: dict) -> None:
    reason = step.get("reason") or ""
    line = f"`t={step['sim_time']:.2f} h` **{step['tool']}**: {explain.describe_step(step)}"
    if reason and step["tool"] not in ("start",):
        line += f"  \n<span style='opacity:.7'>↳ <i>{reason}</i></span>"
    st.markdown(line, unsafe_allow_html=True)


def _fmt_args(args: dict) -> str:
    def v(x):
        return f"{x:.6g}" if isinstance(x, float) else (f"“{x[:40]}…”" if isinstance(x, str) and len(x) > 40 else repr(x))
    return ", ".join(f"{k}={v(x)}" for k, x in (args or {}).items())


def render_tool_stream(events: list[dict] | None, box, n: int = 40, steps: list[dict] | None = None) -> None:
    """Tool calls as published on the run's event bus (newest first).

    For a replayed run there is no live bus, so finished calls are rebuilt
    from the saved steps.
    """
    if events is None:
        events = [{"phase": "finished", "tool": s["tool"], "args": s["args"], "reason": s.get("reason", ""),
                   "sim_time": s["sim_time"], "ok": "error" not in (s.get("result_summary") or {}),
                   "summary": explain.describe_step(s).replace("**", ""), "duration_s": None}
                  for s in (steps or []) if s["tool"] not in ("start", "error")]
    rows: list[dict] = []
    for ev in events:                        # pair each 'finished' with its 'started'
        if ev.get("phase") == "finished" and rows and rows[-1]["phase"] == "started" and rows[-1]["tool"] == ev["tool"]:
            rows[-1] = ev
        else:
            rows.append(ev)
    with box.container(height=430):
        if not rows:
            st.caption("Tool calls stream here as the policy makes them.")
        for ev in reversed(rows[-n:]):
            tag = "running" if ev["phase"] == "started" else ("ok" if ev.get("ok") else "error")
            line = f"`[{tag}]` `t={ev['sim_time']:.2f} h` **{ev['tool']}**({_fmt_args(ev.get('args'))})"
            if ev["phase"] == "finished":
                dur = f" · {ev['duration_s']:.2f} s" if ev.get("duration_s") is not None else ""
                line += f"  \n→ {ev.get('summary', '')}{dur}"
            if ev.get("reason"):
                line += f"  \n<span style='opacity:.7'>↳ <i>{ev['reason']}</i></span>"
            st.markdown(line, unsafe_allow_html=True)


HYPOTHESIS_LABEL = {"healthy": "🟢 healthy", "slow_drift": "🟡 slow drift", "frequency_jump": "🔴 frequency jump",
                    "transient_noise": "🟠 transient noise", "readout_degradation": "🟣 readout degradation",
                    "tls_defect": "🔵 TLS defect", "amplitude_drift": "🟡 amplitude drift",
                    "coherence_loss": "🟤 coherence loss", "unknown": "⚪ unknown"}


def render_decisions(steps: list[dict], box, reveal: bool) -> None:
    """The agent's decision cards: observation → hypothesis → plan → prediction → outcome."""
    decs = runner.decisions_of(steps)
    dec_steps = [s for s in steps if s["tool"] == "record_decision" and "error" not in s["result_summary"]]
    with box.container(height=430):
        if not decs:
            st.caption("The agent's diagnoses appear here: what it saw, what it thinks is wrong, what it will do, "
                       "and what it predicts. Baselines don't make decisions.")
            return
        for d, s in reversed(list(zip(decs, dec_steps))):
            with st.container(border=True):
                st.markdown(f"`t={d['sim_time']:.2f} h` **{HYPOTHESIS_LABEL.get(d['hypothesis'], d['hypothesis'])}** "
                            f"· confidence {d['confidence']:.0%}")
                st.markdown(f"**Saw:** {d['observation']}  \n**Plan:** {d['plan']}")
                if "expect_p1_min" in d:
                    if d["prediction_hit"] is None:
                        res = "⏳ not checked yet"
                    else:
                        res = (f"{'✅' if d['prediction_hit'] else '❌'} next quick check read "
                               f"{d['checked_p1']:.3f} at t={d['checked_at']:.2f} h")
                    st.markdown(f"**Predicted:** next quick check ≥ {d['expect_p1_min']:.3f} · {res}")
                if reveal and s.get("truth_at_step"):
                    act = [k for k in s["truth_at_step"].get("active_events", []) if k != "freq_jump"]
                    st.caption("Hidden truth at this moment: " + (", ".join(act) if act else "no transient fault active")
                               + f" · true fidelity {s['truth_at_step']['fidelity']:.3f}")
                th = runner.thoughts_before(steps, s)
                if th:
                    with st.expander("Gemini's reasoning"):
                        st.markdown(th)


def render_feed(steps: list[dict], box, n: int = 14) -> None:
    with box.container(height=430):
        for s in reversed(steps[-n:]):
            render_step(s)


def render_status(steps: list[dict], box, reveal: bool) -> None:
    last = steps[-1]
    start = steps[0]
    hours = start["args"]["hours"]
    meas_min = sum((s.get("result_summary") or {}).get("cost_min", 0) for s in steps)
    calls = sum((s.get("model_usage") or {}).get("calls", 0) for s in steps)
    with box.container():
        c = st.columns(4)
        c[0].metric("Clock", f"{last['sim_time']:.2f} / {hours:g} h", help=METRIC_HELP["clock"])
        if reveal and last.get("truth_at_step"):
            tr = last["truth_at_step"]
            c[1].metric("True fidelity now", f"{tr['fidelity']:.3f}",
                        "in spec" if tr["in_spec"] else "OUT OF SPEC",
                        delta_color="normal" if tr["in_spec"] else "inverse", help=METRIC_HELP["fidelity"])
        else:
            c[1].metric("True fidelity now", "hidden", help=METRIC_HELP["fidelity"])
        c[2].metric("Measuring so far", f"{meas_min:.0f} min", help=METRIC_HELP["measure_time"])
        c[3].metric("Gemini calls", calls, help=METRIC_HELP["model_calls"])


def render_timeline(steps: list[dict], reveal: bool, box, final: bool, key: str) -> None:
    tl = None
    if reveal:
        tl = runner.run_report(steps)["timeline"] if final else runner.live_timeline(steps)
    box.plotly_chart(plots.plot_corrections(steps, tl), width="stretch", key=key)


def render_latest_experiment(steps: list[dict], box, reveal: bool) -> None:
    pairs = _experiment_pairs(steps)
    with box.container():
        if not pairs:
            st.caption("No sweeps yet. Spectroscopy, Rabi and Ramsey plots appear here as the policy runs them.")
            return
        exp, fit = pairs[-1]
        r = exp["result_summary"]
        render_fit_block(r["kind"], r, fit["result_summary"] if fit else None,
                         exp.get("truth_at_step") if reveal else None)


def render_scorecard(rep: dict) -> None:
    sc = rep["score"]
    st.subheader("Scorecard")
    c = st.columns(5)
    c[0].metric("In spec", f"{sc['in_spec_pct']:.1f} %", help=METRIC_HELP["in_spec"])
    c[1].metric("Overhead", f"{sc['overhead_pct']:.1f} %", help=METRIC_HELP["overhead"])
    c[2].metric("Mean freq error", f"{sc['freq_error_mhz'] * 1e3:.0f} kHz", help=METRIC_HELP["freq_error"])
    c[3].metric("Mean recovery", "–" if sc["mean_recovery_h"] is None else f"{sc['mean_recovery_h']:.2f} h",
                help=METRIC_HELP["recovery"])
    c[4].metric("Gemini calls", sc["model_calls"],
                f"{sc['prompt_tokens'] + sc['output_tokens']:,} tokens" if sc["model_calls"] else None,
                delta_color="off", help=METRIC_HELP["model_calls"])
    c2 = st.columns(5)
    c2[0].metric("Wasted recalibration", f"{sc['wasted_recal_min']:.0f} min", help=METRIC_HELP["wasted_recal"])
    d = sc.get("diagnosis")
    if d:
        pct = lambda v: "–" if v is None else f"{100 * v:.0f} %"  # noqa: E731
        c2[1].metric("Faults detected", pct(d["detection_rate"]), help=METRIC_HELP["detection_rate"])
        c2[2].metric("Diagnosed correctly", pct(d["diagnosis_accuracy"]), help=METRIC_HELP["diagnosis_accuracy"])
        c2[3].metric("Detection latency", "–" if d["mean_detection_latency_h"] is None
                     else f"{d['mean_detection_latency_h']:.2f} h", help=METRIC_HELP["detection_latency"])
        c2[4].metric("Predictions correct", pct(d["prediction_hit_rate"]),
                     f"{d['n_predictions_checked']} checked", delta_color="off", help=METRIC_HELP["prediction_hit_rate"])
        if d["events"]:
            st.markdown("**Event stream:** each hidden fault, when the agent noticed it, and what it concluded")
            ev = pd.DataFrame(d["events"])
            ev["truth"] = ev["kind"]
            st.dataframe(ev[["t", "truth", "detected", "latency_h", "final_hypothesis", "correct"]].round(2),
                         hide_index=True, width="stretch", column_config={
                             "t": st.column_config.NumberColumn("onset (h)"),
                             "truth": st.column_config.TextColumn("hidden fault", help=METRIC_HELP["events"]),
                             "latency_h": st.column_config.NumberColumn("noticed after (h)"),
                             "final_hypothesis": st.column_config.TextColumn("agent's diagnosis"),
                             "correct": st.column_config.CheckboxColumn("right?")})
    if sc["recoveries"]:
        df = pd.DataFrame(sc["recoveries"])[["kind", "t", "magnitude", "recovery_h", "recovered"]]
        st.dataframe(df.round(3), hide_index=True, width="stretch", column_config={
            "kind": st.column_config.TextColumn("event", help=METRIC_HELP["events"]),
            "t": st.column_config.NumberColumn("onset (h)"),
            "magnitude": st.column_config.NumberColumn("size", help="MHz for a jump; T1 factor for a T1 drop."),
            "recovery_h": st.column_config.NumberColumn("recovery (h)", help=METRIC_HELP["recovery"]),
            "recovered": st.column_config.CheckboxColumn("back in spec?"),
        })


def tab_live(ctrl: dict) -> None:
    c1, c2, c3, c4 = st.columns([1.6, 1, 1.2, 1])
    labels = runner.METHOD_LABELS
    method = c1.selectbox("Policy", list(labels), format_func=labels.get,
                          help="The Gemini agent, or one of the two standard baselines it is benchmarked against.")
    hours = c2.selectbox("Simulated hours", [3, 6, 12, 14, 24, 48], index=2,
                         help="Demo runs use 12 h; the evaluation grid uses 48 h. The faults demo (agent, seed 1) "
                              "is cached for 14 h, so it replays live without calling Gemini.")
    reveal = c3.toggle("Reveal truth", value=True,
                       help="Show the hidden true values in the charts. The policy never sees them either way.")
    go = c4.button("▶ Run", type="primary", width="stretch",
                   disabled=(method == "agent" and not ctrl["agent_ok"]))

    # Streamed replay of a saved run: looks live, never calls Gemini.
    saved = [r for r in runner.list_runs()
             if (r["profile"], r["qubit"], r["seed"]) == (ctrl["profile"], ctrl["qubit"], ctrl["seed"])]
    r1, r2, r3 = st.columns([2.8, 1.2, 1])
    replay_id = r1.selectbox(
        "Or replay a saved run (no Gemini calls)", [r["run_id"] for r in saved] or [None],
        format_func=lambda rid: "no saved runs for this profile, qubit and seed" if rid is None else
        f"{plots.method_label(next(r for r in saved if r['run_id'] == rid)['method'], next(r for r in saved if r['run_id'] == rid).get('model'))}"
        f" · {next(r for r in saved if r['run_id'] == rid)['hours']:g} h · {rid[-15:]}",
        help="Plays a saved run back through this view as if it were live, re-streaming its tool calls. "
             "Uses no Gemini calls and no cache, so it behaves the same everywhere, including Cloud Run.")
    speed = r2.selectbox("Replay speed", ["fast", "normal", "slow"], index=1,
                         help="Pause per tool call: fast 0.05 s, normal 0.15 s, slow 0.4 s.")
    replay = r3.button("▶ Replay", width="stretch", disabled=replay_id is None)


    status_box = st.empty()
    st.markdown("#### How the qubit drifts and gets corrected")
    _, pop = st.columns([6, 1])
    with pop:
        help_popover("corrections")
    chart_box = st.empty()
    left, right = st.columns([1.1, 1])
    t_calls, t_dec, t_feed = left.tabs(["🔧 Tool calls", "🧭 Decisions", "📜 Step feed"])
    calls_box, dec_box, feed_box = t_calls.empty(), t_dec.empty(), t_feed.empty()
    right.markdown("#### Latest experiment")
    exp_box = right.empty()

    if go or replay:
        steps: list[dict] = []
        events: list[dict] = []
        st.session_state.pop("live_steps", None)
        n_draw = 0

        def on_tool_event(ev: dict) -> None:   # event-bus subscriber: stream each call live
            events.append(ev)
            render_tool_stream(events, calls_box)

        if go:
            stream = runner.start_run(method, ctrl["seed"], float(hours), ctrl["profile"], ctrl["qubit"],
                                      on_tool_event=on_tool_event)
        else:
            stream = runner.replay_stream(replay_id, on_tool_event=on_tool_event,
                                          delay_s={"fast": 0.05, "normal": 0.15, "slow": 0.4}[speed])
        with st.spinner("Running…" if go else "Replaying…"):
            for step in stream:
                steps.append(step)
                render_feed(steps, feed_box)
                if step["tool"] == "record_decision":
                    render_decisions(steps, dec_box, reveal)
                if step["tool"] in ("start", "wait", "update_params", "error") or step["tool"] in EXPERIMENT_TOOLS:
                    n_draw += 1
                    render_status(steps, status_box, reveal)
                    render_timeline(steps, reveal, chart_box, final=False, key=f"tl_live_{n_draw}")
                    render_latest_experiment(steps, exp_box, reveal)
                if step["tool"] == "error":
                    st.error(step["result_summary"]["error"])
        st.session_state["live_steps"] = steps
        st.session_state["live_run_id"] = steps[0]["run_id"]
        st.session_state["live_events"] = events
        st.session_state["live_events_run"] = steps[0]["run_id"]
        st.rerun()

    steps = st.session_state.get("live_steps")
    if steps:
        a = steps[0].get("args", {})
        run_key = (a.get("profile"), a.get("qubit"), int(steps[0].get("seed", -1)))
        if run_key != (ctrl["profile"], ctrl["qubit"], ctrl["seed"]):
            status_box.info(
                f"The last open run was for **{run_key[0]} · {run_key[1]} · seed {run_key[2]}**, not the current "
                f"selection (**{ctrl['profile']} · {ctrl['qubit']} · seed {ctrl['seed']}**). Press **Run** for this "
                "qubit, or open a run from **Past sessions**.")
            return
    if not steps:
        status_box.info("Pick a policy and press **Run**, or open a run from **Past sessions** in the sidebar to replay it.")
        return
    render_status(steps, status_box, reveal)
    render_timeline(steps, reveal, chart_box, final=True, key="tl_final")
    render_feed(steps, feed_box, n=len(steps))
    render_tool_stream(st.session_state.get("live_events") if st.session_state.get("live_events_run")
                       == st.session_state.get("live_run_id") else None, calls_box, steps=steps)
    render_decisions(steps, dec_box, reveal)
    render_latest_experiment(steps, exp_box, reveal)

    st.caption(f"Run `{st.session_state.get('live_run_id')}` · {len(steps)} steps")
    st.divider()
    if reveal:
        render_scorecard(runner.run_report(steps))
    else:
        st.info("Turn on **Reveal truth** to see the scorecard. Scoring needs the hidden truth.")

    nb = runner.notebook_of(steps)
    pairs = _experiment_pairs(steps)
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown("#### Inspect an experiment")
        if pairs:
            idx = st.selectbox("Experiment", range(len(pairs)),
                               format_func=lambda i: (f"{pairs[i][0]['result_summary']['experiment_id']} · "
                                                      f"{pairs[i][0]['result_summary']['kind']} · "
                                                      f"t={pairs[i][0]['sim_time']:.2f} h"),
                               index=len(pairs) - 1)
            exp, fit = pairs[idx]
            if exp.get("reason"):
                st.markdown(f"↳ *{exp['reason']}*")
            render_fit_block(exp["result_summary"]["kind"], exp["result_summary"],
                             fit["result_summary"] if fit else None,
                             exp.get("truth_at_step") if reveal else None)
        else:
            st.caption("This run has no sweeps.")
    with col_b:
        st.markdown("#### Agent notebook")
        if nb:
            for e in nb:
                st.markdown(f"`t={e['sim_time']:.2f} h` {e['text']}")
        else:
            st.caption("No notes (baselines don't write notes).")


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------


def _run_short(run_id: str | None, runs_by_id: dict) -> str:
    if not run_id:
        return "general"
    r = runs_by_id.get(run_id)
    if not r:
        return run_id
    return f"{plots.method_label(r['method'], r.get('model'))} · seed {r['seed']} · {r['hours']:g} h"


CHAT_SUGGESTIONS = ("Why did you recalibrate after the jump?", "Which fits did you not trust?",
                    "Summarise the run in three bullets.", "How would you handle a T1 drop?")


def tab_chat(ctrl: dict) -> None:
    st.caption("Ask the agent about a run: what it did, why, and what it would do next. It sees the "
               "run log and its notebook, **never the hidden truth**, and cannot run experiments here. "
               "Conversations are saved, so you can come back to them.")
    if not ctrl["agent_ok"]:
        st.warning("Set GEMINI_API_KEY to chat with the agent. Past conversations stay readable.")
    runs = runner.list_runs()
    runs_by_id = {r["run_id"]: r for r in runs}
    chats = runner.list_chats()
    active = st.session_state.get("chat_id")          # None = a new, unsaved chat

    left, right = st.columns([1, 2.6], gap="medium")

    # ---- past conversations -------------------------------------------------
    with left:
        st.markdown("##### Conversations")
        if st.button("＋ New chat", width="stretch", type="primary" if active is None else "secondary"):
            st.session_state["chat_id"] = None
            st.rerun()
        query = st.text_input("Search chats", placeholder="Search chats…", label_visibility="collapsed")
        shown = [c for c in chats if query.lower() in (c["title"] or "").lower()] if query else chats
        with st.container(height=520, border=False):
            if not shown:
                st.caption("No conversations yet." if not chats else "No chats match.")
            for c in shown:
                label = (f"**{c['title']}**  \n{_run_short(c['run_id'], runs_by_id)}  \n"
                         f"{c['n_messages'] // 2} question{'s' if c['n_messages'] != 2 else ''} · {_ago(c['updated'])}")
                if st.button(label, key=f"chat_{c['id']}", width="stretch",
                             type="primary" if c["id"] == active else "secondary"):
                    st.session_state["chat_id"] = c["id"]
                    st.rerun()

    # ---- open conversation --------------------------------------------------
    with right:
        convo = None
        if active:
            try:
                convo = runner.load_chat(active)
            except FileNotFoundError:
                st.session_state["chat_id"] = active = None
        if convo:
            run_id = convo["run_id"]
            st.markdown(f"##### {convo['title']}")
            st.caption(f"About: {_run_short(run_id, runs_by_id)}")
            messages = convo["messages"]
        else:
            st.markdown("##### New chat")
            options: list[str | None] = []
            live = st.session_state.get("live_run_id")
            if live in runs_by_id:
                options.append(live)
            options += [r["run_id"] for r in runs if r["run_id"] != live][:40]
            options.append(None)
            run_id = st.selectbox(
                "Talk about", options, key="new_chat_run",
                format_func=lambda rid: ("No run (general questions about calibration)" if rid is None else
                                         ("Current run · " if rid == live else "") + _run_short(rid, runs_by_id)),
                help="The run the agent should answer about. It is fixed once the chat starts.")
            messages = []

        # Fixed, scrolling height only once there is a real conversation; a new
        # chat stays compact instead of showing a large empty panel.
        box = st.container(height=470) if len(messages) > 2 else st.container()
        with box:
            for m in messages:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    u = m.get("usage")
                    if u:
                        st.caption(f"{u.get('prompt_tokens', 0):,} prompt + {u.get('output_tokens', 0):,} output "
                                   f"tokens{' · cached' if u.get('cache_hit') else ''}")

        picked = None
        if not messages:
            st.caption("Try asking:")
            cols = st.columns(len(CHAT_SUGGESTIONS))
            for col, text in zip(cols, CHAT_SUGGESTIONS):
                if col.button(text, key=f"suggest_{text}", width="stretch", disabled=not ctrl["agent_ok"]):
                    picked = text

        q = st.chat_input("Ask the agent…", key="chat_input", disabled=not ctrl["agent_ok"]) or picked
        if q:
            with box:
                with st.chat_message("user"):
                    st.markdown(q)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking…"):
                        try:
                            convo = runner.chat_turn(q, chat_id=active, run_id=run_id)
                        except Exception as exc:  # show, don't crash the app
                            st.error(f"Agent error: {exc}")
                            return
            st.session_state["chat_id"] = convo["id"]
            st.rerun()


# --------------------------------------------------------------------------
# Twin explorer
# --------------------------------------------------------------------------


def tab_twin(ctrl: dict) -> None:
    st.caption("Developer view of the digital twin. **Shows hidden truth**, which policies never see.")
    hours = st.slider("Window (simulated hours)", 6, 168, 48, step=6)

    if ctrl["multi"]:
        g1, g2 = st.columns([3, 1])
        with g2:
            hour = st.slider("Device state at hour", 0.0, float(hours), min(8.0, float(hours)), step=0.25,
                             help="Fidelity shown is for the starting calibration, never updated.")
            help_popover("device")
            dv = _device(ctrl["seed"], hour, ctrl["profile"])
            n_bad = sum(not n["in_spec"] for n in dv["nodes"])
            st.metric("Qubits out of spec", f"{n_bad} / {len(dv['nodes'])}", help=METRIC_HELP["fidelity"])
        with g1:
            ev = st.plotly_chart(plots.plot_device_graph(dv, ctrl["qubit"]), width="stretch",
                                 on_select="rerun", selection_mode="points", key="device_graph")
            pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
            picked = next((p.get("customdata") for p in pts if p.get("customdata")), None)
            if picked and picked != ctrl["qubit"]:
                st.session_state["qubit_pick"] = picked
                st.rerun()
        st.divider()

    ex = _explore(ctrl["seed"], float(hours), ctrl["profile"], ctrl["qubit"])
    head, pop = st.columns([6, 1])
    head.markdown(f"#### Hidden trajectory of {ex['qubit']}")
    with pop:
        help_popover("truth")
    col_plot, col_info = st.columns([3, 1])
    with col_plot:
        show_figure(plots.plot_truth(ex["series"], ex["events"], ex["threshold"], ex["f_ref_ghz"]),
                  clear_figure=True)
    with col_info:
        fid = pd.Series(ex["series"]["fidelity_frozen"])
        st.metric("In spec if never recalibrated", f"{100 * (fid >= ex['threshold']).mean():.0f} %",
                  help=METRIC_HELP["in_spec_frozen"])
        st.metric("Events in window", len(ex["events"]), help=METRIC_HELP["events"])
        if ex["events"]:
            ev = pd.DataFrame(ex["events"]).round(2)
            st.dataframe(ev, hide_index=True, width="stretch", column_config={
                "kind": st.column_config.TextColumn("event", help=METRIC_HELP["events"]),
                "t": st.column_config.NumberColumn("onset (h)"),
                "magnitude": st.column_config.NumberColumn("size", help="MHz for a jump; T1 multiplier for a T1 drop."),
                "duration_h": st.column_config.NumberColumn("lasts (h)", help="0 means permanent."),
            })
        p0 = ex["initial_params"]
        st.markdown(f"**Starting calibration**  \nfrequency {p0['freq_ghz']:.4f} GHz  \nπ amp {p0['pi_amp']:.3f}")

    st.divider()
    st.markdown("#### Manual calibration pass")
    st.caption("Spectroscopy → Rabi → Ramsey at a chosen hour, each fitted by fitting.py. "
               "Fits that pass their checks update the calibration before the next experiment.")
    c1, c2, c3, c4 = st.columns(4)
    at_hour = c1.slider("Run at hour", 0.0, float(hours), min(8.0, float(hours)), step=0.25)
    spec_span = c2.slider("Spectroscopy span (MHz)", 2.0, 40.0, 10.0, step=1.0)
    spec_points = c2.slider("Spectroscopy points", 11, 301, 101, step=10)
    rabi_max = c3.slider("Rabi max amplitude", 0.2, 2.0, 1.2, step=0.1)
    rabi_points = c3.slider("Rabi points", 11, 201, 61, step=10)
    ramsey_wait = c4.slider("Ramsey max wait (µs)", 0.5, 40.0, 4.0, step=0.5)
    ramsey_det = c4.slider("Ramsey extra detuning (MHz)", 0.0, 10.0, 2.0, step=0.5)
    show_truth = st.toggle("Reveal truth on plots", value=True)

    cfg = (("spec_span_mhz", spec_span), ("spec_points", spec_points),
           ("rabi_max_amp", rabi_max), ("rabi_points", rabi_points),
           ("ramsey_max_wait", ramsey_wait), ("ramsey_detuning_mhz", ramsey_det))
    cal = _calibrate(ctrl["seed"], at_hour, ctrl["profile"], ctrl["qubit"], cfg)

    cols = st.columns(len(cal["steps"]))
    for col, s in zip(cols, cal["steps"]):
        with col:
            r = s["result"]
            render_fit_block(r["kind"], r, s["fit"], s["truth"] if show_truth else None)

    b, a, thr = cal["before"], cal["after"], cal["threshold"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fidelity before", f"{b['fidelity']:.4f}", help=METRIC_HELP["fidelity_before"])
    m2.metric("Fidelity after", f"{a['fidelity']:.4f}", f"{a['fidelity'] - b['fidelity']:+.4f}",
              help=METRIC_HELP["fidelity_after"])
    m3.metric("Measurement time", f"{cal['elapsed_min']:.1f} min", help=METRIC_HELP["measure_time"])
    if show_truth:
        err = (a["params"]["freq_ghz"] - a["truth"]["f_q_ghz"]) * 1e6
        m4.metric("Freq error after", f"{err:+.0f} kHz", help=METRIC_HELP["freq_error_after"])


# --------------------------------------------------------------------------
# Compare and Evaluation
# --------------------------------------------------------------------------

_SCORE_COLS = {
    "policy": st.column_config.TextColumn(help="Method (and Gemini model for agent runs)."),
    "in spec %": st.column_config.NumberColumn(format="%.1f", help=METRIC_HELP["in_spec"]),
    "overhead %": st.column_config.NumberColumn(format="%.2f", help=METRIC_HELP["overhead"]),
    "freq error (kHz)": st.column_config.NumberColumn(format="%.0f", help=METRIC_HELP["freq_error"]),
    "mean recovery (h)": st.column_config.NumberColumn(format="%.2f", help=METRIC_HELP["recovery"]),
    "Gemini calls": st.column_config.NumberColumn(help=METRIC_HELP["model_calls"]),
}


def tab_compare(ctrl: dict) -> None:
    groups = [g for g in runner.compare_groups()
              if (g["profile"], g["qubit"]) == (ctrl["profile"], ctrl["qubit"])]
    if not groups:
        st.info(f"No saved runs for **{ctrl['profile']} · {ctrl['qubit']}** yet. Run policies in **Live run**, "
                f"or `python app/eval.py --profile {ctrl['profile']} --qubit {ctrl['qubit']}`.")
        return
    st.caption(f"Saved runs for **{ctrl['profile']} · {ctrl['qubit']}** (change these in the sidebar).")
    g = st.selectbox(
        "Setting", range(len(groups)),
        format_func=lambda i: (f"seed {groups[i]['seed']} · {groups[i]['hours']:g} h · "
                               f"{groups[i]['profile']} / {groups[i]['qubit']} · "
                               f"{len(groups[i]['variants'])} policies"),
        help="Saved runs that share a seed, length, profile and qubit, so they faced the same hidden qubit.")
    grp = groups[g]
    entries = runner.compare_runs(grp["seed"], grp["hours"], grp["profile"], grp["qubit"])
    if len(entries) < 2:
        st.caption("Only one policy has been run for this setting. Run another in **Live run** to compare.")

    rows = [{"policy": plots.method_label(e["method"], e["model"]),
             "in spec %": e["score"]["in_spec_pct"], "overhead %": e["score"]["overhead_pct"],
             "freq error (kHz)": e["score"]["freq_error_mhz"] * 1e3,
             "mean recovery (h)": e["score"]["mean_recovery_h"], "Gemini calls": e["score"]["model_calls"]}
            for e in entries]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config=_SCORE_COLS)

    head, pop = st.columns([6, 1])
    head.markdown("#### True fidelity, all policies")
    with pop:
        help_popover("compare")
    st.plotly_chart(plots.plot_compare_fidelity(
        [{"method": e["method"], "label": plots.method_label(e["method"], e["model"]), "tl": e["timeline"]}
         for e in entries]), width="stretch", key="cmp_overlay")

    st.markdown("#### Corrections, run by run")
    for i, e in enumerate(entries):
        sc = e["score"]
        st.markdown(f"**{plots.method_label(e['method'], e['model'])}** · "
                    f"{sc['in_spec_pct']:.1f}% in spec · {sc['overhead_pct']:.2f}% overhead · "
                    f"`{e['run_id']}`")
        fig = plots.plot_corrections(e["steps"], e["timeline"], height=470)
        fig.update_xaxes(range=[0, grp["hours"]])
        st.plotly_chart(fig, width="stretch", key=f"cmp_{i}")


def tab_eval(ctrl: dict) -> None:
    res = runner.eval_results(ctrl["profile"], ctrl["qubit"])
    if not res["rows"]:
        st.info(f"No evaluation results for **{ctrl['profile']} · {ctrl['qubit']}** yet. Run the grid from a "
                f"terminal:\n\n`python app/eval.py --profile {ctrl['profile']} --qubit {ctrl['qubit']} --workers 3`")
        return
    st.caption(f"Scenario **{ctrl['profile']} · {ctrl['qubit']}** · `{res['path']}`")
    head, pop = st.columns([6, 1])
    head.markdown("#### In spec vs measurement overhead")
    with pop:
        help_popover("eval")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        show_figure(plots.plot_eval(res["rows"]), clear_figure=True)
    with c2:
        summ = [{"policy": plots.method_label(s["method"], s["model"]), "runs": s["runs"],
                 "in spec %": s["in_spec_mean"], "± in spec": s["in_spec_std"],
                 "overhead %": s["overhead_mean"], "± overhead": s["overhead_std"],
                 "freq error (kHz)": (s["freq_error_mhz_mean"] or 0) * 1e3,
                 "mean recovery (h)": s["recovery_h_mean"], "never recovered": s["unrecovered"],
                 "Gemini calls": s["model_calls"]} for s in res["summary"]]
        st.dataframe(pd.DataFrame(summ), hide_index=True, width="stretch", column_config={
            **_SCORE_COLS,
            "runs": st.column_config.NumberColumn(help="Seeds per method."),
            "± in spec": st.column_config.NumberColumn(format="%.1f", help="Standard deviation across seeds."),
            "± overhead": st.column_config.NumberColumn(format="%.2f", help="Standard deviation across seeds."),
            "never recovered": st.column_config.NumberColumn(
                help="Events that broke spec and were still unresolved at the end of the run."),
        })
        st.caption("Per-method mean over seeds. Thresholds fixed in advance: spec fidelity ≥ 0.95.")
    with st.expander("Every run (results.csv)"):
        df = pd.DataFrame(res["rows"])
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download results.csv", df.to_csv(index=False), "results.csv", "text/csv")


def main() -> None:
    st.title("Keep It Calibrated")
    ctrl = sidebar_controls()
    t_live, t_chat, t_twin, t_compare, t_eval = st.tabs(
        ["Live run", "Ask the agent", "Twin explorer", "Compare", "Evaluation"])
    with t_live:
        tab_live(ctrl)
    with t_chat:
        tab_chat(ctrl)
    with t_twin:
        tab_twin(ctrl)
    with t_compare:
        tab_compare(ctrl)
    with t_eval:
        tab_eval(ctrl)


main()
