"""Streamlit view. Displays, never decides.

Rule 8: this module only calls runner.py (plus plots.py for drawing). It never
imports twin, fitting or Gemini.

Run locally:
    streamlit run app/app.py
"""

from __future__ import annotations

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plots  # noqa: E402
import runner  # noqa: E402

st.set_page_config(page_title="Keep It Calibrated", page_icon="⚛️", layout="wide")


@st.cache_data(show_spinner=False)
def _explore(seed: int, hours: float, profile: str):
    return runner.explore_twin(seed, hours, profile)


@st.cache_data(show_spinner=False)
def _calibrate(seed: int, at_hour: float, profile: str, cfg: tuple):
    return runner.calibrate_once(seed, at_hour, profile, **dict(cfg))


def sidebar_controls() -> dict:
    st.sidebar.header("Simulation")
    profiles = runner.list_profiles()
    profile = st.sidebar.selectbox("Profile", profiles,
                                   index=profiles.index("superconducting.yaml")
                                   if "superconducting.yaml" in profiles else 0)
    seed = st.sidebar.number_input("Seed", min_value=0, max_value=10_000, value=1, step=1)
    hours = st.sidebar.slider("Simulated hours", 6, 168, 48, step=6)
    return {"profile": profile, "seed": int(seed), "hours": float(hours)}


def tab_twin(ctrl: dict) -> None:
    st.caption("Developer view of the digital twin. **Shows hidden truth**, which policies never see.")
    ex = _explore(ctrl["seed"], ctrl["hours"], ctrl["profile"])

    col_plot, col_info = st.columns([3, 1])
    with col_plot:
        st.pyplot(plots.plot_truth(ex["series"], ex["events"], ex["threshold"], ex["f_ref_ghz"]),
                  clear_figure=True)
    with col_info:
        fid = pd.Series(ex["series"]["fidelity_frozen"])
        st.metric("In spec if never recalibrated", f"{100 * (fid >= ex['threshold']).mean():.0f} %")
        st.metric("Events in window", len(ex["events"]))
        if ex["events"]:
            ev = pd.DataFrame(ex["events"])
            ev["t"] = ev["t"].round(2)
            ev["magnitude"] = ev["magnitude"].round(2)
            ev["duration_h"] = ev["duration_h"].round(2)
            st.dataframe(ev, hide_index=True, width="stretch")
        st.write("**Starting calibration**", ex["initial_params"])

    st.divider()
    st.subheader("Manual calibration pass")
    st.caption("Spectroscopy → Rabi → Ramsey at a chosen hour, each fitted by fitting.py. "
               "Fits that come back ok update the params before the next experiment.")
    c1, c2, c3, c4 = st.columns(4)
    at_hour = c1.slider("Run at hour", 0.0, ctrl["hours"], min(8.0, ctrl["hours"]), step=0.25)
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
    cal = _calibrate(ctrl["seed"], at_hour, ctrl["profile"], cfg)

    cols = st.columns(len(cal["steps"]))
    for col, s in zip(cols, cal["steps"]):
        with col:
            st.pyplot(plots.plot_result(s["result"], s["fit"], s["truth"] if show_truth else None),
                      clear_figure=True)
            f = s["fit"]
            st.markdown(f"**fit:** {'✅ ok' if f['ok'] else '⚠️ suspect'} · {f['message']}")
            st.dataframe(pd.DataFrame({"value": f["params"], "stderr": f["stderr"]}),
                         width="stretch")
            st.caption(f"cost {s['result']['cost_min']:.1f} min · residual {f['residual']:.3f} · "
                       f"R² {f['r2']:.3f}")

    b, a, thr = cal["before"], cal["after"], cal["threshold"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fidelity before", f"{b['fidelity']:.4f}", help=f"spec ≥ {thr}")
    m2.metric("Fidelity after", f"{a['fidelity']:.4f}", f"{a['fidelity'] - b['fidelity']:+.4f}")
    m3.metric("Measurement time", f"{cal['elapsed_min']:.1f} min")
    if show_truth:
        err = (a["params"]["freq_ghz"] - a["truth"]["f_q_ghz"]) * 1e6
        m4.metric("Freq error after", f"{err:+.0f} kHz")


def tab_placeholder(name: str, what: str) -> None:
    st.info(f"**{name}** arrives with {what}.")


def main() -> None:
    st.title("Keep It Calibrated")
    ctrl = sidebar_controls()
    t_twin, t_live, t_compare, t_eval = st.tabs(["Twin explorer", "Live run", "Compare", "Evaluation"])
    with t_twin:
        tab_twin(ctrl)
    with t_live:
        tab_placeholder("Live run", "runner.start_run (agent.py + baselines.py)")
    with t_compare:
        tab_placeholder("Compare", "saved runs from memory.py")
    with t_eval:
        tab_placeholder("Evaluation", "eval.py and results.csv")


main()
