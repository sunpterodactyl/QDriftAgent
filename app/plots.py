"""Plot helpers (view layer). Pure functions: data in, matplotlib Figure out.

Nothing here touches the twin or Gemini; callers pass in plain data.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fitting  # noqa: E402

DATA_COLOR = "#2a6fdb"
FIT_COLOR = "#e4572e"
TRUTH_COLOR = "#222222"
EST_COLOR = "#2a6fdb"
EVENT_COLORS = {"freq_jump": "#e4572e", "t1_drop": "#9b59b6", "noise_burst": "#f39c12",
                "readout_drift": "#7f8c8d", "tls_defect": "#16a085"}
EVENT_LABELS = {"t1_drop": "T1 drop", "noise_burst": "noise burst", "readout_drift": "readout drift",
                "tls_defect": "TLS defect"}


def _get(obj: Any, key: str):
    if isinstance(obj, Mapping):
        if key == "id" and "id" not in obj:
            return obj.get("experiment_id", "")
        return obj.get(key)
    return getattr(obj, key)


def plot_result(result, fit: Mapping | None = None, truth: Mapping | None = None):
    """Sweep data, optional fit curve and (debug only) a truth marker."""
    kind = _get(result, "kind")
    x = np.asarray(_get(result, "x"))
    y = np.asarray(_get(result, "y"))
    fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
    ax.plot(x, y, "o", ms=3.5, color=DATA_COLOR, alpha=0.8, label="data")

    if fit and fit.get("params"):
        fn, names = fitting.MODELS[fit["model"]]
        xs = np.linspace(x.min(), x.max(), 800)
        ax.plot(xs, fn(xs, *[fit["params"][n] for n in names]), color=FIT_COLOR, lw=1.8,
                label=f"fit ({'ok' if fit.get('ok') else 'suspect'})")

    if truth:
        if kind == "spectroscopy":
            ax.axvline(truth["f_q_ghz"], color=TRUTH_COLOR, ls="--", lw=1, label="true f_q")
        elif kind == "rabi":
            ax.axvline(truth["pi_amp"], color=TRUTH_COLOR, ls="--", lw=1, label="true pi amp")

    title = {"spectroscopy": "Qubit spectroscopy", "rabi": "Rabi (amplitude sweep)",
             "ramsey": "Ramsey"}.get(kind, kind)
    ax.set_title(f"{title}  ·  {_get(result, 'id')}  ·  t = {_get(result, 'sim_time'):.2f} h",
                 fontsize=10)
    ax.set_xlabel(_get(result, "x_label") or "x")
    ax.set_ylabel(_get(result, "y_label") or "P(1)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    return fig


def _mark_events(ax, events: Iterable[Mapping], hours: float):
    for e in events:
        if e["t"] > hours:
            continue
        c = EVENT_COLORS.get(e["kind"], "grey")
        if e["kind"] != "freq_jump":
            ax.axvspan(e["t"], min(e["t"] + e["duration_h"], hours), color=c, alpha=0.12, lw=0)
        else:
            ax.axvline(e["t"], color=c, ls=":", lw=1.2)


def plot_truth(series: Mapping[str, Iterable[float]], events: Iterable[Mapping],
               threshold: float, f_ref_ghz: float):
    """Hidden trajectory: f_q, pi amp, T1 and the fidelity of a frozen calibration.

    `series` has keys t, f_q_ghz, pi_amp, t1_us, fidelity_frozen.
    """
    events = list(events)
    t = np.asarray(series["t"])
    hours = float(t.max()) if t.size else 0.0
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(t, (np.asarray(series["f_q_ghz"]) - f_ref_ghz) * 1e3, color=TRUTH_COLOR, lw=1.2)
    ax.set_ylabel(f"f_q − {f_ref_ghz:.4f} GHz\n(MHz)")

    axes[1].plot(t, series["pi_amp"], color=TRUTH_COLOR, lw=1.2)
    axes[1].set_ylabel("true π amp")

    axes[2].plot(t, series["t1_us"], color=TRUTH_COLOR, lw=1.2)
    axes[2].set_ylabel("T1 (µs)")

    ax = axes[3]
    fid = np.asarray(series["fidelity_frozen"])
    ax.plot(t, fid, color=EST_COLOR, lw=1.2, label="fidelity, never recalibrated")
    ax.axhline(threshold, color=FIT_COLOR, ls="--", lw=1, label=f"spec ({threshold})")
    ax.fill_between(t, 0, 1, where=fid < threshold, color=FIT_COLOR, alpha=0.08, lw=0)
    ax.set_ylim(max(0.0, float(fid.min()) - 0.05) if fid.size else 0, 1.005)
    ax.set_ylabel("π-pulse fidelity")
    ax.set_xlabel("simulated time (h)")
    ax.legend(fontsize=8, loc="lower left", frameon=False)

    for a in axes:
        _mark_events(a, events, hours)
        a.grid(alpha=0.25)
    axes[0].set_title("Hidden truth  (dotted: frequency jump · shaded: T1 drop, noise burst, readout drift, TLS)",
                      fontsize=10)
    return fig


def plot_timeline(steps: list[Mapping], truth_series: Mapping[str, Iterable[float]] | None = None,
                  events: Iterable[Mapping] = (), threshold: float = 0.95):
    """Estimate vs truth over a run, built from Step records.

    Each step needs sim_time and current_params; truth_at_step (if present)
    adds the true frequency and fidelity.
    """
    if not steps:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.text(0.5, 0.5, "no steps yet", ha="center", va="center")
        ax.axis("off")
        return fig
    t = np.array([s["sim_time"] for s in steps])
    est = np.array([s["current_params"]["freq_ghz"] for s in steps])
    ref = float(est[0])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, constrained_layout=True)
    ax1.step(t, (est - ref) * 1e3, where="post", color=EST_COLOR, label="estimate")
    if truth_series is not None:
        ax1.plot(truth_series["t"], (np.asarray(truth_series["f_q_ghz"]) - ref) * 1e3,
                 color=TRUTH_COLOR, lw=1, label="truth")
    ax1.set_ylabel("freq (MHz rel.)")
    ax1.legend(fontsize=8, frameon=False)
    fid = [s.get("truth_at_step", {}).get("fidelity") for s in steps]
    if all(f is not None for f in fid):
        ax2.step(t, fid, where="post", color=EST_COLOR)
        ax2.axhline(threshold, color=FIT_COLOR, ls="--", lw=1)
    ax2.set_ylabel("true fidelity")
    ax2.set_xlabel("simulated time (h)")
    hours = float(t.max())
    for a in (ax1, ax2):
        _mark_events(a, events, hours)
        a.grid(alpha=0.25)
    return fig


# --------------------------------------------------------------------------
# Interactive (plotly) views
# --------------------------------------------------------------------------

import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import explain  # noqa: E402

KIND_STYLE = {  # marker symbol, colour, label
    "spectroscopy": ("diamond", "#f39c12", "Spectroscopy"),
    "rabi": ("square", "#8e44ad", "Rabi"),
    "ramsey": ("triangle-up", "#16a085", "Ramsey"),
    "quick_check": ("circle", "#7f8c8d", "Quick check P(1)"),
}


def _hover(step: dict) -> str:
    txt = explain.describe_step(step).replace("**", "").replace("`", "")
    reason = (step.get("reason") or "").replace("<", "&lt;")
    out = f"<b>t = {step['sim_time']:.2f} h</b><br>{txt}"
    return out + (f"<br><i>{reason}</i>" if reason else "")


def _intervals(t, mask):
    """Contiguous [start, end] spans where mask is True."""
    spans, start = [], None
    for ti, m in zip(t, mask):
        if m and start is None:
            start = ti
        elif not m and start is not None:
            spans.append((start, ti))
            start = None
    if start is not None:
        spans.append((start, t[-1]))
    return spans


def plot_corrections(steps: list[Mapping], tl: Mapping | None = None, height: int = 640):
    """How the qubit changes and gets corrected.

    Rows: frequency, pi amplitude, fidelity / quick-check P(1). Blue steps are the
    calibration in use; markers are experiments; stars are applied corrections.
    `tl` (score.timeline, hidden truth) adds the true values, events and
    out-of-spec shading. Leave it None to show only what the policy saw.
    """
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Qubit frequency", "π-pulse amplitude", "π-pulse fidelity"))
    if not steps:
        return fig
    f_ref = tl["f_ref_ghz"] if tl else steps[0]["current_params"]["freq_ghz"]
    t_end = max(steps[-1]["sim_time"], tl["t"][-1] if tl and tl["t"] else 0)

    # Calibration in use (step function).
    ts = [s["sim_time"] for s in steps] + [t_end]
    fe = [(s["current_params"]["freq_ghz"] - f_ref) * 1e3 for s in steps]
    ae = [s["current_params"]["pi_amp"] for s in steps]
    fe.append(fe[-1]); ae.append(ae[-1])

    if tl:
        t = tl["t"]
        fig.add_trace(go.Scatter(x=t, y=[(f - f_ref) * 1e3 for f in tl["f_true"]], name="True value",
                                 line=dict(color=TRUTH_COLOR, width=1.4), legendgroup="truth",
                                 hovertemplate="true f_q: %{y:+.3f} MHz<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=t, y=tl["amp_true"], showlegend=False, legendgroup="truth",
                                 line=dict(color=TRUTH_COLOR, width=1.4),
                                 hovertemplate="true π amp: %{y:.4f}<extra></extra>"), 2, 1)
        fig.add_trace(go.Scatter(x=t, y=tl["fidelity"], name="True fidelity",
                                 line=dict(color=EST_COLOR, width=1.6),
                                 hovertemplate="fidelity: %{y:.4f}<extra></extra>"), 3, 1)
        fig.add_hline(y=tl["threshold"], line=dict(color=FIT_COLOR, dash="dash", width=1), row=3, col=1,
                      annotation_text=f"spec {tl['threshold']}", annotation_position="bottom right")
        bad = [f < tl["threshold"] for f in tl["fidelity"]]
        for a, b in _intervals(t, bad):
            fig.add_vrect(x0=a, x1=b, fillcolor=FIT_COLOR, opacity=0.09, line_width=0, row="all", col=1)
        for e in tl.get("events", []):
            c = EVENT_COLORS.get(e["kind"], "grey")
            if e["kind"] != "freq_jump":
                fig.add_vrect(x0=e["t"], x1=min(e["t"] + e["duration_h"], t_end), fillcolor=c,
                              opacity=0.12, line_width=0, row="all", col=1)
                label = EVENT_LABELS.get(e["kind"], e["kind"])
            else:
                fig.add_vline(x=e["t"], line=dict(color=c, dash="dot", width=1.5), row="all", col=1)
                label = f"jump {e['magnitude']:+.1f} MHz"
            fig.add_annotation(x=e["t"], y=1.0, yref="y domain", text=label, showarrow=False,
                               font=dict(size=10, color=c), xanchor="left", row=1, col=1)

    fig.add_trace(go.Scatter(x=ts, y=fe, name="Calibration in use", line_shape="hv",
                             line=dict(color=EST_COLOR, width=2.2), legendgroup="est",
                             hovertemplate="drive: %{y:+.3f} MHz<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=ts, y=ae, showlegend=False, line_shape="hv", legendgroup="est",
                             line=dict(color=EST_COLOR, width=2.2),
                             hovertemplate="π amp in use: %{y:.4f}<extra></extra>"), 2, 1)

    # Experiment markers.
    for kind, (sym, col, label) in KIND_STYLE.items():
        pts = [s for s in steps if explain.KIND_OF_TOOL.get(s["tool"]) == kind
               and "error" not in (s.get("result_summary") or {})]
        if not pts:
            continue
        if kind == "quick_check":
            row, ys = 3, [s["result_summary"]["p1"] for s in pts]
        elif kind == "rabi":
            row, ys = 2, [s["current_params"]["pi_amp"] for s in pts]
        else:
            row, ys = 1, [(s["current_params"]["freq_ghz"] - f_ref) * 1e3 for s in pts]
        fig.add_trace(go.Scatter(x=[s["sim_time"] for s in pts], y=ys, mode="markers", name=label,
                                 marker=dict(symbol=sym, size=10 if kind != "quick_check" else 7, color=col,
                                             line=dict(color="white", width=1)),
                                 text=[_hover(s) for s in pts], hovertemplate="%{text}<extra></extra>"),
                      row, 1)

    # Agent decisions (diagnoses) on the fidelity row.
    decs = [s for s in steps if s["tool"] == "record_decision" and "error" not in (s.get("result_summary") or {})]
    if decs:
        fig.add_trace(go.Scatter(
            x=[s["sim_time"] for s in decs], y=[1.0] * len(decs), mode="markers", name="Decision",
            marker=dict(symbol="diamond-tall", size=12, color="#111", line=dict(color="white", width=1)),
            text=[_hover(s) for s in decs], hovertemplate="%{text}<extra></extra>"), 3, 1)

    # Applied corrections.
    ups = [s for s in steps if s["tool"] == "update_params" and "error" not in (s.get("result_summary") or {})]
    fups = [s for s in ups if s["result_summary"]["old"]["freq_ghz"] != s["result_summary"]["new"]["freq_ghz"]
            or s["result_summary"]["old"].get("flux_mhz", 0.0) != s["result_summary"]["new"].get("flux_mhz", 0.0)]
    aups = [s for s in ups if s["result_summary"]["old"]["pi_amp"] != s["result_summary"]["new"]["pi_amp"]]
    star = dict(symbol="star", size=15, color="#e4572e", line=dict(color="white", width=1))
    if fups:
        fig.add_trace(go.Scatter(x=[s["sim_time"] for s in fups],
                                 y=[(s["current_params"]["freq_ghz"] - f_ref) * 1e3 for s in fups],
                                 mode="markers", name="Correction applied", marker=star, legendgroup="fix",
                                 text=[_hover(s) for s in fups], hovertemplate="%{text}<extra></extra>"), 1, 1)
    if aups:
        fig.add_trace(go.Scatter(x=[s["sim_time"] for s in aups], y=[s["current_params"]["pi_amp"] for s in aups],
                                 mode="markers", showlegend=not fups, name="Correction applied", marker=star,
                                 legendgroup="fix", text=[_hover(s) for s in aups],
                                 hovertemplate="%{text}<extra></extra>"), 2, 1)

    fig.update_yaxes(title_text=f"MHz from {f_ref:.4f} GHz", row=1, col=1)
    fig.update_yaxes(title_text="amplitude", row=2, col=1)
    fig.update_yaxes(title_text="fidelity / P(1)", row=3, col=1)
    fig.update_xaxes(title_text="simulated time (h)", row=3, col=1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="closest",
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0, font=dict(size=11)))
    return fig


def plot_device_graph(view: Mapping, selected: str | None = None, height: int = 380):
    """Qubits as nodes (colour = fidelity of the starting calibration), couplers as edges."""
    nodes = {n["id"]: n for n in view["nodes"]}
    thr = view["threshold"]
    fig = go.Figure()
    for e in view["edges"]:
        (x0, y0), (x1, y1) = nodes[e["a"]]["pos"], nodes[e["b"]]["pos"]
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="#b0b7c3", width=4)))
        fig.add_trace(go.Scatter(
            x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers+text", showlegend=False,
            marker=dict(size=10, color="#b0b7c3"), text=[f"{e['detuning_mhz']:.0f} MHz"],
            textposition="top center", textfont=dict(size=10, color="#6b7280"),
            hovertemplate=(f"<b>{e['a']} ↔ {e['b']}</b><br>frequency gap: {e['detuning_mhz']:.1f} MHz"
                           "<extra></extra>")))
    ids = list(nodes)
    fig.add_trace(go.Scatter(
        x=[nodes[i]["pos"][0] for i in ids], y=[nodes[i]["pos"][1] for i in ids],
        mode="markers+text", text=ids, textfont=dict(color="white", size=13), customdata=ids,
        showlegend=False,
        marker=dict(size=[58 if i == selected else 48 for i in ids],
                    color=[nodes[i]["fidelity"] for i in ids], colorscale="RdYlGn",
                    cmin=max(0.0, thr - 0.25), cmax=1.0,
                    colorbar=dict(title="fidelity", thickness=12, len=0.8),
                    line=dict(color=["#111" if i == selected else ("#e4572e" if not nodes[i]["in_spec"] else "white")
                                     for i in ids], width=[4 if (i == selected or not nodes[i]["in_spec"]) else 2
                                                           for i in ids])),
        hovertext=[(f"<b>{i}</b>  {'in spec' if nodes[i]['in_spec'] else 'OUT OF SPEC'}<br>"
                    f"true f_q: {nodes[i]['f_q_ghz']:.4f} GHz<br>"
                    f"freq error: {nodes[i]['freq_error_mhz']:+.2f} MHz<br>"
                    f"π amp error: {nodes[i]['pi_amp_error_pct']:+.1f} %<br>"
                    f"T1: {nodes[i]['t1_us']:.0f} µs<br>fidelity: {nodes[i]['fidelity']:.4f}<br>"
                    f"jumps so far: {nodes[i]['n_jumps']}, T1 drops: {nodes[i]['n_t1_drops']}") for i in ids],
        hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      title=None)
    return fig


# --------------------------------------------------------------------------
# Evaluation and comparison
# --------------------------------------------------------------------------

METHOD_COLORS = {"agent": "#2a6fdb", "fixed_schedule": "#f39c12", "threshold": "#8e44ad"}
METHOD_MARKERS = {"agent": "o", "fixed_schedule": "s", "threshold": "^"}
METHOD_NAMES = {"agent": "Gemini agent", "fixed_schedule": "Fixed schedule", "threshold": "Threshold trigger"}


def method_label(method: str, model: str | None = None) -> str:
    name = METHOD_NAMES.get(method, method)
    return f"{name} ({model})" if method == "agent" and model else name


def plot_eval(rows: list[Mapping]):
    """Headline chart: in-spec % vs overhead % (top-left is best).

    Small markers are single runs (labelled by seed); large markers with error
    bars are the per-method mean ± 1 std.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.6), constrained_layout=True)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        x = np.array([float(r["overhead_pct"]) for r in rs])
        y = np.array([float(r["in_spec_pct"]) for r in rs])
        c, mk = METHOD_COLORS.get(m, "grey"), METHOD_MARKERS.get(m, "o")
        ax.scatter(x, y, s=28, color=c, marker=mk, alpha=0.45, lw=0)
        for xi, yi, r in zip(x, y, rs):
            ax.annotate(f"s{int(float(r['seed']))}", (xi, yi), xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color=c, alpha=0.8)
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(), yerr=y.std(), fmt=mk, ms=11, color=c,
                    mec="white", mew=1.2, capsize=3, lw=1.2,
                    label=f"{method_label(m, rs[0].get('model'))}: {y.mean():.1f}% in spec, {x.mean():.1f}% overhead")
    ax.set_xlabel("overhead: time spent measuring (%)  →  lower is better")
    ax.set_ylabel("in spec: time with fidelity ≥ 0.95 (%)  →  higher is better")
    hours = {float(r["hours"]) for r in rows}
    seeds = sorted({int(float(r["seed"])) for r in rows})
    ax.set_title(f"Keep It Calibrated: {len(seeds)} seeds × "
                 f"{'/'.join(f'{h:g}' for h in sorted(hours))} h per method", fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_xlim(left=0)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
    return fig


def plot_compare_fidelity(entries: list[Mapping], height: int = 330):
    """True fidelity of several runs (same seed) on one shared time axis.

    `entries`: [{"method", "label", "tl"}] with tl from score.timeline.
    """
    fig = go.Figure()
    thr, events = None, []
    for ent in entries:
        method, label, tl = ent["method"], ent["label"], ent["tl"]
        fig.add_trace(go.Scatter(x=tl["t"], y=tl["fidelity"], name=label, mode="lines",
                                 line=dict(width=1.8, color=METHOD_COLORS.get(method)),
                                 hovertemplate=f"{label}<br>t=%{{x:.2f}} h<br>fidelity %{{y:.4f}}<extra></extra>"))
        thr, events = tl["threshold"], tl.get("events", [])
    if thr is not None:
        fig.add_hline(y=thr, line=dict(color=FIT_COLOR, dash="dash", width=1),
                      annotation_text=f"spec {thr}", annotation_position="bottom right")
    for e in events:
        c = EVENT_COLORS.get(e["kind"], "grey")
        if e["kind"] == "freq_jump":
            fig.add_vline(x=e["t"], line=dict(color=c, dash="dot", width=1.5),
                          annotation_text=f"jump {e['magnitude']:+.1f} MHz", annotation_font_color=c)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      yaxis_title="true π-pulse fidelity", xaxis_title="simulated time (h)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig
