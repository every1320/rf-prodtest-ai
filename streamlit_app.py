"""RF ProdTest AI - web demo.

    streamlit run streamlit_app.py

Generates a synthetic production lot in the browser, judges it with the spec rules, and runs the
three AI models (retest skip, hidden-fault screening, fail-cause classification) next to the
rules-only result on the same lot. The models are trained at start-up on a separate synthetic
batch (cached), so no pickled model files are needed.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eta import pipeline as P
from eta.config import load_spec
from eta.features import reference_medians, retest_point_features, unit_features
from eta.models import train_all
from eta.pipeline import CAUSE_LABEL
from eta.simulate import SimParams, simulate

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="RF ProdTest AI", layout="wide")
TRAIN_UNITS = 8000
GRADE_COL = {"Pass": "#00b894", "Marginal": "#f2a600", "Fail": "#ec4647", "Retest": "#9a9a9a"}
C_RULE, C_AI = "#9a9a9a", "#257de0"


@st.cache_resource(show_spinner="Training the three AI models on a synthetic training batch (about 15 s, once)...")
def get_models():
    spec = load_spec()
    meas, truth = simulate(spec, n_units=TRAIN_UNITS, seed=42, start_date="2026-09-01", days=90,
                           params=SimParams(drift_station="ST3", drift_start="2026-10-31"))
    R = P.process(meas, spec, None)
    pts, units = R["points"], R["units"].reset_index()
    ref = reference_medians(pts, units, spec)
    feats = unit_features(pts, units, spec, ref)
    rt = retest_point_features(pts, spec, P._station_rates(pts))
    am, fc, rm, metrics = train_all(units, feats, truth, rt, flag_pct=spec.anomaly_flag_pct,
                                    skip_below=spec.ai_skip_below, steered=spec.steered)
    m = dict(anomaly_precision=metrics["anomaly"]["precision"], anomaly_recall=metrics["anomaly"]["recall"],
             cause=metrics["fault"]["compare"], retest_auc=metrics["retest"]["auc"])
    return spec, dict(ref=ref, anomaly=am, fault=fc, retest=rm), m


@st.cache_data(show_spinner="Testing the lot and running the AI...", max_entries=4)
def run_lot(n_units: int, seed: int, drift: str):
    spec, bundle, _ = get_models()
    prm = SimParams(drift_station=None if drift == "none" else drift, drift_start="2027-01-10", drift_end="2027-01-24")
    meas, truth = simulate(spec, n_units=n_units, seed=seed, start_date="2026-12-01", days=60, params=prm)
    R = P.process(meas, spec, bundle)
    s = P.summarize(R, spec, "lot", truth)
    pts = R["points"][["serial", "ch", "rf_mhz", "lo_mhz", "beam", "station", "test_date", "eirp_dbm", "power_w",
                       "evm_pct", "final_status", "final_reason", "retests_done", "ai_skipped", "retests_saved"]].copy()
    units = R["units"].reset_index()
    t = truth.assign(serial=truth["serial"].astype(str)).set_index("serial")
    units["true_fault"] = t["fault_type"].reindex(units["serial"].astype(str)).to_numpy()
    return dict(s=s, units=units, points=pts, station=R["station"], weekly=R["weekly"], alerts=list(R["alerts"]))


def style(fig, h=340, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=48, b=10), template="plotly_white",
                      title_font_size=15, title_x=0, title_xanchor="left",
                      legend=dict(orientation="h", yanchor="top", y=-0.28, x=0, title_text=""), **kw)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


PCFG = {"displayModeBar": False, "responsive": True}   # no floating toolbar over titles on phones


def show(where, fig):
    where.plotly_chart(fig, width="stretch", config=PCFG)


def pct(x):
    return f"{100 * x:.2f} %"


spec, bundle, train_m = get_models()
st.title("RF ProdTest AI")
st.caption("Production-test judgement and AI analysis for a synthetic 5G NR FR2 (n260) phased-array transmit module. "
           "Pass/fail is decided by **rules**; AI helps with what comes after: whether to retest, which passing units "
           "to inspect, and where failure analysis should start. **All data is synthetic.**")

with st.sidebar:
    st.header("Production lot")
    n_units = st.select_slider("Units in the lot", options=[1000, 2000, 4000, 6000, 8000], value=4000,
                               help="1 unit = 15 channels x 3 beam states = 45 test points")
    drift = st.selectbox("Station with a 2-week drift", ["ST2", "ST1", "ST3", "ST4", "none"],
                         help="Wider EIRP setting spread on one station -> more Retests (an equipment problem, not a product one)")
    if "lot_seed" not in st.session_state:
        st.session_state.lot_seed = 7
    if st.button("Build a new lot", width="stretch"):
        st.session_state.lot_seed += 1
    st.caption(f"Lot seed {st.session_state.lot_seed}. The AI was trained on a separate {TRAIN_UNITS:,}-unit batch.")

L = run_lot(n_units, st.session_state.lot_seed, drift)
s, units, cf = L["s"], L["units"], L["s"]["cf"]

tab_lot, tab_unit, tab_csv, tab_full, tab_about = st.tabs(
    ["Lot: rules vs rules + AI", "Unit inspector", "Judge your own CSV", "Full-scale study (50k units)", "How it works"])

# ------------------------------------------------------------------ 1. lot
with tab_lot:
    st.markdown(f"**{s['n_units']:,} units · {s['period']}** - the same lot processed once with rules only and once "
                "with rules + AI, so the difference is the AI alone.")
    m1, m2, m3, m4 = st.columns(4)
    rt_cut = 1 - s["retests_performed"] / max(cf["retests_performed"], 1)
    m1.metric("Retests performed", f"{s['retests_performed']:,}", f"{-100 * rt_cut:.0f} % vs rules only",
              delta_color="inverse")
    esc_cut = 1 - s["escapes"] / max(cf["escapes"], 1)
    m2.metric("Hidden faults shipped", f"{s['escapes']:,}", f"{-100 * esc_cut:.0f} % vs rules only", delta_color="inverse")
    m3.metric("Fail-cause accuracy (AI)", pct(s["cause_ai_acc"]), f"rules {pct(s['cause_rule_acc'])}", delta_color="off")
    m4.metric("Final yield", pct(s["final_yield"]), f"{100 * (s['final_yield'] - cf['final_yield']):+.2f} pt vs rules only",
              delta_color="off")
    comp = pd.DataFrame([
        ["Final yield", pct(cf["final_yield"]), pct(s["final_yield"])],
        ["First-pass yield (FPY)", pct(cf["fpy"]), pct(s["fpy"])],
        ["Retests performed", f"{cf['retests_performed']:,}", f"{s['retests_performed']:,}"],
        ["Retest time (30 s/point)", f"{cf['retest_hours']:.1f} h", f"{s['retest_hours']:.1f} h"],
        ["Hidden faults shipped (spec-passing faulty units)", f"{cf['escapes']:,}", f"{s['escapes']:,}"],
        ["Units sent to extra inspection (AI flag)", "0", f"{s['n_flagged']:,} ({s['flagged_true']} faulty, "
                                                          f"{s['flagged_false']} false alarm)"],
        ["Fail-cause classification", f"simple rules {pct(s['cause_rule_acc'])}", f"AI {pct(s['cause_ai_acc'])}"],
    ], columns=["Metric", "Rules only", "Rules + AI"])
    st.dataframe(comp, hide_index=True, width="stretch")
    st.caption("Not improved by AI (by design): final yield, FPY and Cpk - those are set by design and process. "
               "AI costs: false-alarm units sent to inspection.")

    c1, c2 = st.columns(2)
    fail = units[units["grade"] == "Fail"]
    pareto = fail["pred_cause_label"].value_counts()
    fig = go.Figure(go.Bar(x=pareto.values, y=pareto.index, orientation="h", marker_color=C_AI,
                           hovertemplate="%{y}: %{x} units<extra></extra>"))
    style(fig, h=320, title=f"Fail causes predicted by AI ({len(fail)} failing units)", xaxis_title="Units",
          yaxis_title=None, yaxis_autorange="reversed")
    show(c1, fig)
    w = L["weekly"]
    fig = go.Figure()
    for i, stn in enumerate(w.columns):
        fig.add_trace(go.Scatter(x=[str(x) for x in w.index], y=100 * w[stn], name=str(stn), mode="lines+markers",
                                 line=dict(color=["#257de0", "#f47230", "#00b894", "#6a4ce2"][i % 4], width=2)))
    style(fig, h=320, title="Retest rate per station and week (drift detection)", xaxis_title="Week",
          yaxis_title="Retest rate (%)", hovermode="x unified")
    show(c2, fig)
    if L["alerts"]:
        st.warning("Station alerts (Retest rate > 2x average): " + "; ".join(L["alerts"]))

    st.markdown("**Hidden-fault screening:** spec-passing units the AI flagged for extra inspection")
    flagged = units[units["anomaly_flag"]].sort_values("anomaly_score", ascending=False)
    st.dataframe(flagged[["serial", "grade", "worst_evm_pct", "anomaly_score", "anomaly_drivers", "pred_cause_label",
                          "true_fault"]].rename(columns={"worst_evm_pct": "worst EVM (%)", "anomaly_score": "anomaly score",
                                                         "anomaly_drivers": "why flagged", "pred_cause_label": "AI cause",
                                                         "true_fault": "ground truth"}).round(3),
                 hide_index=True, width="stretch", height=260)

# ------------------------------------------------------------------ 2. unit inspector
with tab_unit:
    group = st.radio("Show", ["AI-flagged (spec-passing)", "Failing units", "All units"], horizontal=True)
    pool = {"AI-flagged (spec-passing)": units[units["anomaly_flag"]], "Failing units": units[units["grade"] == "Fail"],
            "All units": units}[group]
    if len(pool) == 0:
        st.info("No units in this group for this lot.")
    else:
        serial = st.selectbox("Unit", pool["serial"].astype(str).tolist())
        u = units[units["serial"].astype(str) == serial].iloc[0]
        p = L["points"][L["points"]["serial"].astype(str) == serial]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Grade (rules)", u["grade"])
        m2.metric("Worst EVM", f"{u['worst_evm_pct']:.2f} %")
        m3.metric("AI cause", u["pred_cause_label"], f"confidence {100 * u['pred_conf']:.0f} %", delta_color="off")
        m4.metric("Ground truth", CAUSE_LABEL.get(u["true_fault"], u["true_fault"]))
        if u["anomaly_flag"]:
            st.info(f"Flagged by the anomaly model: {u['anomaly_drivers']}")
        beams = list(spec.beams)
        piv = p.pivot_table(index="rf_mhz", columns="beam", values="evm_pct", observed=True)[beams]
        fig = go.Figure(go.Heatmap(z=piv.values, x=beams, y=[f"{v / 1000:.2f}" for v in piv.index],
                                   colorscale=[[0, "#e8f7f2"], [0.85, "#f2a600"], [1, "#ec4647"]], zmin=1.5, zmax=4.0,
                                   text=np.round(piv.values, 2), texttemplate="%{text}",
                                   colorbar=dict(title="EVM %", thickness=12),
                                   hovertemplate="RF %{y} GHz, %{x}<br>EVM %{z:.2f} %<extra></extra>"))
        style(fig, h=520, title=f"EVM by channel and beam state - {serial} (Pass ≤ 3.15 %, limit 3.5 %)",
              xaxis_title="Beam state", yaxis_title="RF channel (GHz)")
        c1, c2 = st.columns([1.2, 1])
        show(c1, fig)
        c2.dataframe(p[["ch", "rf_mhz", "beam", "eirp_dbm", "power_w", "evm_pct", "final_status", "retests_done",
                        "ai_skipped"]].rename(columns={"rf_mhz": "RF (MHz)", "eirp_dbm": "EIRP (dBm)",
                                                       "power_w": "power (W)", "evm_pct": "EVM (%)",
                                                       "final_status": "result"}).round(3),
                     hide_index=True, height=520, width="stretch")

# ------------------------------------------------------------------ 3. CSV
with tab_csv:
    st.markdown("Upload measurements in the tool's CSV format (one row = one channel/beam measurement; retests are "
                "`attempt` 2 and 3). The lot is judged with the rules and the AI models above.")
    sample_meas, _ = simulate(spec, n_units=20, seed=123, start_date="2027-03-01", days=1, params=SimParams(drift_station=None))
    st.download_button("Download a sample CSV (20 units)", sample_meas.to_csv(index=False).encode(),
                       "sample_measurements.csv", "text/csv")
    up = st.file_uploader("Measurement CSV", type=["csv"])
    if up is not None:
        try:
            dt = {"serial": "category", "lot": "category", "test_date": "category", "station": "category",
                  "plan": "category", "beam": "category", "attempt": "int8"}
            df = pd.read_csv(up, dtype=dt)
            for c in ["eirp_dbm", "vsupply_v", "current_a", "power_w", "evm_pct", "if_mhz", "rf_mhz", "lo_mhz",
                      "temp_c", "az_deg", "el_deg"]:
                if c in df:
                    df[c] = df[c].astype("float32")
            if "power_w" not in df and {"vsupply_v", "current_a"} <= set(df.columns):
                df["power_w"] = (df["vsupply_v"] * df["current_a"]).astype("float32")
            Ru = P.process(df, spec, bundle)
            uu = Ru["units"].reset_index()
            kp = Ru["kp"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Units", f"{kp['n_units']:,}")
            m2.metric("Final yield", pct(kp["final_yield"]))
            m3.metric("AI-flagged units", f"{int(uu['anomaly_flag'].sum())}")
            out = uu[["serial", "grade", "bin", "worst_evm_pct", "fail_reasons", "anomaly_flag", "anomaly_drivers",
                      "pred_cause_label", "pred_conf"]]
            st.dataframe(out.round(3), hide_index=True, width="stretch")
            st.download_button("Download unit results (CSV)", out.to_csv(index=False).encode(), "unit_results.csv",
                               "text/csv")
        except Exception as e:  # show the reason instead of a stack trace
            st.error(f"Could not judge this file: {e}")

# ------------------------------------------------------------------ 4. full study
with tab_full:
    st.markdown("""
Results of the full study (batch 1: 50,000 units before AI; batch 2: 50,000 units after AI), produced with
`python -m eta.cli demo`:

| Metric | Batch 1 · before AI | Batch 2 · no AI | Batch 2 · with AI | Batch 2 · simple rules instead of AI |
|---|---|---|---|---|
| Final yield | 93.01 % | 93.18 % | 93.18 % | 93.18 % |
| FPY | 88.59 % | 88.83 % | 88.83 % | 88.83 % |
| Retests performed | 9,385 | 9,086 | **2,618** | 2,611 (4 points skipped by mistake; AI 0) |
| Hidden faults shipped | 1,135 | 1,153 | 645 | **557** (but finds 0 of 50 LO spurs; AI 21) |
| Fail-cause classification | none | none | **99.6 %** | 95.3 % |
""")
    for f, cap in (("summary.png", "Before / after AI summary"),
                   ("evm_vs_lo.png", "LO-spur faults are missed when only the centre channel is tested")):
        path = os.path.join(ROOT, "docs", f)
        if os.path.exists(path):
            st.image(path, caption=cap, width="stretch")
    st.markdown("Full reports: [combined report (PDF)](https://github.com/every1320/rf-prodtest-ai/blob/main/docs/report_all.pdf) · "
                "[before/after comparison (PDF)](https://github.com/every1320/rf-prodtest-ai/blob/main/docs/comparison.pdf)")

# ------------------------------------------------------------------ 5. about
with tab_about:
    st.markdown(f"""
**Test plan.** 1 unit = 15 channels (400 MHz x 7 + 100 MHz x 8, fixed 9 GHz IF, tuned LO) x 3 beam states
(B0, AZ30, EL30) = 45 points. Each point records EIRP, EVM, voltage, current and power.

**Rules (decide pass/fail - traceable and auditable).** EIRP outside 43 ± 0.5 dBm -> Retest (up to 2 retests);
power outside 18.0-21.5 W -> Fail; EVM ≤ 3.15 % Pass, ≤ 3.5 % Marginal (3GPP TS 38.104 256QAM limit), above -> Fail.

**AI (helps after the rules).**
1. Retest-recovery prediction (gradient boosting): skip retests that are unlikely to recover.
   AUC on held-out points of the training batch: {train_m['retest_auc']:.3f}.
2. Hidden-fault screening (Isolation Forest, unsupervised): flag the top 2 % most unusual spec-passing units.
   Precision {100 * train_m['anomaly_precision']:.1f} %, recall {100 * train_m['anomaly_recall']:.1f} % (training batch).
3. Fail-cause classification (gradient boosting, 7 classes): AI {100 * train_m['cause']['ai_acc']:.1f} % vs simple rules
   {100 * train_m['cause']['rule_acc']:.1f} % on held-out failing units.

**Honest limits.** The fault symptoms in synthetic data were designed in advance, so a well-written rule does about as well
as the AI for most of them; the AI's edge is catching patterns a single rule misses (e.g. LO spurs look the same on all beams).
This demo trains on {TRAIN_UNITS:,} units instead of 50,000, so its numbers differ slightly from the full study.

Code: [github.com/every1320/rf-prodtest-ai](https://github.com/every1320/rf-prodtest-ai)
""")
