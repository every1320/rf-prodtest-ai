"""HTML reports (single file, charts embedded as SVG)."""
from __future__ import annotations

import html
import io
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import Spec  # noqa: E402
from .judge import valid_final_mask  # noqa: E402

# Colors (validated default palette) - series: blue/orange/teal/yellow; status colors kept separate
C = {
    "s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "s4": "#f2a600",
    "text": "#191919", "text2": "#666666", "grid": "#e6e6e6", "axis": "#bdbdbd",
    "good": "#0aac23", "warn": "#fbb315", "crit": "#dc3c3d",
}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": C["axis"],
    "axes.labelcolor": C["text2"], "xtick.color": C["text2"], "ytick.color": C["text2"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
    "svg.fonttype": "none",
})


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.find("<svg"):]


def _hist(ax, data_by_beam, bins, lines, xlabel, title):
    cols = [C["s1"], C["s2"], C["s3"], C["s4"]]
    for (beam, d), col in zip(data_by_beam.items(), cols):
        ax.hist(d, bins=bins, histtype="step", linewidth=2, color=col, label=beam)
    top = ax.get_ylim()[1]
    for k, (x, lab) in enumerate(lines):
        ax.axvline(x, color=C["text2"], linewidth=1, linestyle="--")
        ax.text(x, top * (0.9 if k == 0 else 0.25), f" {lab}", color=C["text"], fontsize=8, va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Points (log)")
    ax.set_title(title, loc="left", color=C["text"], fontsize=10)
    ax.legend(frameon=False, loc="upper right")


def chart_distributions(points: pd.DataFrame, spec: Spec) -> str:
    v = points.loc[valid_final_mask(points), ["beam", "evm_pct", "power_w"]]
    v = v.assign(beam=v["beam"].astype(str))
    lim = spec.evm_marginal
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    _hist(axs[0], {b: v.loc[v["beam"] == b, "evm_pct"] for b in spec.beams},
          np.linspace(lim * 0.4, lim * 1.5, 89),
          [(spec.evm_pass, f"Pass ≤{spec.evm_pass}"), (spec.evm_marginal, f"Fail >{spec.evm_marginal}")],
          "EVM (%rms)", "EVM distribution by beam state")
    _hist(axs[1], {b: v.loc[v["beam"] == b, "power_w"] for b in spec.beams},
          np.linspace(spec.power_min - 2.5, spec.power_max + 2.5, 81),
          [(spec.power_min, f"{spec.power_min} W"), (spec.power_max, f"{spec.power_max} W")],
          "Power consumption (W)", "Power by beam state")
    fig.tight_layout()
    return _svg(fig)


def chart_heatmaps(points: pd.DataFrame, spec: Spec) -> str:
    """Mean EVM by channel (columns) x beam state (rows), one panel per bandwidth plan."""
    v = points.loc[valid_final_mask(points), ["plan", "ch", "beam", "evm_pct"]]
    v = v.assign(plan=v["plan"].astype(str), beam=v["beam"].astype(str))
    plans = list(spec.plans.keys())
    widths = [len(spec.plans[p]["channels"]) for p in plans]
    fig, axs = plt.subplots(1, len(plans), figsize=(11, 2.9), gridspec_kw={"width_ratios": widths, "wspace": 0.25})
    axs = np.atleast_1d(axs)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    m_all = v.groupby(["plan", "beam", "ch"])["evm_pct"].mean()
    vmin, vmax = m_all.min(), m_all.max()
    for ax, plan in zip(axs, plans):
        pv = m_all.loc[plan].unstack("ch").reindex(list(spec.beams))
        chans = spec.plans[plan]["channels"]
        im = ax.imshow(pv.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(pv.shape[1]), [f"CH{c}\n{chans[c] / 1000:.2f}" for c in pv.columns], fontsize=8)
        ax.set_yticks(range(pv.shape[0]), list(pv.index))
        ax.grid(False)
        for a in range(pv.shape[0]):
            for b in range(pv.shape[1]):
                val = pv.values[a, b]
                frac = (val - vmin) / (vmax - vmin + 1e-9)
                ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if frac > 0.55 else C["text"])
        ax.set_title(f"{plan} MHz channels — mean EVM (%), beam \\ RF (GHz)", loc="left", color=C["text"], fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=list(axs), fraction=0.02, pad=0.02, label="EVM %")
    return _svg(fig)


def chart_station_weekly(weekly: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.0))
    cols = [C["s1"], C["s2"], C["s3"], C["s4"]]
    for st, col in zip(weekly.columns, cols):
        y = weekly[st] * 100
        ax.plot(weekly.index, y, color=col, linewidth=2, marker="o", markersize=4, label=st)
    ax.set_ylabel("First-test retest rate (%)")
    ax.set_title("Weekly retest rate by test station", loc="left", color=C["text"], fontsize=10)
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return _svg(fig)



def chart_weekly_yield(units: pd.DataFrame) -> str:
    """Weekly FPY and final-yield trend."""
    d = pd.DataFrame({
        "week": pd.to_datetime(units["test_date"]).dt.to_period("W").dt.start_time,
        "fpy": units["first_pass"].astype(float),
        "final": units["grade"].isin(["Pass", "Marginal"]).astype(float),
    })
    w = d.groupby("week").agg(fpy=("fpy", "mean"), final=("final", "mean"), n=("fpy", "size"))
    fig, ax = plt.subplots(figsize=(10, 3.0))
    same = np.allclose(w["fpy"], w["final"])
    series = [("final", "Final yield", C["s1"])] if same else [("final", "Final yield", C["s1"]), ("fpy", "FPY", C["s2"])]
    for col, lab, colr in series:
        y = w[col] * 100
        ax.plot(w.index, y, color=colr, linewidth=2, marker="o", markersize=4, label=lab)
        ax.annotate(lab, (w.index[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    color=C["text"], fontsize=8, va="center")
    lo = min(w["fpy"].min(), w["final"].min()) * 100
    ax.set_ylim(max(0, lo - 3), 100)
    ax.set_ylabel("Yield (%)")
    title = "Weekly yield (first-test only: FPY = final yield)" if same else "Weekly final yield and FPY"
    ax.set_title(title, loc="left", color=C["text"], fontsize=10)
    if not same:
        ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _svg(fig)


def chart_fail_pareto(summary: pd.DataFrame, ai: bool = True) -> str:
    """Fail Pareto - horizontal bars, largest first, with count / share / cumulative share at the bar end.
    (AI: by estimated cause / before AI: by fail reason)"""
    s = summary.sort_values("Units", ascending=True)
    total = s["Units"].sum()
    labels = list(s["Item"])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(s) + 0.9))
    bars = ax.barh(labels, s["Units"], color=C["s1"], height=0.6)
    cum = (s["Units"][::-1].cumsum() / total)[::-1]
    for b, v, c in zip(bars, s["Units"], cum):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {v:,} ({v / total:.0%}, cum. {c:.0%})",
                va="center", fontsize=8, color=C["text"])
    ax.set_xlim(0, s["Units"].max() * 1.4)
    ax.set_xlabel("Fail units" if ai else "Fail units (a unit can have several reasons)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Fail causes (AI-estimated), Pareto order" if ai else "Fail reasons (spec items), Pareto order",
                 loc="left", color=C["text"], fontsize=10)
    fig.tight_layout()
    return _svg(fig)


def chart_lo_evm(points: pd.DataFrame, spur_serials, spec: Spec, label: str = "Highlighted units", seed: int = 0) -> str:
    """EVM vs LO frequency - population median and 1-99th percentile band, with suspected LO-spur units as dots."""
    ok = valid_final_mask(points)
    lo = points["lo_mhz"].to_numpy(float)[ok]
    ev = points["evm_pct"].to_numpy(float)[ok]
    sp = points["serial"].isin(list(spur_serials)).to_numpy()[ok]
    los = np.unique(lo)
    med = np.array([np.median(ev[(lo == x) & ~sp]) for x in los])
    p01 = np.array([np.percentile(ev[(lo == x) & ~sp], 1) for x in los])
    p99 = np.array([np.percentile(ev[(lo == x) & ~sp], 99) for x in los])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.fill_between(los, p01, p99, color="#cce3fd", label="Other units, 1-99th pct", zorder=0)
    ax.plot(los, med, color=C["s1"], linewidth=2, marker="o", markersize=4, label="Other units, median", zorder=3)
    if sp.any():
        rng = np.random.default_rng(seed)
        x = lo[sp] + rng.uniform(-60, 60, sp.sum())
        ax.scatter(x, ev[sp], s=5, color=C["s2"], alpha=0.25, linewidths=0, rasterized=True, zorder=1,
                   label=f"{label} (n={len(spur_serials):,})")
    for y, lab in [(spec.evm_pass, f"{spec.evm_pass}%"), (spec.evm_marginal, f"{spec.evm_marginal}%")]:
        ax.axhline(y, color=C["text2"], linewidth=1, linestyle="--")
        ax.text(los[0] - 60, y, lab, color=C["text"], fontsize=8, va="bottom")
    from .freq_plan import build_combos
    ref_lo = float(build_combos(spec).loc[lambda d: d["reference"], "lo_mhz"].iloc[0])
    ax.axvline(ref_lo, color=C["axis"], linewidth=1)
    ax.text(ref_lo, ax.get_ylim()[1], " center channel", color=C["text2"], fontsize=8, va="top")
    ax.set_xlabel("LO (MHz)")
    ax.set_ylabel("EVM (%rms)")
    ax.set_title("EVM vs LO frequency", loc="left", color=C["text"], fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    return _svg(fig)


def chart_anomaly_scatter(spread, score, flagged, threshold, seed: int = 0) -> str:
    """Anomaly detection - x: EVM spread between beam states, y: anomaly score. Spec-passing units only."""
    rng = np.random.default_rng(seed)
    norm = np.flatnonzero(~flagged)
    if len(norm) > 8000:
        norm = rng.choice(norm, 8000, replace=False)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.scatter(spread[norm] * 100, score[norm], s=6, color="#9c9c9c", alpha=0.35, linewidths=0,
               rasterized=True, label=f"Normal (sample {len(norm):,})")
    ax.scatter(spread[flagged] * 100, score[flagged], s=10, color=C["s2"], alpha=0.8, linewidths=0,
               rasterized=True, label=f"Flagged anomalous ({flagged.sum():,})")
    ax.axhline(threshold, color=C["text2"], linewidth=1, linestyle="--")
    ax.text(ax.get_xlim()[1], threshold, "flag threshold ", color=C["text"], fontsize=8, ha="right", va="bottom")
    ax.set_xlabel("EVM spread between beam states (% of population median)")
    ax.set_ylabel("Anomaly score")
    ax.set_title("Anomaly detection on spec-passing units", loc="left", color=C["text"], fontsize=10)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    return _svg(fig)


# ---- HTML assembly -------------------------------------------------------
BADGE = {
    "Pass": ("good", "✓ Pass"), "Marginal": ("warn", "▲ Marginal"),
    "Fail": ("crit", "✕ Fail"), "Retest": ("info", "↻ Retest"),
}


def badge(s: str) -> str:
    cls, lab = BADGE.get(s, ("info", s))
    return f'<span class="badge {cls}">{lab}</span>'


def table(df: pd.DataFrame, fmt: dict | None = None, raw_cols: tuple = ()) -> str:
    fmt = fmt or {}
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            if c in raw_cols:
                tds.append(f"<td>{v}</td>")
            elif c in fmt and pd.notna(v) and v != "":
                tds.append(f'<td class="num">{fmt[c].format(v)}</td>')
            else:
                num = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                tds.append(f'<td class="{"num" if num else ""}">{html.escape(str(v))}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="tile"><div class="tl">{label}</div><div class="tv">{value}</div><div class="ts">{sub}</div></div>'


CSS = """
:root{--text:#191919;--text2:#666;--line:#e6e6e6;--bg:#fff;--soft:#f7f7f5;}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
color:var(--text);background:var(--bg);line-height:1.55}
main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 8px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:14px;margin:18px 0 6px}
.meta{color:var(--text2);font-size:13px}
.note{color:var(--text2);font-size:12.5px;margin:6px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}
.tile{background:var(--soft);border-radius:8px;padding:12px 14px}
.tl{font-size:12px;color:var(--text2)}.tv{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.ts{font-size:11.5px;color:var(--text2)}
.tbl{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:12.5px;min-width:100%}
th{text-align:left;font-weight:600;color:var(--text2);border-bottom:1px solid #ccc;padding:6px 8px;white-space:nowrap}
td{border-bottom:1px solid var(--line);padding:5px 8px;white-space:nowrap}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11.5px;font-weight:600;color:#191919}
.badge.good{background:#d7f3dc}.badge.warn{background:#feecc4}.badge.crit{background:#f9d6d6}.badge.info{background:#dde9fb}
.alert{background:#f9d6d6;border-radius:8px;padding:10px 14px;margin:10px 0;font-size:13.5px}
.ok{background:#d7f3dc;border-radius:8px;padding:10px 14px;margin:10px 0;font-size:13.5px}
.chart svg{max-width:100%;height:auto}
code{background:var(--soft);padding:1px 5px;border-radius:4px;font-size:12px}
@page{size:A4 landscape;margin:11mm 12mm}
@media print{
  *{-webkit-print-color-adjust:exact;print-color-adjust:exact}
  html{zoom:.88}
  main{max-width:none;padding:0}
  .tile,.chart,.alert,.ok,tr,h2,h3{break-inside:avoid}
  h2,h3{break-after:avoid}
  .tbl{overflow:visible}
  a{color:inherit;text-decoration:none}
  .tbl.long tbody tr:nth-child(n+21){display:none}
  .tbl.long::after{content:"Note: the PDF shows the top 20 rows only. See the HTML report or CSV for the full list.";
    display:block;font-size:11px;color:#666;margin-top:4px}
}
"""


def mark_long_tables(html_text: str, limit: int = 20) -> str:
    """Mark tables with more than `limit` rows as 'long' so that print (PDF) shows only the top rows."""
    def mark(m):
        body = m.group(0)
        if body.count("<tr>") > limit + 1:
            return re.sub(r"<div class=[\'\"]tbl[\'\"]>", "<div class='tbl long'>", body, count=1)
        return body
    return re.sub(r"<div class=[\'\"]tbl[\'\"]><table>.*?</table></div>", mark, html_text, flags=re.S)


def build_report(title, spec: Spec, mode, points, kp, retest, station_tbl, weekly, alerts, cpk,
                 fail_tbl, fail_summary, n_fail_total, anomaly_tbl, retest_tbl,
                 model_metrics=None, eval_metrics=None, source_note="", charts=None) -> str:
    charts = charts or {}
    ai = mode == "ai"
    parts = []

    def chart(key, note=""):
        if charts.get(key):
            parts.append(f"<div class='chart'>{charts[key]}</div>")
            if note:
                parts.append(f"<div class='note'>{note}</div>")

    dcat = pd.Index(points["test_date"].cat.categories).astype(str)
    used = np.unique(points["test_date"].cat.codes.to_numpy())
    d0, d1 = dcat[used].min(), dcat[used].max()
    pct = lambda x: f"{x * 100:.1f}%"  # noqa: E731
    parts.append(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                 f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
                 f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>")
    parts.append(f"<h1>{html.escape(title)}</h1>")
    parts.append(f"<div class='meta'>Test period {d0} to {d1} · {kp['n_units']:,} units · {kp['n_points']:,} points "
                 f"({kp['n_points'] // max(kp['n_units'], 1) // len(spec.beams)} channels × {len(spec.beams)} beams per unit) · Processing <b>{'rules + AI' if ai else 'rules only (before AI)'}</b> · "
                 f"Generated {datetime.now():%Y-%m-%d %H:%M}</div>")
    if source_note:
        parts.append(f"<div class='note'>{html.escape(source_note)}</div>")
    parts.append(
        f"<div class='note'>Limits: EIRP {spec.eirp_target}±{spec.eirp_tol} dBm (outside → Retest), "
        f"power {spec.power_min}–{spec.power_max} W (per beam state), EVM ≤{spec.evm_pass}% Pass (Bin 1) · "
        f"≤{spec.evm_marginal}% Marginal (Bin 2) · above → Fail (Bin 9), "
        f"{spec.waveform['standard']} {spec.waveform['modulation']} (EVM limit: {spec.waveform.get('evm_reference', '')}). "
        f"Up to {spec.max_retests} retests; if EIRP is still out of window, the point fails.</div>")

    # 1. Summary
    parts.append("<h2>1. Summary</h2><div class='tiles'>")
    parts.append(tile("Final yield", pct(kp["final_yield"]), "Pass + Marginal"))
    parts.append(tile("FPY (first-pass yield)", pct(kp["fpy"]),
                      f"{(kp['final_yield'] - kp['fpy']) * 100:.1f} pp below final yield"))
    parts.append(tile("Pass (Bin 1)", f"{kp['n_pass']:,}", pct(kp["n_pass"] / kp["n_units"])))
    parts.append(tile("Marginal (Bin 2)", f"{kp['n_marginal']:,}", pct(kp["n_marginal"] / kp["n_units"])))
    parts.append(tile("Fail (Bin 9)", f"{kp['n_fail']:,}", pct(kp["n_fail"] / kp["n_units"])))
    if kp["n_retest_pending"]:
        parts.append(tile("Retest pending", f"{kp['n_retest_pending']:,}", "units needing retest"))
    parts.append(tile("Retests performed", f"{retest['retests_performed']:,}",
                      f"≈ {retest['retests_performed'] * spec.retest_point_seconds / 3600:.1f} h (assumed {spec.retest_point_seconds:g} s/point)"))
    if ai:
        parts.append(tile("Retests skipped by AI", f"{retest['ai_skipped_points']:,} pts",
                          f"{retest['retests_saved']:,} retests saved" if retest["retests_saved"] else "pre-retest data - skip recommended"))
        parts.append(tile("Flagged (spec-passing units)", f"{int(kp.get('n_flagged', 0)):,}", "for extra inspection"))
    parts.append("</div>")
    chart("weekly_yield", "Weekly totals. The gap between FPY and final yield is the units recovered by retest; FPY dips during equipment drift.")

    # 2. Distributions and Cpk
    parts.append("<h2>2. EVM and power distributions, process capability</h2>")
    parts.append(f"<div class='chart'>{chart_distributions(points, spec)}</div>")
    ct = cpk.copy()
    ct.columns = ["Beam", "EVM mean (%)", "EVM σ", f"EVM Cpk (≤{spec.evm_marginal}%)",
                  f"EVM Cpk (≤{spec.evm_pass}%)", "Power mean (W)", "Power σ", "Power Cpk"]
    parts.append(table(ct, {c: "{:.3f}" for c in ct.columns[1:]}))
    parts.append("<div class='note'>Cpk ≥ 1.33 is the usual target. EVM has an upper limit only, so its Cpk is one-sided. "
                 "Only final values measured at a valid EIRP are used.</div>")

    # 3. Frequency
    parts.append("<h2>3. EVM by channel and beam state</h2>")
    parts.append("<div class='note'>Rows are beam states (B0 boresight, AZ30 azimuth 30°, EL30 elevation 30°); columns are channels (RF, GHz). One panel per bandwidth plan.</div>")
    parts.append(f"<div class='chart'>{chart_heatmaps(points, spec)}</div>")
    chart("lo_evm", ("The blue band is the 1st-99th percentile EVM of all other units at each LO; orange dots are "
                     + ("units the AI classified as 'LO spur'" if ai else "units that fail only on high-LO channels")
                     + ". Testing only the center channel would miss faults that show up only at high LO."))

    # 4. Stations
    parts.append("<h2>4. Test station Retest monitoring (rule)</h2>")
    if alerts or station_tbl["alert"].any():
        msgs = list(alerts) + [f"{s} (whole period)" for s in station_tbl.loc[station_tbl["alert"], "station"]]
        parts.append(f"<div class='alert'>⚠ Alert: {'; '.join(msgs)} - Retest rate exceeded "
                     f"{spec.station_alert_ratio:g}x the average. Check the station condition and calibration history (cables, chamber, power sensor) for that period.</div>")
    else:
        parts.append("<div class='ok'>✓ Retest rates are within the normal range at all stations.</div>")
    st = station_tbl.copy()
    st["alert"] = st["alert"].map({True: "⚠ Alert", False: "Normal"})
    st.columns = ["Station", "Points", "Retest points", "Retest rate", "vs average", "Whole-period status"]
    parts.append(table(st, {"Points": "{:,}", "Retest points": "{:,}", "Retest rate": "{:.2%}", "vs average": "{:.2f}×"}))
    if weekly is not None and len(weekly) > 1:
        parts.append(f"<div class='chart'>{chart_station_weekly(weekly)}</div>")
    parts.append("<div class='note'>Short equipment drift gets buried in the whole-period average, so alerts are also raised per week. This is a rule, not AI.</div>")

    # 5. Fail
    if ai:
        parts.append("<h2>5. Failed units and causes (AI classification)</h2>")
        parts.append("<div class='note'>Fail is decided by the rules. 'AI-estimated cause' is the prediction of the fault-cause "
                     "classifier and serves as a guide for FA (failure analysis) priority.</div>")
    else:
        parts.append("<h2>5. Failed units and fail reasons</h2>")
        parts.append("<div class='note'>Before AI: we only know which spec item failed (the reason); the cause has to be found by FA, unit by unit.</div>")
    if fail_summary is not None:
        parts.append(f"<h3>{'Failed units by AI-estimated cause' if ai else 'Failed units by fail reason (a unit can have several reasons)'}</h3>")
        chart("pareto")
        parts.append(table(fail_summary))
        if n_fail_total > len(fail_tbl):
            parts.append(f"<div class='note'>Showing the top {len(fail_tbl)} of {n_fail_total:,} failed units by number of failing points. "
                         f"See units_result.csv for all units.</div>")
    parts.append(table(fail_tbl, raw_cols=("Result",)) if len(fail_tbl) else "<p>No units</p>")

    # 6. Anomalies
    parts.append("<h2>6. Units that pass spec but look abnormal</h2>")
    if ai:
        parts.append("<div class='note'>The AI (Isolation Forest) learns how normal units behave (differences between beam states, "
                     "LO / bandwidth / band-edge dependence, power) and flags units that are within spec but deviate. "
                     "These units go to extra inspection before shipping.</div>")
        chart("anomaly", "The x-axis is the feature that most often drives a flag (EVM spread between beam states); the y-axis is the anomaly score. "
                         "Units above the dashed line are flagged; some have a small x value and are flagged because of other features.")
        parts.append(table(anomaly_tbl, {"Anomaly score": "{:.3f}"}, raw_cols=("Result",))
                     if anomaly_tbl is not None and len(anomaly_tbl) else "<p>No units</p>")
    else:
        parts.append("<div class='note'>Before AI: only the spec is checked, so faults hiding inside the spec are shipped "
                     "(see 'hidden faults shipped' in the comparison report).</div>")

    # 7. Retest handling
    parts.append("<h2>7. Retest handling</h2>")
    rows = [
        ["Points with Retest on first test", f"{retest['first_retest_points']:,} pts"],
        ["Retests actually performed", f"{retest['retests_performed']:,} (≈ {retest['retests_performed'] * spec.retest_point_seconds / 3600:.1f} h, assumed {spec.retest_point_seconds:g} s/point)"],
        ["Recovered by retest (valid measurement)", f"{retest['recovered_points']:,} pts"],
        [f"{spec.max_retests} retests used up → Fail", f"{retest['exhausted_points']:,} pts"],
    ]
    if ai:
        rows += [["Retest skipped on AI advice → Fail, sent to analysis", f"{retest['ai_skipped_points']:,} pts ({retest['retests_saved']:,} retests saved)"]]
    if retest["pending_points"]:
        rows += [["Waiting for retest", f"{retest['pending_points']:,} pts"]]
    parts.append(table(pd.DataFrame(rows, columns=["Item", "Value"])))
    if ai:
        parts.append(f"<div class='note'>From first-test information only, the AI predicts the chance that a retest will recover the point and skips the retest if it is below {spec.ai_skip_below:.0%}. "
                     "Skipped points keep their first-test values and become Fail (sent to analysis).</div>")
    if retest_tbl is not None and len(retest_tbl):
        parts.append("<h3>Retest queue</h3>" + table(retest_tbl.head(40), {"Recovery prob.": "{:.0%}", "EIRP (dBm)": "{:.2f}"}))
        parts.append("<div class='note'>See retest_todo.csv for the full list.</div>")

    # 8. Model validation / scoring against ground truth
    if model_metrics:
        parts.append("<h2>8. Validation of the AI models trained on this batch - vs simple rules (synthetic ground truth)</h2>")
        a, f, r = model_metrics["anomaly"], model_metrics["fault"], model_metrics["retest"]
        parts.append(compare_section(a["compare"], f["compare"], r["compare"],
                                     scope="training data (anomaly: all spec-passing units; cause: 20% test split; Retest: 25% test split)"))
        rep = pd.DataFrame(f["report"]).T
        rep = rep.drop(index=[i for i in ["accuracy", "macro avg", "weighted avg"] if i in rep.index]).reset_index()
        rep.columns = ["Fault type", "Precision", "Recall", "F1", "Test units"]
        parts.append(f"<h3>Cause classifier performance by type (test set {f['n_test']:,} units, all units)</h3>")
        parts.append(table(rep, {"Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.3f}", "Test units": "{:.0f}"}))
        parts.append(f"<div class='note'>Retest recovery model AUC {r['auc']:.4f}. "
                     "Note: in synthetic data the fault patterns separate cleanly, so scores are higher than they would be on real data. "
                     "Retrain and revalidate with real measurements and FA labels.</div>")
    if eval_metrics:
        parts.append("<h2>8. Scoring against ground truth - AI vs simple rules (synthetic data only)</h2>")
        parts.append("<div class='note'>Anomaly detection and cause classification are scored against truth.csv (synthetic ground truth); Retest decisions against the actual retest outcomes.</div>")
        parts.append(compare_section(eval_metrics["anomaly"], eval_metrics["cause"], eval_metrics.get("retest"),
                                     scope="whole batch"))

    parts.append("</main></body></html>")
    return mark_long_tables("".join(parts))


RULE_TXT = {
    "worst": "Flag the same number of units, highest worst-case EVM first",
    "axisdiff": "Flag the same number of units, largest EVM spread between beam states first",
    "cause": "Classify by fail reason: power high → bias high, power low → bias low, EIRP low → gain shortfall, "
             "fails only on high-LO channels → LO spur, fails on one steered axis only → scan-axis degradation",
    "retest": "Skip if the same unit/beam has ≥ 5 Retest points and ≥ 80% of them are EIRP-low",
}


def compare_section(a: dict, c: dict, r: dict | None, scope: str, retest_estimated: bool = False) -> str:
    rows = []
    rows.append(["Anomaly detection", f"Find hidden faults among spec-passing units ({a['k']:,} flagged, {a['n_hidden']:,} hidden faults, base rate {a['base_rate']:.1%})",
                 f"Precision {a['ai']['precision']:.1%} · recall {a['ai']['recall']:.1%}",
                 f"{RULE_TXT['worst']}: precision {a['rule_worst']['precision']:.1%} · recall {a['rule_worst']['recall']:.1%}<br>"
                 f"{RULE_TXT['axisdiff']}: precision {a['rule_axisdiff']['precision']:.1%} · recall {a['rule_axisdiff']['recall']:.1%}",
                 _verdict(a["ai"]["precision"], max(a["rule_worst"]["precision"], a["rule_axisdiff"]["precision"]))])
    rows.append(["Cause classification", f"Identify the fault cause of {c['n_fail']:,} failed units",
                 f"Accuracy {c['ai_acc']:.1%}", f"{RULE_TXT['cause']}: accuracy {c['rule_acc']:.1%}",
                 _verdict(c["ai_acc"], c["rule_acc"])])
    if r:
        lab = "Retests saved (est.)" if retest_estimated else "Retests saved"
        rows.append(["Retest decision", f"Screen out points that will not recover on retest ({r['n_unrecoverable']:,} of {r['n']:,} points unrecoverable)",
                     f"Skipped {r['ai']['skip']:,} pts · correct {r['ai']['caught']:,} · wrong {r['ai']['wrong']:,}<br>"
                     f"{lab} {r['ai']['saved']:,}/{r['total_retests']:,}",
                     f"{RULE_TXT['retest']}: skipped {r['rule']['skip']:,} pts · correct {r['rule']['caught']:,} · wrong {r['rule']['wrong']:,}<br>"
                     f"{lab} {r['rule']['saved']:,}/{r['total_retests']:,}",
                     _verdict_retest(r)])
    h = "<tr><th>Task</th><th>What it does</th><th>AI</th><th>Simple rule</th><th>Verdict</th></tr>"
    body = "".join("<tr>" + "".join(f"<td style='white-space:normal'>{x}</td>" for x in row) + "</tr>" for row in rows)
    html_ = (f"<div class='note'>Scope: {scope}</div>"
             f"<div class='tbl'><table><thead>{h}</thead><tbody>{body}</tbody></table></div>")
    if "by_type" in a:
        bt = a["by_type"].reset_index()
        bt.columns = ["Hidden fault type", "Units", "Caught by AI", "Rule (worst EVM)", "Rule (beam spread)"]
        html_ += ("<h3>Anomaly detection - units caught by fault type</h3>" + table(bt)
                  + "<div class='note'>Each rule catches only the symptom it was designed for (e.g. the beam-spread rule misses LO spurs, which look the same on every beam). "
                    "The AI catches several types with one model, but combining several rules written with knowledge of the symptoms gets similar results.</div>")
    return html_


def _verdict(ai: float, rule: float) -> str:
    d = ai - rule
    if d >= 0.05 and ai >= rule * 1.2:
        return f"<b>AI better</b> (+{d * 100:.1f} pp)"
    if d > 0.005:
        return f"AI slightly better (+{d * 100:.1f} pp)"
    if d >= -0.005:
        return "Similar - rules are enough"
    return f"Rule better ({d * 100:.1f} pp)"


def _verdict_retest(r: dict) -> str:
    """Wrong skips (skipping a point that would recover) weigh 3x. A difference within 1% of the
    unrecoverable points counts as similar, within 5% as slightly better."""
    ai, ru = r["ai"], r["rule"]
    ai_s, ru_s = ai["caught"] - 3 * ai["wrong"], ru["caught"] - 3 * ru["wrong"]
    d, base = ai_s - ru_s, max(r["n_unrecoverable"], 1)
    if abs(d) <= max(0.01 * base, 5):
        return "Similar - rules are enough"
    who = "AI" if d > 0 else "Rule"
    if abs(d) <= 0.05 * base:
        return f"{who} slightly better (wrong skips: AI {ai['wrong']} / rule {ru['wrong']})"
    return f"<b>{who} better</b>"


# ---- Before vs after AI comparison report ---------------------------------
def chart_compare_bars(before: dict, after: dict) -> str:
    """Retests and hidden-fault escapes - three bars: before / after without AI (counterfactual) / after with AI."""
    cats = ["Batch 1\n(before AI)", "Batch 2\nwithout AI", "Batch 2\nwith AI"]
    cols = ["#9c9c9c", "#c4c4c4", C["s1"]]
    panels = [
        ("Retests performed", [before["retests_performed"], after["cf"]["retests_performed"], after["retests_performed"]], "{:,.0f}"),
        ("Hidden faults shipped (escapes)", [before["escapes"], after["cf"]["escapes"], after["escapes"]], "{:,.0f}"),
        ("Fail units", [before["n_fail"], after["cf"]["n_fail"], after["n_fail"]], "{:,.0f}"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0))
    for ax, (t, vals, fmt) in zip(axs, panels):
        bars = ax.bar(cats, vals, color=cols, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom",
                    fontsize=8, color=C["text"])
        ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
        ax.set_title(t, loc="left", color=C["text"], fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return _svg(fig)


def _chg(a, b, pct_unit=False, lower_better=True):
    """Change b - a with a direction word. pct_unit=True for rates (percentage points)."""
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)):
        return "—"
    d = b - a
    if pct_unit:
        s = f"{d * 100:+.2f} pp"
    else:
        rel = f" ({d / a:+.0%})" if a else ""
        s = f"{d:+,.0f}{rel}" if abs(d) >= 1 or d == 0 else f"{d:+.3f}"
    good = (d < 0) if lower_better else (d > 0)
    if abs(d) < 1e-12:
        return f"{s} · no change"
    return f"{s} · {'better' if good else 'worse'}"


TYPE_LABEL = {"scan_degraded": "scan-axis EVM degraded", "lo_spur": "LO spur", "bias_high": "bias high",
              "bias_low": "bias low", "scan_gain_short": "gain shortfall when steered",
              "scan_imbalance_mild": "scan-axis mild degradation"}


def build_comparison(before: dict, after: dict, spec: Spec) -> str:
    b, a, cf = before, after, after["cf"]
    pct = lambda x: f"{x * 100:.2f}%"  # noqa: E731
    hrs = lambda x: f"{x:,.1f} h"  # noqa: E731
    sec = spec.retest_point_seconds
    saved_retests = cf["retests_performed"] - a["retests_performed"]
    yield_cost = cf["final_yield"] - a["final_yield"]

    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Before vs after AI</title><style>{CSS}</style></head><body><main>"]
    parts.append("<h1>Before vs after AI - 50,000 production units each</h1>")
    parts.append(f"<div class='meta'>Batch 1 (before AI) {b['period']} · {b['n_units']:,} units &nbsp;|&nbsp; "
                 f"Batch 2 (after AI) {a['period']} · {a['n_units']:,} units · Generated {datetime.now():%Y-%m-%d %H:%M}</div>")
    parts.append("<div class='note'>Batch 1 was processed with rules only; its results and FA results (synthetic ground truth) were used to train the AI. "
                 "Batch 2 was processed with the trained AI. The two batches are different products, so numbers such as yield also differ by batch. "
                 "<b>The AI effect is therefore measured against 'batch 2 processed without AI'.</b></div>")

    # Key findings
    parts.append("<h2>1. Conclusions</h2>")
    good = [
        f"<b>{saved_retests:,} retests saved</b> ({cf['retests_performed']:,} → {a['retests_performed']:,}, "
        f"{saved_retests / max(cf['retests_performed'], 1):.0%} fewer, about {saved_retests * sec / 3600:,.1f} h - assuming {sec:g} s/point)",
        f"<b>{cf['escapes'] - a['escapes']:,} fewer hidden faults shipped</b> ({cf['escapes']:,} → {a['escapes']:,} units, "
        f"escape rate {cf['escape_rate']:.2%} → {a['escape_rate']:.2%}) - spec-passing units with abnormal trends are caught by extra inspection",
        f"<b>Automatic fail-cause classification</b>: before, all {b['n_fail']:,} failed units went to FA → now {a['n_fail']:,} units are classified automatically, accuracy {a['cause_ai_acc']:.1%} "
        f"(simple rules on the same fails: {a['cause_rule_acc']:.1%})",
    ]
    if abs(yield_cost) < 1e-9:
        ytxt = "final yield is the same as without AI"
    else:
        ytxt = f"final yield is actually {yield_cost * 100:.2f} pp lower (see costs below)"
    same = [
        f"<b>AI does not improve final yield or FPY.</b> In batch 2, FPY is {pct(a['fpy'])} with or without AI, and "
        f"{ytxt}. Yield is set by design, process and parts.",
        f"<b>EVM and power process capability (Cpk) are unchanged</b> (EVM Cpk batch 1 {b['evm_cpk']:.2f} / batch 2 {a['evm_cpk']:.2f}, "
        f"power Cpk {b['power_cpk']:.2f} / {a['power_cpk']:.2f}). AI does not change measured values; it supports decisions and screening.",
        "<b>Equipment drift</b> was caught by the weekly rule in both batches (not AI). "
        f"Batch 1: {', '.join(b['alerts']) or 'none'} / batch 2: {', '.join(a['alerts']) or 'none'}",
    ]
    swp, swu, swf = a.get("skip_wrong_points", 0), a.get("skip_wrong_units", 0), a.get("skip_wrong_units_failing_anyway", 0)
    if swp == 0:
        c1 = (f"<b>Zero wrong retest skips</b>: every point the AI skipped would not have recovered on retest "
              f"(real data may produce wrong skips - tune the {spec.ai_skip_below:.0%} skip threshold and monitor)")
    elif a["ai_false_fail_units"] == 0:
        c1 = (f"<b>Wrong retest skips</b>: {swp:,} points that would have recovered were skipped, but all of them belong to "
              f"{swu:,} units that fail anyway on other points, so no yield was lost (on real data wrong skips can hit good units - tune the {spec.ai_skip_below:.0%} skip threshold and monitor)")
    else:
        c1 = (f"<b>Wrong retest skips</b>: {swp:,} points that would have recovered were skipped → {a['ai_false_fail_units']:,} good units became Fail (sent to analysis), "
              f"final yield −{yield_cost * 100:.2f} pp. They can be recovered by retest once analysis finds them good")
    esc = a.get("escapes_by_type", {})
    top = sorted(esc.items(), key=lambda x: -x[1])
    esc_txt = ", ".join(f"{TYPE_LABEL.get(k, k)} {v:,}" for k, v in top[:3])
    cost = [
        c1,
        f"<b>False alarms</b>: {a['flagged_false']:,} good units flagged for extra inspection "
        f"({a['flagged_false'] / max(a['n_flagged'], 1):.0%} of {a['n_flagged']:,} flagged)",
        f"<b>Remaining escapes</b>: {a['escapes']:,} of {a['hidden_shipped']:,} hidden faults are still missed by the AI ({esc_txt})",
    ]
    parts.append("<h3>✓ What AI improved</h3><ul>" + "".join(f"<li>{x}</li>" for x in good) + "</ul>")
    parts.append("<h3>— What AI does not improve</h3><ul>" + "".join(f"<li>{x}</li>" for x in same) + "</ul>")
    parts.append("<h3>△ Costs of using AI</h3><ul>" + "".join(f"<li>{x}</li>" for x in cost) + "</ul>")

    parts.append(f"<div class='chart'>{chart_compare_bars(b, a)}</div>")

    # Detail table
    parts.append("<h2>2. Metric-by-metric comparison</h2>")
    rows = [
        ["Final yield (Pass+Marginal)", pct(b["final_yield"]), pct(a["final_yield"]), pct(cf["final_yield"]),
         _chg(cf["final_yield"], a["final_yield"], pct_unit=True, lower_better=False),
         "No AI effect" + ("" if abs(yield_cost) < 1e-9 else " (drops by the wrong skips)")],
        ["FPY (first-pass yield)", pct(b["fpy"]), pct(a["fpy"]), pct(cf["fpy"]),
         _chg(cf["fpy"], a["fpy"], pct_unit=True, lower_better=False), "No AI effect"],
        ["Failed units", f"{b['n_fail']:,}", f"{a['n_fail']:,}", f"{cf['n_fail']:,}",
         _chg(cf["n_fail"], a["n_fail"]), "Same count; gain-shortfall units are failed right away without retest"],
        ["Points with Retest on first test", f"{b['first_retest_points']:,}", f"{a['first_retest_points']:,}", f"{a['first_retest_points']:,}",
         "—", "Property of the test process (not AI)"],
        ["Retests performed", f"{b['retests_performed']:,}", f"{a['retests_performed']:,}", f"{cf['retests_performed']:,}",
         _chg(cf["retests_performed"], a["retests_performed"]), "<b>AI improvement</b>"],
        [f"Retest time (assumed {sec:g} s/point)", hrs(b["retest_hours"]), hrs(a["retest_hours"]), hrs(cf["retest_hours"]),
         f"{a['retest_hours'] - cf['retest_hours']:+,.1f} h", "<b>AI improvement</b>"],
        ["Wrong retest skips → good units failed", "—", f"{a['ai_false_fail_units']:,}", "—", "—", "AI cost"],
        ["Hidden faults among spec-passing units", f"{b['hidden_shipped']:,}", f"{a['hidden_shipped']:,}", f"{cf['escapes']:,}", "—", "Batch property"],
        ["└ Caught by extra inspection of AI-flagged units", "—", f"{a['flagged_true']:,}", "—", "—", "<b>AI improvement</b>"],
        ["└ False alarms (good units inspected)", "—", f"{a['flagged_false']:,}", "—", "—", "AI cost"],
        ["Hidden faults shipped (escapes)", f"{b['escapes']:,}", f"{a['escapes']:,}", f"{cf['escapes']:,}",
         _chg(cf["escapes"], a["escapes"]), "<b>AI improvement</b>"],
        ["Escape rate (faulty share of shipped units)", f"{b['escape_rate']:.2%}", f"{a['escape_rate']:.2%}", f"{cf['escape_rate']:.2%}",
         f"{(a['escape_rate'] - cf['escape_rate']) * 100:+.2f} pp · better", "<b>AI improvement</b>"],
        ["Automatic fail-cause classification", "Not done (all to FA)", f"Accuracy {a['cause_ai_acc']:.1%}", f"With rules {a['cause_rule_acc']:.1%}",
         f"{(a['cause_ai_acc'] - a['cause_rule_acc']) * 100:+.1f} pp (vs rules)", "AI improvement (small vs rules)"],
        [f"EVM Cpk (worst beam, ≤{spec.evm_marginal}%)", f"{b['evm_cpk']:.3f}", f"{a['evm_cpk']:.3f}", "Same", "—", "No AI effect"],
        ["Power Cpk (worst beam)", f"{b['power_cpk']:.3f}", f"{a['power_cpk']:.3f}", "Same", "—", "No AI effect"],
    ]
    df = pd.DataFrame(rows, columns=["Metric", "Batch 1 · before AI", "Batch 2 · after AI", "Ref: batch 2 without AI",
                                     "AI effect (batch 2: AI − no AI)", "Verdict"])
    parts.append(table(df, raw_cols=("Verdict",)))
    parts.append("<div class='note'>Hidden fault = a unit that is faulty per the synthetic ground truth but passes spec. Escape = a hidden fault that was shipped "
                 "(after AI, flagged units are assumed to be screened by extra inspection). Retest time uses the assumed value in the config file; replace it with measured times.</div>")

    se = a.get("skip_eval")
    if se:
        parts.append("<h2>3. Retest-skip decisions in detail (batch 2)</h2>")
        t = pd.DataFrame([
            ["AI", f"{se['ai']['skip']:,}", f"{se['ai']['caught']:,}", f"{se['ai']['wrong']:,}", f"{se['ai']['saved']:,}"],
            ["Simple rule (reference)", f"{se['rule']['skip']:,}", f"{se['rule']['caught']:,}", f"{se['rule']['wrong']:,}", f"{se['rule']['saved']:,}"],
        ], columns=["Method", "Points skipped", "Correct (would not recover)", "Wrong (would have recovered)", "Retests saved"])
        parts.append(table(t))
        parts.append(f"<div class='note'>{se['n_unrecoverable']:,} of {se['n']:,} Retest points did not recover on retest. "
                     "A simple rule does almost as well here, because the gain-shortfall pattern is very clear in this synthetic data.</div>")

    parts.append("<h2>4. Interpretation and limits</h2><ul>"
                 "<li>AI is a tool to cut <b>test time (retests) and quality risk (escapes)</b> and to <b>start FA sooner</b>; it does not raise yield itself.</li>"
                 "<li>Hidden-fault screening, retest skipping and cause classification can all be done about as well by simple rules written by someone who knows the symptoms "
                 "(batch 2 report, section 8: e.g. a single 'EVM spread between beams' rule catches steering faults well but misses LO spurs, which look the same on every beam). "
                 "That is because the fault symptoms in synthetic data were designed in advance. "
                 "The AI advantage - catching patterns nobody anticipated with one model - must be re-validated with real measurements and real FA results.</li>"
                 "<li>'Hidden faults shipped' can only be counted with synthetic ground truth. In production, use field returns and reliability test results instead.</li>"
                 "</ul>")
    parts.append("</main></body></html>")
    return mark_long_tables("".join(parts))


# ---- Combined report (summary + comparison + batch 1 + batch 2) ---------------
COMBINED_CSS = """
html{scroll-behavior:smooth}
.topnav{position:sticky;top:0;z-index:10;background:rgba(255,255,255,.96);backdrop-filter:blur(6px);
border-bottom:1px solid var(--line);overflow-x:auto;white-space:nowrap}
.topnav .in{max-width:1080px;margin:0 auto;padding:8px 20px;display:flex;gap:6px}
.topnav a{font-size:13px;text-decoration:none;color:var(--text);padding:5px 11px;border-radius:14px;background:var(--soft)}
.topnav a.k-sum{background:#191919;color:#fff}.topnav a.k-cmp{background:#ece6fb}
.topnav a.k-before{background:#ececec}.topnav a.k-after{background:#dde9fb}
.part{margin-top:44px;scroll-margin-top:56px}
.banner{border-radius:12px;padding:18px 22px;margin:0 0 10px;color:#fff}
.banner .tag{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.04em;padding:2px 9px;border-radius:10px;
background:rgba(255,255,255,.22);margin-bottom:6px}
.banner h1{color:#fff;margin:0;font-size:22px}.banner p{margin:6px 0 0;font-size:13.5px;opacity:.92}
.b-sum{background:#191919}.b-cmp{background:#5b3fc4}.b-before{background:#6b6b6b}.b-after{background:#1f6fd1}
.part-before h2{border-top-color:#cfcfcf}.part-after h2{border-top-color:#b9d3f5}
.hero{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:16px 0}
.hcard{border-radius:12px;padding:16px 18px;background:#eef5ff;border:1px solid #cfe2fb}
.hcard .hl{font-size:13px;color:#1b4f99;font-weight:600}
.hcard .hv{font-size:30px;font-weight:750;color:#0f3f86;font-variant-numeric:tabular-nums;margin:4px 0}
.hcard .hs{font-size:12.5px;color:#3b5f8f}
.hcard .ba{font-size:13px;color:#191919;margin-top:6px;font-variant-numeric:tabular-nums}
.ba .old{color:#8a8a8a;text-decoration:line-through}
.neutral{background:#f4f4f2;border-color:#e2e2de}.neutral .hl,.neutral .hv,.neutral .hs{color:#444}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin:12px 0}
.fbox{border-radius:10px;padding:14px 16px;font-size:13.5px}
.fbox h3{margin:0 0 6px;font-size:14px}
.fbox.before{background:#f4f4f2}.fbox.after{background:#eef5ff}
.fbox ul{margin:0;padding-left:18px}
.limits{background:#fff7e6;border:1px solid #f6dfa6;border-radius:10px;padding:12px 16px;font-size:13px;margin:12px 0}
.toc{font-size:13.5px}.toc li{margin:3px 0}
@media print{
  .topnav{display:none}
  .part{margin-top:0;break-before:page}
  #summary{break-before:auto}
  .banner,.hcard,.fbox,.limits{break-inside:avoid}
}
"""


def _main_inner(html_text: str) -> str:
    """Take only the body (inside <main>) of a single report and drop its first h1, which the banner replaces."""
    i = html_text.find("<main>") + len("<main>")
    j = html_text.rfind("</main>")
    body = html_text[i:j]
    return re.sub(r"<h1>.*?</h1>", "", body, count=1, flags=re.S)


def build_combined(before: dict, after: dict, spec: Spec, comparison_html: str,
                   before_html: str, after_html: str) -> str:
    b, a, cf = before, after, after["cf"]
    sec = spec.retest_point_seconds
    saved = cf["retests_performed"] - a["retests_performed"]
    esc_cut = cf["escapes"] - a["escapes"]
    hours = saved * sec / 3600

    def card(label, value, sub, old, new, neutral=False):
        return (f"<div class='hcard{' neutral' if neutral else ''}'><div class='hl'>{label}</div>"
                f"<div class='hv'>{value}</div><div class='hs'>{sub}</div>"
                f"<div class='ba'><span class='old'>{old}</span> → <b>{new}</b></div></div>")

    p = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
         f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>RF ProdTest AI — Before/after AI combined report</title><style>{CSS}{COMBINED_CSS}</style></head><body>"]
    p.append("<nav class='topnav'><div class='in'>"
             "<a class='k-sum' href='#summary'>AI impact summary</a>"
             "<a class='k-cmp' href='#compare'>① Before/after</a>"
             "<a class='k-before' href='#before'>② Batch 1 · before AI</a>"
             "<a class='k-after' href='#after'>③ Batch 2 · after AI</a></div></nav><main>")

    # ---- Summary ----
    p.append("<section id='summary' class='part' style='margin-top:20px'>")
    p.append("<div class='banner b-sum'><span class='tag'>SUMMARY</span>"
             "<h1>Before/after AI combined report - phased-array transmit module, 50,000 production units × 2 (synthetic scenario)</h1>"
             f"<p>Batch 1 (before AI) {b['period']} · {b['n_units']:,} units &nbsp;|&nbsp; Batch 2 (after AI) {a['period']} · {a['n_units']:,} units "
             f"&nbsp;|&nbsp; Generated {datetime.now():%Y-%m-%d %H:%M}</p></div>")
    p.append("<h2 style='border-top:0;margin-top:18px'>What changed with AI</h2>")
    p.append("<div class='note'>Values compare the same batch 2 'processed without AI' and 'processed with AI' (pure AI effect, excluding batch-to-batch differences).</div>")
    p.append("<div class='hero'>")
    p.append(card("Retests", f"−{saved / max(cf['retests_performed'], 1):.0%}",
                  f"{saved:,} retests saved · about {hours:,.0f} h (assumed {sec:g} s/point)",
                  f"{cf['retests_performed']:,}", f"{a['retests_performed']:,}"))
    p.append(card("Hidden faults shipped", f"−{esc_cut / max(cf['escapes'], 1):.0%}",
                  f"{a['flagged_true']:,} abnormal units that passed spec caught before shipping",
                  f"{cf['escapes']:,} units ({cf['escape_rate']:.2%})", f"{a['escapes']:,} units ({a['escape_rate']:.2%})"))
    p.append(card("Fail-cause identification", f"{a['cause_ai_acc']:.1%}",
                  f"Accuracy of automatic cause classification for {a['n_fail']:,} failed units → FA priority set immediately",
                  "Manual FA for all", "Automatic"))
    p.append(card("Impact on yield", "±0", "AI does not change the pass/fail limits, so yield, FPY and Cpk stay the same",
                  f"{cf['final_yield']:.2%}", f"{a['final_yield']:.2%}", neutral=True))
    p.append("</div>")

    p.append("<div class='flow'>"
             "<div class='fbox before'><h3>Before AI (batch 1)</h3><ul>"
             "<li>After the spec check, <b>every Retest is retested</b> (up to 2 times)</li>"
             "<li>Units that pass spec ship as is - <b>no hidden-fault screening</b></li>"
             "<li>For failed units only the fail reason (spec item) is known; <b>the cause needs FA on every unit</b></li></ul></div>"
             "<div class='fbox after'><h3>After AI (batch 2)</h3><ul>"
             f"<li>From the first test alone, <b>Retests unlikely to recover are not retested</b> → straight to analysis ({a.get('skip_wrong_points', 0):,} wrong skips, {a['ai_false_fail_units']:,} units of yield lost)</li>"
             f"<li><b>{a['n_flagged']:,} abnormal units flagged</b> among spec-passing units → extra inspection catches {a['flagged_true']:,} hidden faults</li>"
             f"<li><b>Automatic cause classification</b> of failed units (accuracy {a['cause_ai_acc']:.1%}) → FA starts sooner</li></ul></div></div>")

    p.append("<div class='limits'><b>Keep in mind</b> - "
             f"{a['flagged_false']:,} of the {a['n_flagged']:,} flagged units are good (false alarms, extra inspection cost), and {a['escapes']:,} hidden faults were still missed by the AI. "
             "The synthetic fault symptoms were designed in advance, so simple rules perform similarly; re-validate with real measurements and real FA results.</div>")
    p.append("<h3>How this report is organized</h3><ol class='toc'>"
             "<li><a href='#compare'>Before/after comparison</a> - conclusions (improved · not improved · AI costs), metric table, retest-skip details</li>"
             "<li><a href='#before'>Batch 1 · before AI</a> - rule-based results, validation of the AI models trained on this batch</li>"
             "<li><a href='#after'>Batch 2 · after AI</a> - results with AI, AI vs simple rules scoring</li></ol>")
    p.append("</section>")

    parts = [
        ("compare", "b-cmp", "part-cmp", "PART ① · BEFORE/AFTER", "Before vs after AI - metric by metric",
         "Batch 1 (rules only) · batch 2 (rules + AI) · batch 2 processed without AI, side by side", comparison_html),
        ("before", "b-before", "part-before", "PART ② · BATCH 1 · BEFORE AI", "50,000 units processed with rules only",
         f"{b['period']} · final yield {b['final_yield']:.2%} · FPY {b['fpy']:.2%} · {b['retests_performed']:,} retests · AI trained on this batch",
         before_html),
        ("after", "b-after", "part-after", "PART ③ · BATCH 2 · AFTER AI", "50,000 units processed with rules + 3 AI models",
         f"{a['period']} · final yield {a['final_yield']:.2%} · FPY {a['fpy']:.2%} · {a['retests_performed']:,} retests · {a['ai_skipped_points']:,} retests skipped by AI",
         after_html),
    ]
    for pid, bcls, pcls, tag, title, sub, src in parts:
        p.append(f"<section id='{pid}' class='part {pcls}'>"
                 f"<div class='banner {bcls}'><span class='tag'>{tag}</span><h1>{html.escape(title)}</h1>"
                 f"<p>{html.escape(sub)}</p></div>{_main_inner(src)}</section>")
    p.append("</main></body></html>")
    return mark_long_tables("".join(p))
