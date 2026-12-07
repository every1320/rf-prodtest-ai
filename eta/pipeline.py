"""Training and judgement pipeline.

Two processing modes
  rule : before AI - rule-based judgement, every Retest is retested, no cause classification or hidden-fault screening
  ai   : after AI  - the same rules plus 3 AI models
         - Retest recovery prediction: points unlikely to recover skip the retest and go to analysis
         - abnormal units among spec-passing units are flagged for extra inspection
         - automatic cause classification of failed units for FA priority
"""
from __future__ import annotations

import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import Spec
from .features import reference_medians, retest_point_features, unit_features
from .judge import (
    apply_ai_retest_skip,
    cpk_table,
    judge_units,
    kpis,
    retest_summary,
    run_judgement,
    station_retest,
    station_retest_weekly,
    station_weekly_unit_counts,
    weekly_alerts,
)
from .models import AnomalyModel, compare_anomaly, compare_retest, rule_cause, rule_retest_skip, train_all
from . import report as R_

CAUSE_LABEL = {
    "none": "No known pattern",
    "scan_degraded": "Scan-axis EVM degraded",
    "lo_spur": "LO spur (high-LO channels)",
    "bias_high": "Bias high (power up)",
    "bias_low": "Bias low (power down)",
    "scan_gain_short": "Gain shortfall when steered (upper RF)",
    "scan_imbalance_mild": "Scan-axis mild degradation (latent)",
}


def _driver_label(name: str) -> str:
    fixed = {
        "evm_scan_minus_bore": "EVM worse when steered", "evm_axis_absdiff": "EVM difference between steering axes",
        "pwr_beam_spread": "power spread between beams", "evm_res_hiLO_minus_ref": "EVM rise at high LO",
        "evm_res_wide_minus_narrow": "EVM worse at wide bandwidth", "evm_res_edge_minus_ctr": "EVM worse at band edge",
        "evm_res_std": "EVM spread",
    }
    if name in fixed:
        return fixed[name]
    for pre, lab in [("evm_res_", "EVM level"), ("pwr_res_", "power level")]:
        if name.startswith(pre):
            return f"{name[len(pre):]} {lab}"
    return name


REASON_LABEL = {
    "EVM_FAIL": "EVM > limit", "POWER_HIGH": "Power above limit", "POWER_LOW": "Power below limit",
    "EIRP_UNREACHABLE": "EIRP not reached (retests used up)", "RETEST_SKIPPED_AI": "EIRP not reached (retest skipped by AI)",
}


def _reason_labels(s: str) -> str:
    return ", ".join(REASON_LABEL.get(x, x) for x in s.split(",") if x)


def _conf(c: float) -> str:
    return "≥99%" if c >= 0.99 else f"{c:.0%}"


def _station_rates(points) -> dict:
    st = (points["first_status"] == "Retest").groupby(points["station"].astype(str).to_numpy()).mean()
    return st.to_dict()


# ---------------------------------------------------------------------------
def process(meas: pd.DataFrame, spec: Spec, bundle: dict | None = None) -> dict:
    """Process a batch. Without a bundle: rules only (rule); with one: rules + AI (ai)."""
    points, units = run_judgement(meas, spec)
    del meas
    gc.collect()
    R = {"mode": "ai" if bundle else "rule"}
    # Result without AI (counterfactual on the same batch)
    R["rule_units"] = units[["serial", "grade", "first_pass"]].copy()
    R["rule_kp"] = kpis(units, points, spec)
    R["rule_retest"] = retest_summary(points)
    had_retests = bool((points["retests_done"] > 0).any())

    if bundle:
        rm = bundle["retest"]
        rt = retest_point_features(points, spec, _station_rates(points))
        rp = np.full(len(points), np.nan, dtype=np.float32)
        rskip = np.zeros(len(points), bool)
        if len(rt):
            rp[rt.index.to_numpy()] = rm.predict_proba(rt)
            rskip[rt.index.to_numpy()] = rule_retest_skip(rt)
        points["retest_prob"] = rp
        skip = rp < rm.skip_below  # NaN -> False
        if had_retests:
            # When real retest outcomes exist: score the AI and rule skip decisions (correct = did not recover on retest)
            orig_rec = points["retest_recovered"].to_numpy().copy()
            R["orig_recovered"] = orig_rec
            decided = ~np.isnan(orig_rec)
            unrec = decided & (orig_rec == 0)
            R["skip_eval"] = compare_retest(unrec[decided], points["retests_done"].to_numpy(int)[decided],
                                            skip[decided], rskip[decided])
        apply_ai_retest_skip(points, skip, spec)
        units = judge_units(points, spec)
        feats = unit_features(points, units, spec, bundle["ref"])
        u = units.set_index("serial")
        f = feats.reindex(u.index)
        am: AnomalyModel = bundle["anomaly"]
        score = am.score(f)
        u["anomaly_score"] = score
        u["anomaly_flag"] = (score > am.threshold) & u["grade"].isin(["Pass", "Marginal"]).to_numpy()
        cause, conf = bundle["fault"].predict(f)
        u["pred_cause"], u["pred_conf"] = cause, conf
        u["pred_cause_label"] = u["pred_cause"].map(CAUSE_LABEL)
        drivers = am.top_drivers(f, k=2)
        u["anomaly_drivers"] = [", ".join(_driver_label(x.strip()) for x in d.split(",")) for d in drivers]
        R["feats"] = f
        R["anomaly_threshold"] = am.threshold
    else:
        u = units.set_index("serial")
        R["feats"] = None
    u["rule_cause"] = rule_cause(u.reset_index(), spec.steered)

    kp = kpis(u.reset_index(), points, spec)
    kp["n_flagged"] = int(u["anomaly_flag"].sum()) if bundle else 0
    weekly = station_retest_weekly(points)
    R.update(points=points, units=u, kp=kp, retest=retest_summary(points), station=station_retest(points, spec),
             weekly=weekly, cpk=cpk_table(points, spec),
             alerts=weekly_alerts(weekly, kp["point_retest_rate"], spec, station_weekly_unit_counts(points)))
    return R


def summarize(R: dict, spec: Spec, label: str, truth: pd.DataFrame | None = None) -> dict:
    """Batch summary for the comparison report."""
    u, kp, rs, cpk = R["units"], R["kp"], R["retest"], R["cpk"]
    dcat = pd.Index(R["points"]["test_date"].cat.categories).astype(str)
    used = np.unique(R["points"]["test_date"].cat.codes.to_numpy())
    st = R["station"]
    s = dict(
        label=label, mode=R["mode"], period=f"{dcat[used].min()} ~ {dcat[used].max()}",
        n_units=kp["n_units"], final_yield=kp["final_yield"], fpy=kp["fpy"],
        n_pass=kp["n_pass"], n_marginal=kp["n_marginal"], n_fail=kp["n_fail"], n_pending=kp["n_retest_pending"],
        first_retest_points=rs["first_retest_points"], retests_performed=rs["retests_performed"],
        retests_saved=rs["retests_saved"], ai_skipped_points=rs["ai_skipped_points"],
        retest_hours=rs["retests_performed"] * spec.retest_point_seconds / 3600,
        evm_cpk=float(cpk["evm_cpk"].min()), power_cpk=float(cpk["power_cpk"].min()),
        alerts=list(R["alerts"]) + [f"{x} (whole period)" for x in st.loc[st["alert"], "station"]],
        skip_eval=R.get("skip_eval"),
    )
    ai = R["mode"] == "ai"
    if ai:
        rk = R["rule_kp"]
        s["cf"] = dict(final_yield=rk["final_yield"], fpy=rk["fpy"], n_fail=rk["n_fail"],
                       n_pass=rk["n_pass"], n_marginal=rk["n_marginal"],
                       retests_performed=R["rule_retest"]["retests_performed"],
                       retest_hours=R["rule_retest"]["retests_performed"] * spec.retest_point_seconds / 3600)
    if truth is not None:
        t = truth.assign(serial=truth["serial"].astype(str)).set_index("serial")
        lab = t["fault_type"].reindex(u.index).to_numpy()
        hidden = lab != "none"
        passed = u["grade"].isin(["Pass", "Marginal"]).to_numpy()
        fail = (u["grade"] == "Fail").to_numpy()
        flag = u["anomaly_flag"].to_numpy() if ai else np.zeros(len(u), bool)
        s.update(
            n_faulty=int(hidden.sum()), fail_with_fault=int((fail & hidden).sum()),
            fail_without_fault=int((fail & ~hidden).sum()),
            hidden_shipped=int((hidden & passed).sum()), n_flagged=int(flag.sum()),
            flagged_true=int((hidden & passed & flag).sum()), flagged_false=int((~hidden & passed & flag).sum()),
            escapes=int((hidden & passed & ~flag).sum()),
            n_shipped=int((passed & ~flag).sum()),
            cause_rule_acc=float((u["rule_cause"].to_numpy()[fail] == lab[fail]).mean()) if fail.any() else float("nan"),
        )
        s["escape_rate"] = s["escapes"] / max(s["n_shipped"], 1)
        s["escapes_by_type"] = pd.Series(lab[hidden & passed & ~flag]).value_counts().to_dict()
        if ai:
            s["cause_ai_acc"] = float((u["pred_cause"].to_numpy()[fail] == lab[fail]).mean()) if fail.any() else float("nan")
            ru = R["rule_units"].set_index("serial").reindex(u.index)
            rpass = ru["grade"].isin(["Pass", "Marginal"]).to_numpy()
            ff = fail & rpass
            s["ai_false_fail_units"] = int((ff & ~hidden).sum())   # good units that would have passed with a retest
            s["ai_extra_fail_faulty"] = int((ff & hidden).sum())   # would have passed with a retest, but actually faulty
            s["cf"]["escapes"] = int((hidden & rpass).sum())
            s["cf"]["n_shipped"] = int(rpass.sum())
            s["cf"]["escape_rate"] = s["cf"]["escapes"] / max(s["cf"]["n_shipped"], 1)
            # what became of the units that own wrongly skipped points (to interpret the yield impact)
            if "skip_eval" in R:
                pts = R["points"]
                wrong = pts["ai_skipped"].to_numpy() & (pts["retests_saved"].to_numpy() > 0)
                rec_orig = R.get("orig_recovered")
                if rec_orig is not None:
                    wrong &= rec_orig == 1
                    wu = pd.Series(pts["serial"].astype(str).to_numpy()[wrong]).unique()
                    s["skip_wrong_points"] = int(wrong.sum())
                    s["skip_wrong_units"] = int(len(wu))
                    s["skip_wrong_units_failing_anyway"] = int(
                        (ru["grade"].reindex(wu) == "Fail").sum())
            s["cf"]["fail_with_fault"] = int(((ru["grade"] == "Fail").to_numpy() & hidden).sum())
    return s


# ---------------------------------------------------------------------------
def train(meas: pd.DataFrame, truth: pd.DataFrame, spec: Spec, model_dir: Path, out_dir: Path,
          label: str = "Batch 1 — before AI"):
    R = process(meas, spec, None)
    del meas
    points, u = R["points"], R["units"]
    units = u.reset_index()
    ref = reference_medians(points, units, spec)
    feats = unit_features(points, units, spec, ref)
    rt = retest_point_features(points, spec, _station_rates(points))
    am, fc, rm, metrics = train_all(units, feats, truth, rt, flag_pct=spec.anomaly_flag_pct,
                                    skip_below=spec.ai_skip_below, steered=spec.steered)
    summary = summarize(R, spec, label, truth)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(ref=ref, anomaly=am, fault=fc, retest=rm, metrics=metrics, before=summary),
                model_dir / "bundle.joblib")
    html_ = render_batch(R, spec, f"RF ProdTest AI — {label}",
                         "Rules only (every Retest is retested; no cause classification or hidden-fault screening). "
                         "The AI models were trained on this batch and its FA results (synthetic ground truth); validation is in section 8.",
                         model_metrics=metrics)
    _write_outputs(R, out_dir, html_)
    return R, metrics, summary


def judge(meas: pd.DataFrame, spec: Spec, model_dir: Path, out_dir: Path, mode: str = "ai",
          truth: pd.DataFrame | None = None, label: str = "Batch 2 — after AI",
          comparison_path: Path | None = None, combined_path: Path | None = None,
          before_report: Path | None = None):
    bundle = joblib.load(model_dir / "bundle.joblib")
    R = process(meas, spec, bundle if mode == "ai" else None)
    del meas
    note = ("Rules + 3 AI models: Retests unlikely to recover are not retested, abnormal spec-passing units are flagged, "
            "fail causes are classified automatically." if mode == "ai" else "Rules only.")
    eval_metrics = None
    if truth is not None and mode == "ai":
        eval_metrics = _evaluate(R, truth)
    html_ = render_batch(R, spec, f"RF ProdTest AI — {label}", note, eval_metrics=eval_metrics)
    _write_outputs(R, out_dir, html_)
    summary = summarize(R, spec, label, truth)
    if comparison_path is not None and "before" in bundle and truth is not None:
        comp = R_.build_comparison(bundle["before"], summary, spec)
        comparison_path.write_text(comp, encoding="utf-8")
        if combined_path is not None and before_report is not None and Path(before_report).exists():
            combined_path.write_text(
                R_.build_combined(bundle["before"], summary, spec, comp,
                                  Path(before_report).read_text(encoding="utf-8"), html_),
                encoding="utf-8")
    return R, summary


def _write_outputs(R: dict, out_dir: Path, html_: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.html").write_text(html_, encoding="utf-8")
    keep = ["serial", "lot", "test_date", "station", "plan", "bw_mhz", "ch", "rf_mhz", "lo_mhz", "beam",
            "eirp_dbm", "vsupply_v", "current_a", "power_w", "evm_pct", "first_status", "n_attempts",
            "final_status", "final_reason"] + (["retest_prob", "ai_skipped"] if R["mode"] == "ai" else [])
    R["points"][keep].to_parquet(out_dir / "points_result.parquet", index=False)
    u = R["units"].reset_index().drop(columns=["ucode"])
    u.to_csv(out_dir / "units_result.csv", index=False, encoding="utf-8-sig")
    pend = R["points"]["final_status"] == "Retest"
    if pend.any():
        _retest_table(R, pend.to_numpy()).to_csv(out_dir / "retest_todo.csv", index=False, encoding="utf-8-sig")


def _retest_table(R, mask) -> pd.DataFrame:
    p = R["points"].loc[mask]
    t = pd.DataFrame({
        "Serial": p["serial"].astype(str).to_numpy(), "Station": p["station"].astype(str).to_numpy(),
        "Channel": (p["plan"].astype(str) + "MHz CH" + p["ch"].astype(str)
               + " (RF " + p["rf_mhz"].astype(int).astype(str) + ")").to_numpy(),
        "Beam": p["beam"].astype(str).to_numpy(), "EIRP (dBm)": p["eirp_dbm"].astype(float).round(2).to_numpy(),
        "Reason": p["final_reason"].astype(str).to_numpy(),
    })
    if "retest_prob" in p:
        t["Recovery prob."] = p["retest_prob"].to_numpy()
    return t


def _evaluate(R: dict, truth: pd.DataFrame) -> dict:
    """Synthetic data only: compare AI and simple rules against ground-truth labels and actual retest outcomes."""
    u, f = R["units"], R["feats"]
    t = truth.assign(serial=truth["serial"].astype(str)).set_index("serial")
    lab = t["fault_type"].reindex(u.index).to_numpy()
    passed = u["grade"].isin(["Pass", "Marginal"]).to_numpy()
    fail = (u["grade"] == "Fail").to_numpy()
    out = {
        "anomaly": compare_anomaly(lab[passed] != "none", u["anomaly_flag"].to_numpy()[passed],
                                   u["worst_evm_pct"].to_numpy(float)[passed],
                                   f["evm_beam_spread"].to_numpy(float)[passed], labels=lab[passed]),
        "cause": {
            "n_fail": int(fail.sum()),
            "ai_acc": float((u["pred_cause"].to_numpy()[fail] == lab[fail]).mean()) if fail.any() else float("nan"),
            "rule_acc": float((u["rule_cause"].to_numpy()[fail] == lab[fail]).mean()) if fail.any() else float("nan"),
        },
    }
    if R.get("skip_eval"):
        out["retest"] = R["skip_eval"]
    return out


# ---------------------------------------------------------------------------
def render_batch(R: dict, spec: Spec, title: str, note: str, model_metrics=None, eval_metrics=None) -> str:
    u, points, ai = R["units"], R["points"], R["mode"] == "ai"

    fails = u[u["grade"] == "Fail"].sort_values("n_fail", ascending=False)
    cols = {
        "Serial": fails.index, "Lot": fails["lot"].to_numpy(), "Station": fails["station"].to_numpy(),
        "Result": [R_.badge("Fail")] * len(fails), "Fail points": fails["n_fail"].to_numpy(),
        "Fail reasons": [_reason_labels(s) for s in fails["fail_reasons"]],
        "Max EVM (%)": fails["worst_evm_pct"].round(3).to_numpy(),
        "Power range (W)": [f"{a:.2f}–{b:.2f}" for a, b in zip(fails["min_power_w"], fails["max_power_w"])],
    }
    if ai:
        cols["AI-estimated cause"] = fails["pred_cause_label"].to_numpy()
        cols["Confidence"] = [_conf(c) for c in fails["pred_conf"]]
    fail_tbl = pd.DataFrame(cols)

    if len(fails):
        if ai:
            summary = fail_tbl["AI-estimated cause"].value_counts().rename_axis("Item").reset_index(name="Units")
        else:
            # Before AI: the cause is unknown; only the fail reason (spec item) is known
            reasons = pd.Series([x for s in fails["fail_reasons"] for x in s.split(",") if x])
            summary = reasons.map(REASON_LABEL).value_counts().rename_axis("Item").reset_index(name="Units")
    else:
        summary = None

    anomaly_tbl = None
    if ai:
        an = u[u["anomaly_flag"]].sort_values("anomaly_score", ascending=False)
        anomaly_tbl = pd.DataFrame({
            "Serial": an.index, "Station": an["station"].to_numpy(),
            "Result": [R_.badge(g) for g in an["grade"]], "Anomaly score": an["anomaly_score"].to_numpy(),
            "Main deviations": an["anomaly_drivers"].to_numpy(), "AI-estimated cause": an["pred_cause_label"].to_numpy(),
            "Confidence": [_conf(c) for c in an["pred_conf"]],
        }).head(40)

    pend = (points["final_status"] == "Retest").to_numpy()
    retest_tbl = _retest_table(R, pend) if pend.any() else None

    passed = u["grade"].isin(["Pass", "Marginal"]).to_numpy()
    if ai:
        spur = set(u.index[u["pred_cause"] == "lo_spur"])
        spur_label = "Units AI-classified as LO spur"
    else:
        spur = set(u.index[u["rule_cause"] == "lo_spur"])
        spur_label = "Units failing only at high-LO channels"
    charts = {
        "weekly_yield": R_.chart_weekly_yield(u),
        "lo_evm": R_.chart_lo_evm(points, spur, spec, label=spur_label),
        "pareto": R_.chart_fail_pareto(summary, ai) if summary is not None else None,
        "anomaly": (R_.chart_anomaly_scatter(R["feats"]["evm_beam_spread"].to_numpy(float)[passed],
                                             u["anomaly_score"].to_numpy()[passed],
                                             u["anomaly_flag"].to_numpy()[passed], R["anomaly_threshold"])
                    if ai else None),
    }
    return R_.build_report(
        title=title, spec=spec, mode=R["mode"], points=points, kp=R["kp"], retest=R["retest"],
        station_tbl=R["station"], weekly=R["weekly"], alerts=R["alerts"], cpk=R["cpk"],
        fail_tbl=fail_tbl.head(50), fail_summary=summary, n_fail_total=len(fail_tbl),
        anomaly_tbl=anomaly_tbl, retest_tbl=retest_tbl, model_metrics=model_metrics,
        eval_metrics=eval_metrics, source_note=note, charts=charts)
