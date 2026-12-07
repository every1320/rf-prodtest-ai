"""Rule-based judgement engine.

Pass/fail is fully determined by the spec, so it is done with rules, not AI (traceable and auditable).

Per-attempt point judgement
  Retest   : EIRP outside target +/- tolerance, or missing values -> measurement invalid
  Fail     : power outside its window, or EVM > marginal limit
  Marginal : pass limit < EVM <= marginal limit
  Pass     : EVM <= pass limit and power inside its window

Final point judgement (last attempt for the same channel and beam state)
  - last attempt is Retest and retests are used up   -> Fail (EIRP_UNREACHABLE)
  - last attempt is Retest and retests remain        -> Retest (waiting for retest)

Unit judgement = worst result over all points (channel x beam). Priority Fail > Retest > Marginal > Pass

Memory: to handle 50k units (~4.5M rows), points are grouped by integer keys instead of strings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Spec
from .freq_plan import beam_index, build_combos, combo_index, n_slots, slot_meta, validate_config

STATUS = ["Pass", "Marginal", "Retest", "Fail", "ConfigError"]
RANK = {"Pass": 0, "Marginal": 1, "Retest": 2, "Fail": 3}
# Final fail reasons without a valid measurement (excluded from distributions and Cpk)
NO_VALID_VALUE = ["EIRP_UNREACHABLE", "RETEST_SKIPPED_AI"]


def valid_final_mask(points: pd.DataFrame) -> np.ndarray:
    """Whether the final value was measured at a valid EIRP (for distributions, Cpk, heatmaps)."""
    return (points["final_status"].isin(["Pass", "Marginal", "Fail"])
            & ~points["final_reason"].isin(NO_VALID_VALUE)).to_numpy()
INV_RANK = {v: k for k, v in RANK.items()}


def _cat(s: pd.Series) -> pd.Series:
    return s if isinstance(s.dtype, pd.CategoricalDtype) else s.astype(str).astype("category")


def judge_points(meas: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Per-attempt (row) judgement. Adds columns to the input DataFrame in place (no copy)."""
    df = meas
    for col in ["serial", "lot", "test_date", "station", "plan", "beam"]:
        if col in df:
            df[col] = _cat(df[col])
    cidx = combo_index(df, spec)
    df["combo_idx"] = cidx.astype(np.int16)
    bidx = beam_index(df, spec)
    df["beam_idx"] = bidx.astype(np.int8)
    cfg = validate_config(df, spec, cidx, bidx)
    df["config_error"] = pd.Categorical(cfg)

    # Round to measurement resolution before comparing so float32 storage (e.g. 28.7 -> 28.70000076) is not misjudged at a limit
    eirp = np.round(df["eirp_dbm"].to_numpy(float), 4)
    pw = np.round(df["power_w"].to_numpy(float), 4)
    evm = np.round(df["evm_pct"].to_numpy(float), 4)
    missing = np.isnan(eirp) | np.isnan(pw) | np.isnan(evm)
    e_lo, e_hi = eirp < spec.eirp_lo, eirp > spec.eirp_hi
    p_lo, p_hi = pw < spec.power_min, pw > spec.power_max
    e_fail, e_marg = evm > spec.evm_marginal, evm > spec.evm_pass
    retest = missing | e_lo | e_hi

    code = np.select([retest, p_lo | p_hi | e_fail, e_marg], [2, 3, 1], default=0)
    code[cfg != ""] = 4
    df["status"] = pd.Categorical.from_codes(code.astype(np.int8), categories=STATUS)

    reason = np.full(len(df), "", dtype=object)

    def add(mask, label):
        m = mask & (code != 4)
        reason[m] = np.where(reason[m] == "", label, reason[m] + "|" + label)

    add(missing, "MISSING")
    add(~missing & e_lo, "EIRP_LOW")
    add(~missing & e_hi, "EIRP_HIGH")
    add(~retest & p_lo, "POWER_LOW")
    add(~retest & p_hi, "POWER_HIGH")
    add(~retest & e_fail, "EVM_FAIL")
    add(~retest & ~e_fail & e_marg & ~(p_lo | p_hi), "EVM_MARGINAL")
    df["reason"] = pd.Categorical(reason)
    return df


def resolve_points(judged: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Final judgement per channel and beam state (Retest flow resolved). 1 row = 1 point."""
    keep = (judged["status"] != "ConfigError").to_numpy()
    d = judged.loc[keep]
    C, P = len(build_combos(spec)), len(spec.beams)
    ucode = d["serial"].cat.codes.to_numpy(np.int64)
    slot = d["combo_idx"].to_numpy(np.int64) * P + d["beam_idx"].to_numpy(np.int64)
    pid = ucode * (C * P) + slot
    order = np.lexsort((d["attempt"].to_numpy(), pid))
    pid = pid[order]
    brk = np.r_[True, pid[1:] != pid[:-1]]
    first_i = order[brk]
    last_i = order[np.r_[brk[1:], True]]
    n_att = np.flatnonzero(np.r_[brk[1:], True]) - np.flatnonzero(brk) + 1

    cols = [c for c in d.columns if c not in ("config_error", "attempt")]
    out = d.iloc[last_i][cols].reset_index(drop=True)
    first = d.iloc[first_i]
    out["first_status"] = first["status"].to_numpy()
    out["first_eirp_dbm"] = first["eirp_dbm"].to_numpy()
    out["first_evm_pct"] = first["evm_pct"].to_numpy()
    out["first_power_w"] = first["power_w"].to_numpy()
    out["first_vsupply_v"] = first["vsupply_v"].to_numpy()
    out["first_current_a"] = first["current_a"].to_numpy()
    out["ucode"] = ucode[last_i]
    out["slot"] = slot[last_i].astype(np.int16)
    out["n_attempts"] = n_att.astype(np.int8)
    out["retests_done"] = (n_att - 1).astype(np.int8)

    st = out["status"].astype(str).to_numpy(dtype=object)
    rs = out["reason"].astype(str).to_numpy(dtype=object)
    exhausted = (st == "Retest") & (out["retests_done"].to_numpy() >= spec.max_retests)
    st[exhausted] = "Fail"
    rs[exhausted] = "EIRP_UNREACHABLE"
    out["final_status"] = pd.Categorical(st, categories=STATUS[:4])
    out["final_reason"] = pd.Categorical(rs)
    out["status"] = out["status"].cat.remove_unused_categories()
    # 1/0 only where the retest outcome is settled; NaN if still waiting or never Retest
    first_rt = out["first_status"].to_numpy() == "Retest"
    done = st != "Retest"
    rec = np.where(~exhausted, 1.0, 0.0)
    out["retest_recovered"] = np.where(first_rt & done, rec, np.nan).astype(np.float32)
    return out


def judge_units(points: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Unit-level judgement."""
    p = points
    rank = p["final_status"].astype(str).map(RANK).to_numpy()
    frank = p["first_status"].astype(str).map(RANK).to_numpy()
    u = p["ucode"].to_numpy()
    n = u.max() + 1

    def bc(w):
        return np.bincount(u, weights=w, minlength=n)

    present = bc(np.ones(len(u))) > 0
    worst = np.full(n, -1)
    np.maximum.at(worst, u, rank)
    fworst = np.full(n, -1)
    np.maximum.at(fworst, u, frank)
    first_row = np.unique(u, return_index=True)[1]

    def first_of(col):
        v = p[col].to_numpy()[first_row]
        return v

    evm = p["evm_pct"].to_numpy(float)
    pw = p["power_w"].to_numpy(float)
    mx_e = np.full(n, -np.inf)
    np.fmax.at(mx_e, u, evm)  # ignore NaN (missing values)
    mx_p = np.full(n, -np.inf)
    np.fmax.at(mx_p, u, pw)
    mn_p = np.full(n, np.inf)
    np.fmin.at(mn_p, u, pw)

    ids = np.flatnonzero(present)
    # Missing points (dropped / config errors) -> cannot judge -> Retest (incomplete) unless already Fail
    n_pts = bc(np.ones(len(u)))
    incomplete = n_pts < n_slots(spec)
    worst = np.where(incomplete & (worst < RANK["Fail"]), RANK["Retest"], worst)
    fworst = np.where(incomplete & (fworst < RANK["Fail"]), RANK["Retest"], fworst)
    units = pd.DataFrame({
        "serial": p["serial"].cat.categories[ids].astype(str),
        "lot": first_of("lot").astype(str),
        "test_date": first_of("test_date").astype(str),
        "station": first_of("station").astype(str),
        "n_points": bc(np.ones(len(u)))[ids].astype(int),
        "n_pass": bc(rank == 0)[ids].astype(int),
        "n_marginal": bc(rank == 1)[ids].astype(int),
        "n_fail": bc(rank == 3)[ids].astype(int),
        "n_retest_pending": bc(rank == 2)[ids].astype(int),
        "n_retest_points": bc(frank == 2)[ids].astype(int),
        "worst_evm_pct": mx_e[ids],
        "max_power_w": mx_p[ids],
        "min_power_w": mn_p[ids],
        "grade": [INV_RANK[r] for r in worst[ids]],
        "first_pass": fworst[ids] <= RANK["Marginal"],
        "incomplete": incomplete[ids],
        "ucode": ids,
    })
    units["bin"] = units["grade"].map(lambda s: spec.bins.get(s, "R"))

    # Fail reasons and failing-point traits (used by the rule-based cause estimate)
    fm = rank == 3
    lo_pos = slot_meta(spec)["lo_pos"].to_numpy()
    fp = pd.DataFrame({"u": u[fm], "beam": p["beam"].astype(str).to_numpy()[fm],
                       "lo": lo_pos[p["slot"].to_numpy()[fm]],
                       "r": p["final_reason"].astype(str).to_numpy()[fm]})
    if len(fp):
        g = fp.groupby("u")
        reasons = g["r"].apply(lambda s: ",".join(sorted({c for x in s for c in x.split("|") if c} - {"EVM_MARGINAL"})))
        units["fail_reasons"] = units["ucode"].map(reasons).fillna("")
        units["fail_beams"] = units["ucode"].map(g["beam"].agg(lambda s: ",".join(sorted(set(s))))).fillna("")
        units["fail_min_lo_pos"] = units["ucode"].map(g["lo"].min())
    else:
        units["fail_reasons"], units["fail_beams"], units["fail_min_lo_pos"] = "", "", np.nan
    return units


def kpis(units: pd.DataFrame, points: pd.DataFrame, spec: Spec) -> dict:
    n = len(units)
    gc = units["grade"].value_counts()
    rec = points["retest_recovered"].dropna()
    return {
        "n_units": n,
        "n_points": int(len(points)),
        "fpy": float(units["first_pass"].mean()),
        "final_yield": float(units["grade"].isin(["Pass", "Marginal"]).mean()),
        "n_pass": int(gc.get("Pass", 0)),
        "n_marginal": int(gc.get("Marginal", 0)),
        "n_fail": int(gc.get("Fail", 0)),
        "n_retest_pending": int(gc.get("Retest", 0)),
        "point_retest_rate": float((points["first_status"] == "Retest").mean()),
        "retest_recovery_rate": float(rec.mean()) if len(rec) else float("nan"),
    }


def station_retest(points: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """First-test Retest rate per station, with alerts."""
    rt = (points["first_status"] == "Retest").to_numpy()
    s = pd.DataFrame({"station": points["station"].astype(str).to_numpy(), "rt": rt})
    s = s.groupby("station").agg(points=("rt", "size"), retest_points=("rt", "sum"))
    s["retest_rate"] = s["retest_points"] / s["points"]
    overall = rt.mean()
    s["ratio_vs_avg"] = s["retest_rate"] / overall if overall > 0 else np.nan
    s["alert"] = s["ratio_vs_avg"] > spec.station_alert_ratio
    return s.reset_index()


def station_retest_weekly(points: pd.DataFrame) -> pd.DataFrame:
    td = points["test_date"]
    cats = pd.to_datetime(pd.Index(td.cat.categories).astype(str))
    week = (cats.to_period("W").start_time)[td.cat.codes.to_numpy()]
    d = pd.DataFrame({"week": week, "station": points["station"].astype(str).to_numpy(),
                      "rt": (points["first_status"] == "Retest").to_numpy()})
    return d.groupby(["week", "station"])["rt"].mean().unstack("station").sort_index()


def cpk_table(points: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Cpk per beam state from valid final values. EVM is upper-limit only; power is two-sided."""
    v = points.loc[valid_final_mask(points), ["beam", "evm_pct", "power_w"]]
    v = v.assign(beam=v["beam"].astype(str), evm_pct=v["evm_pct"].astype(float), power_w=v["power_w"].astype(float))
    rows = []
    for beam in spec.beams:
        d = v[v["beam"] == beam]
        e_mu, e_sd = d["evm_pct"].mean(), d["evm_pct"].std()
        p_mu, p_sd = d["power_w"].mean(), d["power_w"].std()
        rows.append(dict(
            beam=beam, evm_mean=e_mu, evm_sd=e_sd,
            evm_cpk=(spec.evm_marginal - e_mu) / (3 * e_sd),
            evm_cpk_vs_pass=(spec.evm_pass - e_mu) / (3 * e_sd),
            power_mean=p_mu, power_sd=p_sd,
            power_cpk=min(spec.power_max - p_mu, p_mu - spec.power_min) / (3 * p_sd),
        ))
    return pd.DataFrame(rows)


def apply_ai_retest_skip(points: pd.DataFrame, skip, spec: Spec) -> None:
    """Apply the AI 'skip retest' recommendation as if the operator followed it.

    Skipped points keep their first-test values and become Fail (RETEST_SKIPPED_AI -> sent to analysis).
    In data where the retests were actually performed (synthetic data), those retests are counted as saved.
    """
    skip = np.asarray(skip, bool)
    points["ai_skipped"] = skip
    points["retests_saved"] = np.where(skip, points["retests_done"].to_numpy(), 0).astype(np.int8)
    if not skip.any():
        return
    for col in ["eirp_dbm", "evm_pct", "power_w", "vsupply_v", "current_a"]:
        a = points[col].to_numpy().copy()
        a[skip] = points[f"first_{col}"].to_numpy()[skip]
        points[col] = a
    fs = points["final_status"].astype(str).to_numpy(dtype=object)
    fr = points["final_reason"].astype(str).to_numpy(dtype=object)
    st = points["status"].astype(str).to_numpy(dtype=object)
    fs[skip], fr[skip], st[skip] = "Fail", "RETEST_SKIPPED_AI", "Retest"
    points["final_status"] = pd.Categorical(fs, categories=STATUS[:4])
    points["final_reason"] = pd.Categorical(fr)
    points["status"] = pd.Categorical(st)
    for col in ["retests_done", "n_attempts"]:
        a = points[col].to_numpy().copy()
        a[skip] = 0 if col == "retests_done" else 1
        points[col] = a
    rec = points["retest_recovered"].to_numpy().copy()
    rec[skip] = np.nan
    points["retest_recovered"] = rec


def retest_summary(points: pd.DataFrame) -> dict:
    fr = points["final_reason"].astype(str).to_numpy()
    first_rt = (points["first_status"] == "Retest").to_numpy()
    skipped = points["ai_skipped"].to_numpy() if "ai_skipped" in points else np.zeros(len(points), bool)
    return {
        "first_retest_points": int(first_rt.sum()),
        "retests_performed": int(points["retests_done"].sum()),
        "recovered_points": int(np.nansum(points["retest_recovered"].to_numpy())),
        "exhausted_points": int((fr == "EIRP_UNREACHABLE").sum()),
        "pending_points": int((points["final_status"] == "Retest").sum()),
        "ai_skipped_points": int(skipped.sum()),
        "retests_saved": int(points["retests_saved"].sum()) if "retests_saved" in points else 0,
    }


def station_weekly_unit_counts(points: pd.DataFrame):
    """Per week x station: units tested and units with at least one first-test Retest, plus the overall unit rate.

    Retests cluster within a unit (one faulty unit can retest many points), so the significance of a
    weekly excess is judged on units, not points.
    """
    td = points["test_date"]
    cats = pd.to_datetime(pd.Index(td.cat.categories).astype(str))
    week = (cats.to_period("W").start_time)[td.cat.codes.to_numpy()]
    d = pd.DataFrame({"week": week, "station": points["station"].astype(str).to_numpy(),
                      "serial": points["serial"].astype(str).to_numpy(),
                      "rt": (points["first_status"] == "Retest").to_numpy()})
    u = d.groupby(["week", "station", "serial"], observed=True)["rt"].any().reset_index()
    g = u.groupby(["week", "station"])["rt"]
    return g.sum().unstack("station"), g.size().unstack("station"), float(u["rt"].mean())


def _week_ranges(weeks) -> str:
    """Join consecutive weeks into ranges: '11/02-11/15, 12/07-12/13'."""
    weeks = sorted(weeks)
    runs, start, prev = [], weeks[0], weeks[0]
    for w in weeks[1:]:
        if w - prev > pd.Timedelta(days=7):
            runs.append((start, prev))
            start = w
        prev = w
    runs.append((start, prev))
    return ", ".join(f"{a:%m/%d}-{(b + pd.Timedelta(days=6)):%m/%d}" for a, b in runs)


def weekly_alerts(weekly: pd.DataFrame, overall_rate: float, spec: Spec, unit_counts=None, z_min: float = 4.0) -> list[str]:
    """Stations and weeks where the weekly Retest rate exceeded N x the overall average.

    With unit_counts (from station_weekly_unit_counts) a week must also show a statistically clear excess of
    units with retests (z > z_min). This keeps small lots, where a station tests only tens of units a week,
    from raising alerts on random fluctuation.
    """
    out = []
    if weekly is None or len(weekly) < 2 or overall_rate <= 0:
        return out
    ratio = weekly / overall_rate
    if unit_counts is not None:
        k, n, p_unit = unit_counts
        k, n = k.reindex_like(ratio), n.reindex_like(ratio)
        z = (k - n * p_unit) / np.sqrt(n * p_unit * (1 - p_unit)) if 0 < p_unit < 1 else ratio * np.inf
        hit_mask = (ratio > spec.station_alert_ratio) & (z > z_min)
    else:
        hit_mask = ratio > spec.station_alert_ratio
    for st in ratio.columns:
        hit = ratio.index[hit_mask[st].fillna(False).to_numpy()]
        if len(hit):
            out.append(f"{st} (weeks {_week_ranges(hit)}, up to {ratio.loc[hit, st].max():.1f}x)")
    return out


def run_judgement(meas: pd.DataFrame, spec: Spec):
    """Returns (points, units). Judgement columns are added to meas in place."""
    judge_points(meas, spec)
    points = resolve_points(meas, spec)
    units = judge_units(points, spec)
    return points, units
