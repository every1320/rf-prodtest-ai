"""End-to-end consistency check of all outputs - run after demo.

Recomputes the judgement *independently* from the raw measurements and compares it with the tool's
result files and report numbers.
  python tests/check_outputs.py
"""
from __future__ import annotations

import html as H
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eta.config import load_spec  # noqa: E402
from eta.freq_plan import n_slots  # noqa: E402

SPEC = load_spec()
KEY = ["serial", "plan", "ch", "beam"]
FAILS: list[str] = []


def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        FAILS.append(msg)


def independent_judgement(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-implements the judgement rules without using the tool code."""
    d = raw.copy()
    for c in ["serial", "plan", "station", "beam"]:
        d[c] = d[c].astype(str)
    d = d.sort_values(KEY + ["attempt"])
    r4 = lambda c: d[c].astype("float64").round(4)  # noqa: E731
    e, p, v = r4("eirp_dbm"), r4("power_w"), r4("evm_pct")
    valid = (e >= SPEC.eirp_lo) & (e <= SPEC.eirp_hi) & e.notna() & p.notna() & v.notna()
    fail = (p < SPEC.power_min) | (p > SPEC.power_max) | (v > SPEC.evm_marginal)
    st = np.where(~valid, "Retest", np.where(fail, "Fail", np.where(v > SPEC.evm_pass, "Marginal", "Pass")))
    d["st"] = st
    g = d.groupby(KEY, sort=False)
    first = g.head(1).set_index(KEY)
    last = g.tail(1).set_index(KEY)
    n = g.size()
    # were all non-last attempts Retest?
    mid_ok = d.assign(is_last=~d.duplicated(KEY, keep="last")).loc[lambda x: ~x["is_last"]].groupby(KEY)["st"].agg(
        lambda s: (s == "Retest").all())
    pts = pd.DataFrame({"first": first["st"], "last": last["st"], "n": n,
                        "first_eirp": first["eirp_dbm"].astype(float), "first_power": first["power_w"].astype(float)})
    pts["nonlast_all_retest"] = mid_ok.reindex(pts.index).fillna(True).astype(bool)
    pts["final"] = np.where((pts["last"] == "Retest") & (pts["n"] - 1 >= SPEC.max_retests), "Fail", pts["last"])
    rank = {"Pass": 0, "Marginal": 1, "Retest": 2, "Fail": 3}
    inv = {v: k for k, v in rank.items()}
    pr = pts.reset_index()
    units = pd.DataFrame({
        "grade": pr.groupby("serial")["final"].agg(lambda s: inv[max(rank[x] for x in s)]),
        "first_pass": pr.groupby("serial")["first"].agg(lambda s: max(rank[x] for x in s) <= 1),
        "n_points": pr.groupby("serial").size(),
    })
    return pts, units


def tiles(htmltext: str) -> dict:
    return {H.unescape(a): H.unescape(b) for a, b in
            re.findall(r"<div class=[\x27\"]tl[\x27\"]>(.*?)</div><div class=[\x27\"]tv[\x27\"]>(.*?)</div>", htmltext)}


def text_of(htmltext: str) -> str:
    t = re.sub(r"<svg.*?</svg>", "", htmltext, flags=re.S)
    t = re.sub(r"<style>.*?</style>", "", t, flags=re.S)
    return H.unescape(re.sub(r"<[^>]+>", " ", t))


def pct(x):
    return float(x.strip("%")) / 100


def check_batch(name, data_dir, out_dir, mode):
    print(f"\n[{name}] ({mode})")
    raw = pd.read_parquet(data_dir / "measurements.parquet")
    truth = pd.read_csv(data_dir / "truth.csv")
    pr = pd.read_parquet(out_dir / "points_result.parquet")
    ur = pd.read_csv(out_dir / "units_result.csv")
    rep = (out_dir / "report.html").read_text(encoding="utf-8")
    n_units = raw["serial"].nunique()

    check(len(ur) == n_units and ur["serial"].is_unique, f"units {len(ur):,} = raw data {n_units:,}, no duplicates")
    NS = n_slots(SPEC)
    check(len(pr) == n_units * NS and (pr.groupby("serial", observed=True).size() == NS).all(),
          f"points {len(pr):,} = units × {NS} (channel × beam), every unit has {NS} points")
    check(bool(np.allclose(raw["lo_mhz"], raw["rf_mhz"] - raw["if_mhz"])), "raw data LO = RF − IF")
    pvi = (pr["power_w"].astype(float) - pr["vsupply_v"].astype(float) * pr["current_a"].astype(float)).abs()
    check(pvi.max() < 0.005, f"result power = voltage × current (max error {pvi.max():.4f} W)")

    ipts, iunits = independent_judgement(raw)
    # data integrity: a retest may only follow a Retest (invalid) attempt
    multi = ipts["n"] > 1
    check(bool((ipts.loc[multi, "first"] == "Retest").all() and ipts["nonlast_all_retest"].all()),
          f"all {multi.sum():,} retested points follow a Retest attempt (no unnecessary retests)")
    prk = pr.assign(serial=pr["serial"].astype(str), plan=pr["plan"].astype(str),
                    beam=pr["beam"].astype(str)).set_index(KEY)
    ipts = ipts.reindex(prk.index)
    skipped = prk["ai_skipped"].to_numpy() if "ai_skipped" in prk else np.zeros(len(prk), bool)
    same = (prk["final_status"].astype(str).to_numpy() == ipts["final"].to_numpy())
    check(same[~skipped].all(), f"final point results = independent recomputation ({(~skipped).sum():,} non-skipped points, {(~same[~skipped]).sum()} mismatches)")
    if mode == "ai":
        sk = prk[skipped]
        check((sk["final_status"].astype(str) == "Fail").all() and (sk["final_reason"].astype(str) == "RETEST_SKIPPED_AI").all()
              and (sk["n_attempts"] == 1).all(), f"{skipped.sum():,} AI-skipped points: all Fail (RETEST_SKIPPED_AI), 0 retests")
        check(bool(np.allclose(sk["eirp_dbm"].astype(float), ipts.loc[skipped, "first_eirp"], atol=1e-3)
                   & np.allclose(sk["power_w"].astype(float), ipts.loc[skipped, "first_power"], atol=1e-3)),
              "AI-skipped points keep their first-test values")
        check((ipts.loc[skipped, "first"] == "Retest").all(), "AI skip applied only to points whose first test was Retest")

    u = ur.set_index("serial")
    # recompute unit grades (including AI skips)
    fin = pd.Series(np.where(skipped, "Fail", ipts["final"].to_numpy()), index=prk.index)
    rank = {"Pass": 0, "Marginal": 1, "Retest": 2, "Fail": 3}
    inv = {v: k for k, v in rank.items()}
    ug = fin.map(rank).groupby(level="serial").max().map(inv)
    check((u["grade"] == ug.reindex(u.index)).all(), "unit grade = worst point (independent recomputation)")
    check((u["first_pass"] == iunits["first_pass"].reindex(u.index)).all(), "first-pass flag = independent recomputation")
    check(set(u.loc[u["first_pass"], "grade"]) <= {"Pass", "Marginal"}, "every first-pass unit also passes finally (FPY ≤ final yield)")
    bins = u["grade"].map({"Pass": "1", "Marginal": "2", "Fail": "9", "Retest": "R"})
    check((u["bin"].astype(str) == bins).all(), "bin mapping (Pass 1 / Marginal 2 / Fail 9)")
    if mode == "ai":
        check(set(u.loc[u["anomaly_flag"], "grade"]) <= {"Pass", "Marginal"}, "anomaly flags only on spec-passing units")

    # compare report numbers
    tl = tiles(rep)
    fy = u["grade"].isin(["Pass", "Marginal"]).mean()
    check(abs(pct(tl["Final yield"]) - fy) < 0.0006, f"report final yield {tl['Final yield']} = recomputed {fy:.2%}")
    check(abs(pct(tl["FPY (first-pass yield)"]) - u["first_pass"].mean()) < 0.0006,
          f"report FPY {tl['FPY (first-pass yield)']} = recomputed {u['first_pass'].mean():.2%}")
    for k, g in [("Pass (Bin 1)", "Pass"), ("Marginal (Bin 2)", "Marginal"), ("Fail (Bin 9)", "Fail")]:
        check(int(tl[k].replace(",", "")) == int((u["grade"] == g).sum()), f"report {k} {tl[k]} = recomputed")
    performed = int((pr["n_attempts"] - 1).sum())
    check(int(tl["Retests performed"].replace(",", "")) == performed, f"report retests performed {tl['Retests performed']} = result-file total {performed:,}")
    raw_retests = len(raw) - len(ipts)
    if mode == "rule":
        check(performed == raw_retests, f"rule mode retests = raw retest rows {raw_retests:,}")
    else:
        saved = int((ipts.loc[skipped, "n"] - 1).sum())
        check(performed + saved == raw_retests, f"AI mode: performed {performed:,} + saved by skips {saved:,} = raw retests {raw_retests:,}")
    txt = text_of(rep)
    bad = sorted(set(re.findall(r"(?<![\w-])(nan|NaN|None|inf|Traceback)(?![\w-])", txt)))
    check(not bad, f"no nan/None/inf in report text {bad if bad else ''}")
    n_tr = truth["serial"].nunique()
    check(n_tr == n_units, "ground-truth file unit count matches")
    return dict(raw=raw, ipts=ipts, iunits=iunits, u=u, truth=truth, skipped=skipped, performed=performed,
                raw_retests=raw_retests)


def check_comparison(b1, b2):
    print("\n[comparison report]")
    rep = (ROOT / "reports" / "comparison.html").read_text(encoding="utf-8")
    rows = {}
    for tr in re.findall(r"<tr>(.*?)</tr>", rep, flags=re.S):
        cells = [H.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
        if cells:
            rows[cells[0]] = cells[1:]

    def hidden_escapes(b, flag_col=None, grade=None):
        t = b["truth"].set_index("serial")["fault_type"].reindex(b["u"].index)
        g = b["u"]["grade"] if grade is None else grade.reindex(b["u"].index)
        passed = g.isin(["Pass", "Marginal"])
        flag = b["u"][flag_col] if flag_col else pd.Series(False, index=b["u"].index)
        return int(((t != "none") & passed & ~flag).sum()), int(((t != "none") & passed).sum())

    e1, _ = hidden_escapes(b1)
    e2, hs2 = hidden_escapes(b2, "anomaly_flag")
    ecf, _ = hidden_escapes(b2, grade=b2["iunits"]["grade"])  # batch 2 without AI (independently recomputed grades)
    r = rows["Hidden faults shipped (escapes)"]
    nums = [int(x.replace(",", "")) for x in r[:3]]
    check(nums == [e1, e2, ecf], f"escapes [before, after, without AI] = recomputed {[e1, e2, ecf]}")
    r = rows["Retests performed"]
    nums = [int(x.replace(",", "")) for x in r[:3]]
    check(nums == [b1["performed"], b2["performed"], b2["raw_retests"]],
          f"retests [before, after, without AI] = recomputed {[b1['performed'], b2['performed'], b2['raw_retests']]}")
    cf_y = b2["iunits"]["grade"].isin(["Pass", "Marginal"]).mean()
    r = rows["Final yield (Pass+Marginal)"]
    check(abs(pct(r[2]) - cf_y) < 0.0001, f"'without AI' final yield {r[2]} = independent recomputation {cf_y:.2%}")
    r = rows["FPY (first-pass yield)"]
    check(r[1] == r[2], "FPY is the same with or without AI")
    t = b2["truth"].set_index("serial")["fault_type"].reindex(b2["u"].index)
    fail = b2["u"]["grade"] == "Fail"
    acc = (b2["u"].loc[fail, "pred_cause"] == t[fail]).mean()
    check(f"{acc:.1%}" in rows["Automatic fail-cause classification"][1], f"cause accuracy {rows['Automatic fail-cause classification'][1]} = recomputed {acc:.1%}")
    txt = text_of(rep)
    bad = sorted(set(re.findall(r"(?<![\w-])(nan|NaN|None|inf)(?![\w-])", txt)))
    check(not bad, f"no nan/None/inf in comparison report text {bad if bad else ''}")


if __name__ == "__main__":
    b1 = check_batch("batch 1 · before AI", ROOT / "data" / "batch1", ROOT / "reports" / "batch1_before", "rule")
    b2 = check_batch("batch 2 · after AI", ROOT / "data" / "batch2", ROOT / "reports" / "batch2_after", "ai")
    check_comparison(b1, b2)
    print(f"\nResult: {'all checks passed' if not FAILS else f'{len(FAILS)} check(s) failed'}")
    sys.exit(1 if FAILS else 0)
