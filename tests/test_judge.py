"""Unit tests for the judgement rules - limits, Retest flow, AI retest skip, missing measurements.

Run: python -m pytest -q tests
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eta.config import load_spec  # noqa: E402
from eta.freq_plan import build_combos  # noqa: E402
from eta.judge import (  # noqa: E402
    apply_ai_retest_skip,
    judge_points,
    judge_units,
    kpis,
    resolve_points,
    retest_summary,
    run_judgement,
)

SPEC = load_spec()
COMBOS = build_combos(SPEC)
NPTS = len(COMBOS) * len(SPEC.beams)
OK, LOW, HIGH = SPEC.eirp_target, SPEC.eirp_lo - 1.0, SPEC.eirp_hi + 1.0     # valid / low / high EIRP
GOOD, BAD = SPEC.evm_pass * 0.75, SPEC.evm_marginal * 1.2                     # Pass / Fail EVM


def unit_rows(serial="U1", evm=None, power=None, eirp=None, attempt=1, station="ST1"):
    """All points of one unit (channel x beam, all nominal). Defaults are mid-spec."""
    power = (SPEC.power_min + SPEC.power_max) / 2 if power is None else power
    evm = SPEC.evm_pass * 0.75 if evm is None else evm
    eirp = SPEC.eirp_target if eirp is None else eirp
    rows = []
    for c in COMBOS.itertuples():
        for beam in SPEC.beams:
            v = SPEC.supply_v
            az, el = SPEC.beam_angles[beam]
            rows.append(dict(serial=serial, lot="L1", test_date="2026-12-01", station=station, temp_c=25.0,
                             plan=c.plan, bw_mhz=c.bw_mhz, ch=c.ch, if_mhz=c.if_mhz, rf_mhz=c.rf_mhz,
                             lo_mhz=c.lo_mhz, beam=beam, az_deg=az, el_deg=el, attempt=attempt, eirp_dbm=eirp,
                             vsupply_v=v, current_a=power / v, power_w=power, evm_pct=evm))
    return pd.DataFrame(rows)


def to_f32(df):
    """Same float32 storage as the simulator and CSV input."""
    df = df.copy()
    for c in ["eirp_dbm", "vsupply_v", "current_a", "power_w", "evm_pct", "if_mhz", "rf_mhz", "lo_mhz", "temp_c"]:
        df[c] = df[c].astype("float32")
    return df


def grade_of(df):
    pts, units = run_judgement(to_f32(df), SPEC)
    return units.set_index("serial")["grade"], pts, units


# ---- Limits ------------------------------------------------------------------
@pytest.mark.parametrize("which,delta,expect", [
    ("pass", 0.0, "Pass"), ("pass", 0.001, "Marginal"), ("marg", 0.0, "Marginal"), ("marg", 0.001, "Fail"),
    ("pass", -1.0, "Pass"),
])
def test_evm_boundaries(which, delta, expect):
    df = unit_rows()
    df.loc[0, "evm_pct"] = (SPEC.evm_pass if which == "pass" else SPEC.evm_marginal) + delta
    g, _, _ = grade_of(df)
    assert g["U1"] == expect


@pytest.mark.parametrize("which,delta,expect", [
    ("min", 0.0, "Pass"), ("max", 0.0, "Pass"), ("min", -0.001, "Fail"), ("max", +0.001, "Fail"),
])
def test_power_boundaries(which, delta, expect):
    df = unit_rows()
    df.loc[5, "power_w"] = (SPEC.power_min if which == "min" else SPEC.power_max) + delta
    g, _, _ = grade_of(df)
    assert g["U1"] == expect


def test_power_limit_float32_rounding():
    # 28.7 stored as float32 becomes 28.70000076, but it must not fail against a 28.7 limit
    spec = dataclasses.replace(SPEC, power_min=25.0, power_max=28.7)
    df = unit_rows(power=27.0)
    df.loc[5, "power_w"] = 28.7
    assert float(np.float32(28.7)) > 28.7   # confirm this value would be misjudged without rounding
    pts, units = run_judgement(to_f32(df), spec)
    assert units.iloc[0]["grade"] == "Pass"


@pytest.mark.parametrize("delta,expect", [
    (-0.5, "Pass"), (0.5, "Pass"), (-0.51, "Retest"), (0.51, "Retest"),
])
def test_eirp_window(delta, expect):
    df = unit_rows()
    df.loc[7, "eirp_dbm"] = SPEC.eirp_target + delta
    g, _, _ = grade_of(df)
    assert g["U1"] == expect


def test_missing_value_is_retest():
    df = unit_rows()
    df.loc[3, "evm_pct"] = np.nan
    g, pts, _ = grade_of(df)
    assert g["U1"] == "Retest"
    assert "MISSING" in pts.loc[pts["final_status"] == "Retest", "final_reason"].astype(str).iloc[0]


def test_worst_point_decides_unit_and_priority():
    df = unit_rows()
    df.loc[0, "evm_pct"] = (SPEC.evm_pass + SPEC.evm_marginal) / 2    # Marginal
    df.loc[1, "eirp_dbm"] = SPEC.eirp_lo - 1.0                         # Retest
    g, _, _ = grade_of(df)
    assert g["U1"] == "Retest"    # Retest > Marginal
    df.loc[2, "power_w"] = SPEC.power_max + 1.5   # Fail
    g, _, _ = grade_of(df)
    assert g["U1"] == "Fail"      # Fail > Retest


# ---- Retest flow -------------------------------------------------------------
def _retest_rows(base, idx, attempts):
    """Append attempt 2.. rows for point idx. attempts = [(eirp, evm), ...]"""
    extra = []
    for k, (eirp, evm) in enumerate(attempts, start=2):
        r = base.loc[[idx]].copy()
        r["attempt"], r["eirp_dbm"], r["evm_pct"] = k, eirp, evm
        extra.append(r)
    return pd.concat([base] + extra, ignore_index=True)


def test_retest_recovers():
    df = unit_rows()
    df.loc[10, "eirp_dbm"] = LOW
    df = _retest_rows(df, 10, [(OK + 0.05, GOOD)])
    g, pts, units = grade_of(df)
    assert g["U1"] == "Pass"
    u = units.iloc[0]
    assert not u["first_pass"]           # first test is Retest -> not counted in FPY
    rs = retest_summary(pts)
    assert rs["first_retest_points"] == 1 and rs["retests_performed"] == 1 and rs["recovered_points"] == 1


def test_retest_exhausted_becomes_fail():
    df = unit_rows()
    df.loc[10, "eirp_dbm"] = LOW
    df = _retest_rows(df, 10, [(LOW + 0.1, GOOD), (LOW + 0.05, GOOD)])
    g, pts, _ = grade_of(df)
    assert g["U1"] == "Fail"
    assert (pts["final_reason"] == "EIRP_UNREACHABLE").sum() == 1


def test_retest_pending_when_retests_left():
    df = unit_rows()
    df.loc[10, "eirp_dbm"] = LOW
    df = _retest_rows(df, 10, [(LOW + 0.1, GOOD)])  # only 1 retest so far, 1 left
    g, _, _ = grade_of(df)
    assert g["U1"] == "Retest"


def test_retest_recovers_to_fail_on_evm():
    df = unit_rows()
    df.loc[10, "eirp_dbm"] = HIGH
    df = _retest_rows(df, 10, [(OK, BAD)])
    g, pts, _ = grade_of(df)
    assert g["U1"] == "Fail"
    assert "EVM_FAIL" in pts.loc[pts["final_status"] == "Fail", "final_reason"].astype(str).iloc[0]


# ---- Config errors and missing points ------------------------------------------
def test_invalid_channel_beam_lo_mismatch_excluded_and_unit_incomplete():
    df = unit_rows()
    df.loc[0, "ch"] = 99               # channel not in plan -> INVALID_CHANNEL
    df.loc[1, "lo_mhz"] = 1000.0       # LO ≠ RF − IF
    df.loc[2, "beam"] = "AZ60"         # undefined beam
    j = judge_points(to_f32(df), SPEC)
    assert list(j.loc[[0, 1, 2], "config_error"].astype(str)) == ["INVALID_CHANNEL", "LO_MISMATCH", "INVALID_BEAM"]
    pts = resolve_points(j, SPEC)
    units = judge_units(pts, SPEC)
    assert units.iloc[0]["n_points"] == NPTS - 3
    assert units.iloc[0]["incomplete"] and units.iloc[0]["grade"] == "Retest"


def test_missing_points_incomplete():
    df = unit_rows().iloc[:-3]
    g, _, units = grade_of(df)
    assert g["U1"] == "Retest" and units.iloc[0]["incomplete"]


# ---- AI retest skip --------------------------------------------------------------
def test_ai_skip_uses_first_values_and_fails():
    df = unit_rows()
    df.loc[10, "eirp_dbm"] = LOW
    pw = SPEC.power_min + 0.8
    df.loc[10, "power_w"] = pw
    df.loc[10, "current_a"] = pw / SPEC.supply_v
    df = _retest_rows(df, 10, [(OK, GOOD)])  # would have recovered on retest
    pts, _ = run_judgement(to_f32(df), SPEC)
    skip = (pts["first_status"] == "Retest").to_numpy()
    apply_ai_retest_skip(pts, skip, SPEC)
    units = judge_units(pts, SPEC)
    p = pts[skip].iloc[0]
    assert p["final_status"] == "Fail" and p["final_reason"] == "RETEST_SKIPPED_AI"
    assert p["n_attempts"] == 1 and p["retests_done"] == 0 and p["retests_saved"] == 1
    assert abs(p["eirp_dbm"] - LOW) < 1e-4 and abs(p["power_w"] - pw) < 1e-3
    assert abs(p["power_w"] - p["vsupply_v"] * p["current_a"]) < 1e-3   # P = V x I preserved
    assert units.iloc[0]["grade"] == "Fail"
    assert retest_summary(pts)["retests_performed"] == 0


def test_kpis_fpy_le_final_yield():
    a = unit_rows("U1")
    b = unit_rows("U2")
    b.loc[0, "eirp_dbm"] = LOW
    b = _retest_rows(b, 0, [(OK, GOOD)])
    c = unit_rows("U3")
    c.loc[0, "evm_pct"] = BAD
    pts, units = run_judgement(to_f32(pd.concat([a, b, c], ignore_index=True)), SPEC)
    k = kpis(units, pts, SPEC)
    assert k["n_units"] == 3
    assert k["fpy"] == pytest.approx(1 / 3) and k["final_yield"] == pytest.approx(2 / 3)
    assert set(units.loc[units["first_pass"], "grade"]) <= {"Pass", "Marginal"}


# ---- PDF export ------------------------------------------------------------------
def test_pdf_export(tmp_path):
    from eta.pdf import find_browser, html_to_pdf
    if find_browser() is None:
        pytest.skip("Chrome/Edge not available")
    h = tmp_path / "r.html"
    h.write_text("<!DOCTYPE html><html><head><meta charset='utf-8'></head><body><h1>Test report</h1></body></html>",
                 encoding="utf-8")
    out = html_to_pdf(h)
    assert out is not None and out.suffix == ".pdf" and out.read_bytes()[:4] == b"%PDF"


def test_pdf_missing_browser_is_graceful(tmp_path, monkeypatch):
    from eta import pdf
    monkeypatch.setattr(pdf, "find_browser", lambda: None)
    h = tmp_path / "r.html"
    h.write_text("<html><body>x</body></html>", encoding="utf-8")
    assert pdf.html_to_pdf(h) is None   # skipped without raising


def test_pdf_temp_cleanup_tolerates_locked_files(tmp_path, monkeypatch):
    """On Windows the browser may hold temp-profile files; a failed delete must not raise."""
    import shutil as _sh
    from eta import pdf
    d = tmp_path / "prof"
    d.mkdir()
    (d / "en-US-10-2.bdic").write_text("x")
    real = _sh.rmtree

    def locked(path, ignore_errors=False, **kw):
        if ignore_errors:
            return real(path, ignore_errors=True)
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(pdf.shutil, "rmtree", locked)
    monkeypatch.setattr(pdf.time, "sleep", lambda s: None)
    pdf._remove_quietly(str(d))      # must finish without raising


def test_weekly_alerts_need_a_clear_unit_level_excess():
    from eta.judge import weekly_alerts
    weeks = pd.date_range("2027-01-04", periods=4, freq="7D")
    weekly = pd.DataFrame({"ST1": [0.01, 0.05, 0.05, 0.01], "ST2": [0.01, 0.03, 0.01, 0.01]}, index=weeks)
    n = pd.DataFrame({"ST1": [100, 100, 100, 100], "ST2": [20, 20, 20, 20]}, index=weeks)
    # ST1: 30 of 100 units retested (clear drift); ST2: 3 of 20 (2-3x on paper, but only random noise)
    k = pd.DataFrame({"ST1": [5, 30, 30, 5], "ST2": [1, 3, 1, 1]}, index=weeks)
    alerts = weekly_alerts(weekly, 0.01, SPEC, (k, n, 0.05))
    assert alerts == ["ST1 (weeks 01/11-01/24, up to 5.0x)"]
    # without unit counts the plain ratio rule still applies (both stations exceed 2x)
    assert len(weekly_alerts(weekly, 0.01, SPEC)) == 2


def test_weekly_alert_ranges_are_split_when_not_consecutive():
    from eta.judge import _week_ranges
    w = [pd.Timestamp("2026-12-14"), pd.Timestamp("2027-01-25"), pd.Timestamp("2027-02-01")]
    assert _week_ranges(w) == "12/14-12/20, 01/25-02/07"
