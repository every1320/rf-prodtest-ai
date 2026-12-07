"""Unit-level and Retest-point-level features, computed with numpy matrices.

The key features compare the three beam states (boresight B0, steered AZ30 / EL30):
  - how much worse the steered beams are than boresight (scan - boresight)
  - how different the two steering axes are from each other (AZ vs EL)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Spec
from .freq_plan import EDGE_RF_POS, HIGH_LO_POS, UPPER_RF_POS, slot_meta


def unit_matrix(points: pd.DataFrame, units: pd.DataFrame, col, spec: Spec, mask=None) -> np.ndarray:
    """(n_units x n_slots) matrix. Row order = units order."""
    ns = len(slot_meta(spec))
    pos = np.full(points["ucode"].max() + 1, -1)
    pos[units["ucode"].to_numpy()] = np.arange(len(units))
    r = pos[points["ucode"].to_numpy()]
    s = points["slot"].to_numpy()
    v = points[col].to_numpy(float) if isinstance(col, str) else np.asarray(col, float)
    m = r >= 0 if mask is None else (r >= 0) & np.asarray(mask)
    M = np.full((len(units), ns), np.nan, dtype=np.float32)
    M[r[m], s[m]] = v[m]
    return M


def reference_medians(points: pd.DataFrame, units: pd.DataFrame, spec: Spec) -> dict:
    """Normal-population reference (median per slot) - stored from the training data."""
    ok = points["final_status"].isin(["Pass", "Marginal"]).to_numpy()
    return {
        "evm": np.nanmedian(unit_matrix(points, units, "evm_pct", spec, ok), axis=0),
        "power": np.nanmedian(unit_matrix(points, units, "power_w", spec, ok), axis=0),
    }


def _mean(M, m):
    with np.errstate(all="ignore"):
        return np.nanmean(M[:, m], axis=1)


def unit_features(points: pd.DataFrame, units: pd.DataFrame, spec: Spec, ref: dict) -> pd.DataFrame:
    sm = slot_meta(spec)
    evm = unit_matrix(points, units, "evm_pct", spec)
    pw = unit_matrix(points, units, "power_w", spec)
    eirp = unit_matrix(points, units, "eirp_dbm", spec)
    first_rt = unit_matrix(points, units, (points["first_status"] == "Retest").to_numpy(float), spec)
    unreach = unit_matrix(points, units,
                          points["final_reason"].isin(["EIRP_UNREACHABLE", "RETEST_SKIPPED_AI"]).to_numpy(float), spec)

    r_evm = evm / ref["evm"][None, :] - 1.0      # relative residual vs normal population
    r_pw = pw - ref["power"][None, :]

    beam = sm["beam"].to_numpy()
    rf_pos, lo_pos, bw = sm["rf_pos"].to_numpy(), sm["lo_pos"].to_numpy(), sm["bw_mhz"].to_numpy()
    ref_ch = sm["reference"].to_numpy(bool)
    hi_lo, edge, upper = lo_pos >= HIGH_LO_POS, np.abs(rf_pos) >= EDGE_RF_POS, rf_pos >= UPPER_RF_POS
    wide = bw == bw.max()

    f = {}
    for b in spec.beams:
        m = beam == b
        f[f"evm_mean_{b}"] = _mean(evm, m)
        f[f"evm_max_{b}"] = np.nanmax(evm[:, m], axis=1)
        f[f"evm_res_{b}"] = _mean(r_evm, m)
        f[f"pwr_res_{b}"] = _mean(r_pw, m)
        f[f"eirp_mean_{b}"] = _mean(eirp, m)
        f[f"unreach_upper_{b}"] = np.nansum(unreach[:, m & upper], axis=1)
    f = pd.DataFrame(f, index=units["serial"].to_numpy())
    bore, steer = spec.boresight, list(spec.steered)
    e_steer = f[[f"evm_res_{b}" for b in steer]]
    p_beam = f[[f"pwr_res_{b}" for b in spec.beams]]
    e_beam = f[[f"evm_res_{b}" for b in spec.beams]]
    f["evm_scan_minus_bore"] = e_steer.max(axis=1) - f[f"evm_res_{bore}"]       # degradation when steered
    f["evm_axis_absdiff"] = (e_steer.max(axis=1) - e_steer.min(axis=1))          # difference between steering axes
    f["evm_beam_spread"] = e_beam.max(axis=1) - e_beam.min(axis=1)
    f["pwr_beam_spread"] = p_beam.max(axis=1) - p_beam.min(axis=1)
    f["pwr_res_mean"] = np.nanmean(r_pw, axis=1)
    f["pwr_max"] = np.nanmax(pw, axis=1)
    f["pwr_min"] = np.nanmin(pw, axis=1)
    f["evm_res_hiLO_minus_ref"] = _mean(r_evm, hi_lo) - _mean(r_evm, ref_ch | (~hi_lo & (np.abs(rf_pos) < 0.5)))
    f["evm_res_wide_minus_narrow"] = _mean(r_evm, wide) - _mean(r_evm, ~wide)
    f["evm_res_edge_minus_ctr"] = _mean(r_evm, edge) - _mean(r_evm, ~edge)
    f["evm_res_max"] = np.nanmax(r_evm, axis=1)
    f["evm_res_std"] = np.nanstd(r_evm, axis=1)
    n_rt = np.nansum(first_rt, axis=1)
    f["n_retest_points"] = n_rt
    with np.errstate(all="ignore"):
        f["retest_upper_share"] = np.where(n_rt > 0, np.nansum(first_rt[:, upper], axis=1) / n_rt, 0)
    f["n_unreachable"] = np.nansum(unreach, axis=1)
    f["evm_pwr_res_ratio"] = e_beam.mean(axis=1) / (f["pwr_res_mean"].abs() + 0.3)
    return f.astype(np.float32).fillna(0.0)


# ---- Retest point features -------------------------------------------------
RETEST_FEATURES = [
    "eirp_dev", "eirp_dev_abs", "first_evm_pct", "first_power_w", "rf_pos", "lo_pos", "bw_mhz",
    "beam_idx", "is_steered", "unit_n_retest", "unit_retest_upper_share", "unit_beam_n_retest",
    "unit_beam_eirp_low_share", "station_retest_rate",
]


def retest_point_features(points: pd.DataFrame, spec: Spec, station_rates: dict) -> pd.DataFrame:
    """Features for points whose first test was Retest. Uses only information known at first test."""
    is_rt = (points["first_status"] == "Retest").to_numpy()
    rt = points.loc[is_rt].copy()
    if rt.empty:
        for c in RETEST_FEATURES:
            rt[c] = []
        return rt
    sm = slot_meta(spec)
    B = len(spec.beams)
    u = points["ucode"].to_numpy()
    n = u.max() + 1
    upper = sm["rf_pos"].to_numpy()[points["slot"].to_numpy()] >= UPPER_RF_POS
    low = points["first_eirp_dbm"].to_numpy() < spec.eirp_lo
    ub_key = u * B + points["beam_idx"].to_numpy()
    u_n = np.bincount(u, weights=is_rt, minlength=n)
    u_up = np.bincount(u, weights=is_rt & upper, minlength=n)
    ub_n = np.bincount(ub_key, weights=is_rt, minlength=n * B)
    ub_low = np.bincount(ub_key, weights=is_rt & low, minlength=n * B)

    ru = rt["ucode"].to_numpy()
    rk = ru * B + rt["beam_idx"].to_numpy()
    slots = rt["slot"].to_numpy()
    rt["eirp_dev"] = rt["first_eirp_dbm"].astype(float) - spec.eirp_target
    rt["eirp_dev_abs"] = rt["eirp_dev"].abs()
    rt["rf_pos"] = sm["rf_pos"].to_numpy()[slots]
    rt["lo_pos"] = sm["lo_pos"].to_numpy()[slots]
    rt["is_steered"] = rt["beam"].astype(str).isin(spec.steered).to_numpy().astype(float)
    rt["unit_n_retest"] = u_n[ru]
    rt["unit_retest_upper_share"] = u_up[ru] / np.maximum(u_n[ru], 1)
    rt["unit_beam_n_retest"] = ub_n[rk]
    rt["unit_beam_eirp_low_share"] = ub_low[rk] / np.maximum(ub_n[rk], 1)
    mean_rate = float(np.mean(list(station_rates.values()))) if station_rates else 0.0
    rt["station_retest_rate"] = rt["station"].astype(str).map(station_rates).fillna(mean_rate).to_numpy(float)
    return rt
