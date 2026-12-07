"""Frequency plan: channel list, measurement slots (channel x beam), normalized positions, config checks.

Frequency-dependent logic (band edge, upper RF, high LO) uses the normalized positions computed here
instead of hard-coded numbers.
  rf_pos : RF normalized to 0 at band center and +/-1 at the band edges
  lo_pos : LO normalized to 0 at the lowest LO and 1 at the highest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Spec

UPPER_RF_POS = 0.2     # rf_pos >= this -> upper-RF channel
EDGE_RF_POS = 0.8      # |rf_pos| >= this -> band-edge channel
HIGH_LO_POS = 0.69     # lo_pos >= this -> high-LO channel (LO spur region)


def build_combos(spec: Spec) -> pd.DataFrame:
    """Measured channels (plan order, then channel number)."""
    rows = []
    for plan, p in spec.plans.items():
        for ch, rf in p["channels"].items():
            rows.append(dict(plan=str(plan), bw_mhz=int(p["bandwidth_mhz"]), ch=int(ch),
                             if_mhz=spec.if_mhz, rf_mhz=float(rf), lo_mhz=float(rf) - spec.if_mhz))
    df = pd.DataFrame(rows)
    rf, lo = df["rf_mhz"], df["lo_mhz"]
    center, half = (rf.max() + rf.min()) / 2, max((rf.max() - rf.min()) / 2, 1.0)
    df["rf_pos"] = (rf - center) / half
    df["lo_pos"] = (lo - lo.min()) / max(lo.max() - lo.min(), 1.0)
    # Center (reference) channel: closest to band center - used for the 'single channel only' comparison
    df["reference"] = False
    df.loc[(df["rf_pos"].abs()).idxmin(), "reference"] = True
    df.insert(0, "combo_id", [f"P{r.plan}_CH{r.ch}" for r in df.itertuples()])
    return df


def slot_meta(spec: Spec) -> pd.DataFrame:
    """Measurement slots. slot = combo_idx * n_beams + beam_idx."""
    c = build_combos(spec)
    B = len(spec.beams)
    m = c.loc[c.index.repeat(B)].reset_index(drop=True)
    m["beam"] = np.tile(np.array(spec.beams, dtype=object), len(c))
    m["slot"] = np.arange(len(m))
    return m


def n_slots(spec: Spec) -> int:
    return sum(len(p["channels"]) for p in spec.plans.values()) * len(spec.beams)


def _as_num(s: pd.Series) -> np.ndarray:
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = pd.to_numeric(pd.Index(s.cat.categories).astype(str), errors="coerce").to_numpy(float)
        codes = s.cat.codes.to_numpy()
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], np.nan)
    return pd.to_numeric(s, errors="coerce").to_numpy(float)


def combo_index(meas: pd.DataFrame, spec: Spec) -> np.ndarray:
    """Channel index per row (-1 if the channel is not in the plan)."""
    c = build_combos(spec)
    keys = c["plan"].astype(int) * 1_000_000 + c["ch"]
    mk = _as_num(meas["plan"]) * 1_000_000 + _as_num(meas["ch"])
    mk = np.where(np.isnan(mk), -1, mk).astype(np.int64)
    return pd.Index(keys.to_numpy(np.int64)).get_indexer(mk)


def beam_index(meas: pd.DataFrame, spec: Spec) -> np.ndarray:
    """Beam index per row (-1 for undefined beams)."""
    return pd.Index(list(spec.beams)).get_indexer(meas["beam"].astype(str))


def validate_config(meas: pd.DataFrame, spec: Spec, cidx=None, bidx=None) -> np.ndarray:
    """Per-row configuration check. '' if OK, otherwise an error code.

    - INVALID_CHANNEL : channel not in the plan
    - RF_MISMATCH     : recorded RF differs from the channel table (> 1 MHz)
    - LO_MISMATCH     : recorded LO != RF - IF (> 1 MHz)
    - INVALID_BEAM    : undefined beam state
    """
    cidx = combo_index(meas, spec) if cidx is None else cidx
    bidx = beam_index(meas, spec) if bidx is None else bidx
    c = build_combos(spec)
    rf = meas["rf_mhz"].to_numpy(float)
    rf_ref = np.where(cidx >= 0, c["rf_mhz"].to_numpy()[np.clip(cidx, 0, None)], np.nan)
    rf_err = np.abs(rf - rf_ref) > 1.0
    lo_err = np.abs(meas["lo_mhz"].to_numpy(float) - (rf - meas["if_mhz"].to_numpy(float))) > 1.0
    out = np.full(len(meas), "", dtype=object)
    out[lo_err] = "LO_MISMATCH"
    out[rf_err] = "RF_MISMATCH"
    out[bidx < 0] = "INVALID_BEAM"
    out[cidx < 0] = "INVALID_CHANNEL"
    return out
