"""Synthetic production test data generator - phased-array transmit module (synthetic scenario).

1 unit (serial) = 15 channels x 3 beam states (boresight B0, azimuth 30 deg AZ30, elevation 30 deg EL30)
= 45 measurement points. Each point records (EIRP, EVM, voltage, current, power). If EIRP falls outside
target +/- tolerance, retests (attempt 2, 3) are generated.

Physical model (EVM, %rms) - RSS of independent error terms, then scaled to the spec limit
  floor : chain floor (per-unit/beam array calibration spread; slightly better at higher bias)
  pn    : LO phase noise (proportional to LO frequency)
  bw    : bandwidth term (larger for wider bandwidth - flatness, IQ imbalance)
  flat  : flatness degradation at the RF band edges
  comp  : PA compression (rises with EIRP, with lower bias, and when steered - scan-loss compensation drive)
  spur  : (fault) LO synthesizer spur - only on high-LO channels

Power (W, per beam state) - nominal + bias offset + extra steering drive + band-edge efficiency loss
                            + EIRP offset + temperature

Frequency-dependent terms use normalized positions (rf_pos, lo_pos - see freq_plan.py) instead of
hard-coded numbers, so the model keeps working when the channel table changes. Ground-truth labels
(fault types) are saved to a truth file kept separate from the measurement file.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import Spec
from .freq_plan import HIGH_LO_POS, UPPER_RF_POS, build_combos

FAULT_TYPES = [
    "none",
    "scan_degraded",        # EVM degraded on one steering axis only (phase shifter / element row-column fault) - missed if only boresight is tested
    "lo_spur",              # spur on high-LO channels -> EVM rises - missed if only the center channel is tested
    "bias_high",            # bias too high -> power above limit
    "bias_low",             # bias too low -> power below limit + more compression
    "scan_gain_short",      # gain shortfall on upper-RF channels of one steering axis -> EIRP low -> repeated Retest
    "scan_imbalance_mild",  # within spec but one steering axis slightly worse (latent fault)
]

DEFAULT_FAULT_RATES = {   # calibrated for ~93% final yield (90-95% range)
    "scan_degraded": 0.022,
    "lo_spur": 0.018,
    "bias_high": 0.014,
    "bias_low": 0.014,
    "scan_gain_short": 0.011,
    "scan_imbalance_mild": 0.012,
}


@dataclass
class SimParams:
    # EVM error terms (%; built for a 2.0% limit, then scaled to the spec limit)
    floor: float = 1.10
    pn: float = 0.60
    bw_wide: float = 0.50
    bw_narrow: float = 0.32
    flat: float = 0.40
    comp: float = 0.45
    scan_comp: float = 1.10       # compression multiplier for steered beams
    scan_floor: float = 1.02      # floor multiplier for steered beams (phase quantization)
    chain_sd_db: float = 0.40     # per-unit/beam array calibration spread (dB)
    evm_noise: float = 0.035      # measurement repeatability (relative)
    # Power
    p_nom: float | None = None    # None -> power spec midpoint - 0.1 W
    p_bias: float = 0.35          # W per 1 sigma of bias
    p_beam_sd: float = 0.15
    p_scan: float = 0.10          # extra drive power for steered beams (W)
    p_edge: float = 0.25
    p_eirp: float = 0.35          # W per dB
    p_temp: float = 0.03          # W per °C
    p_noise: float = 0.06
    # EIRP setting and gain headroom
    eirp_set_sd: float = 0.12
    glitch_p: float = 0.0007      # probability of a setup glitch throwing EIRP far off
    head_mean_db: float = 2.6
    head_sd_db: float = 0.5
    scan_loss_db: float = 0.5     # headroom loss when steered
    # Station drift (one station, limited period). drift_station=None -> no drift
    drift_station: str | None = "ST3"
    drift_start: str = "2026-10-31"
    drift_end: str | None = None
    drift_set_sd: float = 0.19
    drift_glitch_p: float = 0.004
    drift_evm_factor: float = 1.03
    stations: tuple = ("ST1", "ST2", "ST3", "ST4")
    fault_rates: dict = field(default_factory=lambda: dict(DEFAULT_FAULT_RATES))


def _point_values(rng, eirp, ctx, prm: SimParams, target, supply_v, evm_scale):
    """Compute EVM, voltage, current and power at the given EIRP (vectorized)."""
    n = len(eirp)
    d = eirp - target
    floor = prm.floor * ctx["chain"] * ctx["sfloor"] * 10 ** (-0.03 * ctx["bias"])
    pn = prm.pn * ctx["lo_rel"] ** 2
    bw = ctx["bwterm"]
    flat = prm.flat * ctx["rf_pos"] ** 2
    comp = prm.comp * ctx["scomp"] * 10 ** (d / 5.0) * 10 ** (-0.08 * ctx["bias"])
    spur = ctx["spur"]
    evm = np.sqrt(floor**2 + pn**2 + bw**2 + flat**2 + comp**2 + spur**2)
    evm = evm * ctx["stfac"] * (1 + 0.004 * (ctx["temp"] - 25.0))
    evm = evm * (1 + rng.normal(0, prm.evm_noise, n)) * evm_scale

    p = (prm.p_nom + prm.p_bias * ctx["bias"] + ctx["poff"] + ctx["pscan"]
         + prm.p_edge * ctx["rf_pos"] ** 2 + prm.p_eirp * d
         + prm.p_temp * (ctx["temp"] - 25.0) + rng.normal(0, prm.p_noise, n))
    v = supply_v + rng.normal(0, 0.02, n)
    i = p / v
    return evm, v, i, v * i


def _draw_eirp(rng, ctx, target):
    n = len(ctx["head"])
    e = target + rng.normal(0, 1, n) * ctx["setsd"]
    glitch = rng.random(n) < ctx["glp"]
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    e = np.where(glitch, target + sign * rng.uniform(0.6, 1.2, n), e)
    # negative headroom -> target EIRP is not reached and EIRP sticks below it
    stuck = ctx["head"] < 0
    return np.where(stuck, target + ctx["head"] + rng.normal(0, 0.08, n), e)


def simulate(spec: Spec, n_units: int = 10_000, seed: int = 42, start_date: str = "2026-09-01",
             days: int = 90, serial_prefix: str = "SN", units_per_lot: int = 100,
             params: SimParams | None = None, first_only: bool = False):
    """Returns (measurements DataFrame, truth DataFrame).

    first_only=True generates first tests only (state before retests - for checking the Retest queue).
    """
    prm = params or SimParams()
    if prm.p_nom is None:
        prm = replace(prm, p_nom=(spec.power_min + spec.power_max) / 2 - 0.1)
    evm_scale = spec.evm_marginal / 2.0
    rng = np.random.default_rng(seed)
    combos = build_combos(spec)
    beams = list(spec.beams)
    C, B, U = len(combos), len(beams), n_units
    steered_ix = [beams.index(b) for b in spec.steered]
    is_steer = np.array([b in spec.steered for b in beams])

    # ---- Unit-level metadata ------------------------------------------
    day_idx = np.sort(rng.integers(0, days, U))
    dates = pd.Timestamp(start_date) + pd.to_timedelta(day_idx, unit="D")
    station = rng.choice(np.array(prm.stations), U)
    temp = rng.normal(25.0, 1.5, U)
    serial = np.array([f"{serial_prefix}{i:06d}" for i in range(1, U + 1)])
    lot = np.array([f"L{serial_prefix}{i // units_per_lot + 1:03d}" for i in range(U)])
    drift = (station == prm.drift_station) & (dates >= pd.Timestamp(prm.drift_start))
    if prm.drift_end:
        drift &= dates <= pd.Timestamp(prm.drift_end)

    # ---- Fault assignment ----------------------------------------------
    fr = prm.fault_rates
    names = ["none"] + list(fr.keys())
    probs = np.array([1 - sum(fr.values())] + list(fr.values()))
    fault = rng.choice(names, U, p=probs)
    axis_fault = np.isin(fault, ["scan_degraded", "scan_imbalance_mild", "scan_gain_short"])
    fault_bix = np.where(axis_fault, np.array(steered_ix)[rng.integers(0, len(steered_ix), U)], -1)
    fault_beam = np.where(fault_bix >= 0, np.array(beams, dtype=object)[np.clip(fault_bix, 0, None)], "")

    # ---- Latent variables (U, B) ---------------------------------------
    b_unit = rng.normal(0, 1, U)
    bias = b_unit[:, None] + rng.normal(0, 0.3, (U, B))
    chain = 10 ** (rng.normal(0, prm.chain_sd_db, (U, B)) / 20)
    poff = rng.normal(0, prm.p_beam_sd, (U, B))
    head = rng.normal(prm.head_mean_db, prm.head_sd_db, U)[:, None] + rng.normal(0, 0.2, (U, B))
    head = head - prm.scan_loss_db * is_steer[None, :]

    for u in np.where(fault == "scan_degraded")[0]:
        chain[u, fault_bix[u]] *= rng.uniform(1.35, 1.6)
    for u in np.where(fault == "scan_imbalance_mild")[0]:
        chain[u, fault_bix[u]] *= rng.uniform(1.12, 1.18)
        poff[u, fault_bix[u]] += rng.uniform(0.4, 0.6)
    m = fault == "bias_high"
    bias[m] += 1.5
    poff[m] += rng.uniform(1.6, 2.1, (m.sum(), 1))
    m = fault == "bias_low"
    bias[m] -= 2.0
    poff[m] -= rng.uniform(1.2, 1.7, (m.sum(), 1))

    # ---- (U, C, B) broadcast -------------------------------------------
    sh = (U, C, B)
    rf_pos = combos["rf_pos"].to_numpy()
    lo = combos["lo_mhz"].to_numpy()
    lo_rel = lo / ((lo.max() + lo.min()) / 2)
    bwv = combos["bw_mhz"].to_numpy(float)
    bw_frac = (bwv - bwv.min()) / max(bwv.max() - bwv.min(), 1.0)
    bwterm = prm.bw_narrow + (prm.bw_wide - prm.bw_narrow) * bw_frac

    headroom = np.broadcast_to(head[:, None, :], sh).copy()
    headroom -= 0.3 * (rf_pos + 1)[None, :, None]      # less gain toward upper RF
    upper = rf_pos >= UPPER_RF_POS
    for u in np.where(fault == "scan_gain_short")[0]:
        headroom[u, upper, fault_bix[u]] = -rng.uniform(0.7, 1.5)

    spur = np.zeros(sh)
    w = np.clip((combos["lo_pos"].to_numpy() - HIGH_LO_POS) / (1 - HIGH_LO_POS), 0, 1)
    for u in np.where(fault == "lo_spur")[0]:
        spur[u] = (rng.uniform(1.3, 1.8) * w)[:, None]

    stfac = np.where(drift, prm.drift_evm_factor, 1.0)
    setsd = np.where(drift, prm.drift_set_sd, prm.eirp_set_sd)
    glp = np.where(drift, prm.drift_glitch_p, prm.glitch_p)

    def flat(a):
        return np.ascontiguousarray(np.broadcast_to(a, sh)).reshape(-1)

    ctx = dict(
        rf_pos=flat(rf_pos[None, :, None]), lo_rel=flat(lo_rel[None, :, None]),
        bwterm=flat(bwterm[None, :, None]), head=flat(headroom), spur=flat(spur),
        bias=flat(bias[:, None, :]), chain=flat(chain[:, None, :]), poff=flat(poff[:, None, :]),
        sfloor=flat(np.where(is_steer, prm.scan_floor, 1.0)[None, None, :]),
        scomp=flat(np.where(is_steer, prm.scan_comp, 1.0)[None, None, :]),
        pscan=flat(np.where(is_steer, prm.p_scan, 0.0)[None, None, :]),
        temp=flat(temp[:, None, None]), stfac=flat(stfac[:, None, None]),
        setsd=flat(setsd[:, None, None]), glp=flat(glp[:, None, None]),
    )
    uix = flat(np.arange(U)[:, None, None])
    cix = flat(np.arange(C)[None, :, None])
    bix = flat(np.arange(B)[None, None, :])
    target = spec.eirp_target

    # ---- First test + retests -------------------------------------------
    frames = []
    idx = np.arange(U * C * B)
    n_att = 1 if first_only else spec.max_retests + 1
    for attempt in range(1, n_att + 1):
        sub = {k: v[idx] for k, v in ctx.items()}
        eirp = _draw_eirp(rng, sub, target)
        evm, v, i, p = _point_values(rng, eirp, sub, prm, target, spec.supply_v, evm_scale)
        frames.append(dict(u=uix[idx], c=cix[idx], b=bix[idx], attempt=np.full(len(idx), attempt),
                           eirp=eirp, v=v, i=i, pw=p, evm=evm))
        e_rec = np.round(eirp, 2)  # decide retests on the recorded (rounded) value - matches the judge
        idx = idx[(e_rec < spec.eirp_lo) | (e_rec > spec.eirp_hi)]
        if len(idx) == 0:
            break

    cat = {k: np.concatenate([f[k] for f in frames]) for k in frames[0]}
    del frames, ctx
    order = np.lexsort((cat["attempt"], cat["b"], cat["c"], cat["u"]))   # unit -> channel -> beam -> attempt
    cat = {k: v[order] for k, v in cat.items()}
    u, c, b = cat["u"], cat["c"], cat["b"]

    date_cats, date_codes = np.unique(np.asarray(dates.strftime("%Y-%m-%d")), return_inverse=True)
    st_cats = np.array(prm.stations)
    st_codes = pd.Index(st_cats).get_indexer(station)
    lot_cats, lot_codes = np.unique(lot, return_inverse=True)
    plan_cats = np.array(sorted(combos["plan"].unique()))
    plan_codes = pd.Index(plan_cats).get_indexer(combos["plan"])
    az = np.array([spec.beam_angles[x][0] for x in beams], dtype=np.float32)
    el = np.array([spec.beam_angles[x][1] for x in beams], dtype=np.float32)

    def catcol(codes, cats):
        return pd.Categorical.from_codes(codes, categories=cats)

    meas = pd.DataFrame({
        "serial": catcol(u, serial),
        "lot": catcol(lot_codes[u], lot_cats),
        "test_date": catcol(date_codes[u], date_cats),
        "station": catcol(st_codes[u], st_cats),
        "temp_c": np.round(temp[u], 1).astype(np.float32),
        "plan": catcol(plan_codes[c], plan_cats),
        "bw_mhz": combos["bw_mhz"].to_numpy(np.int16)[c],
        "ch": combos["ch"].to_numpy(np.int16)[c],
        "if_mhz": combos["if_mhz"].to_numpy(np.float32)[c],
        "rf_mhz": combos["rf_mhz"].to_numpy(np.float32)[c],
        "lo_mhz": combos["lo_mhz"].to_numpy(np.float32)[c],
        "beam": catcol(b, np.array(beams)),
        "az_deg": az[b],
        "el_deg": el[b],
        "attempt": cat["attempt"].astype(np.int8),
        "eirp_dbm": np.round(cat["eirp"], 2).astype(np.float32),
        "vsupply_v": np.round(cat["v"], 3).astype(np.float32),
        "current_a": np.round(cat["i"], 4).astype(np.float32),
        "power_w": np.round(cat["pw"], 3).astype(np.float32),
        "evm_pct": np.round(cat["evm"], 3).astype(np.float32),
    })
    truth = pd.DataFrame({
        "serial": serial, "fault_type": fault, "fault_beam": fault_beam,
        "station": station, "test_date": dates.strftime("%Y-%m-%d"), "station_drift": drift,
    })
    return meas, truth
