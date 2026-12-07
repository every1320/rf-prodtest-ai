"""Spec loading."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_SPEC = CONFIG_DIR / "spec.yaml"          # public synthetic scenario
LOCAL_SPEC = CONFIG_DIR / "spec.local.yaml"      # real values (kept out of the repo)


def resolve_spec_path(path: str | Path | None = None) -> Path:
    """Precedence: argument > env ETA_SPEC > spec.local.yaml > spec.yaml"""
    if path:
        return Path(path)
    env = os.environ.get("ETA_SPEC")
    if env:
        return Path(env)
    return LOCAL_SPEC if LOCAL_SPEC.exists() else DEFAULT_SPEC


@dataclass(frozen=True)
class Spec:
    eirp_target: float
    eirp_tol: float
    power_min: float
    power_max: float
    supply_v: float
    evm_pass: float
    evm_marginal: float
    max_retests: int
    station_alert_ratio: float
    bins: dict
    plans: dict            # {plan: {"bandwidth_mhz": int, "channels": {ch: rf_mhz}}}
    if_mhz: float
    beams: tuple           # beam-state names (measurement order)
    beam_angles: dict      # {beam: (az_deg, el_deg)}
    waveform: dict
    ai_skip_below: float = 0.2
    anomaly_flag_pct: float = 2.0
    retest_point_seconds: float = 30.0
    source: str = ""

    @property
    def eirp_lo(self) -> float:
        return self.eirp_target - self.eirp_tol

    @property
    def eirp_hi(self) -> float:
        return self.eirp_target + self.eirp_tol

    @property
    def boresight(self) -> str:
        """Reference beam with zero steering angle."""
        for b, (az, el) in self.beam_angles.items():
            if az == 0 and el == 0:
                return b
        return self.beams[0]

    @property
    def steered(self) -> tuple:
        return tuple(b for b in self.beams if b != self.boresight)


def load_spec(path: str | Path | None = None) -> Spec:
    p = resolve_spec_path(path)
    with open(p, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    fp = c["freq_plan"]
    plans = {str(k): {"bandwidth_mhz": int(v["bandwidth_mhz"]),
                      "channels": {int(ch): float(rf) for ch, rf in v["channels"].items()}}
             for k, v in fp["plans"].items()}
    beams = c["beams"]
    return Spec(
        eirp_target=float(c["eirp"]["target_dbm"]),
        eirp_tol=float(c["eirp"]["tolerance_db"]),
        power_min=float(c["power"]["min_w"]),
        power_max=float(c["power"]["max_w"]),
        supply_v=float(c["power"]["nominal_supply_v"]),
        evm_pass=float(c["evm"]["pass_max_pct"]),
        evm_marginal=float(c["evm"]["marginal_max_pct"]),
        max_retests=int(c["retest"]["max_retests"]),
        station_alert_ratio=float(c["retest"]["station_alert_ratio"]),
        bins=dict(c["bins"]),
        plans=plans,
        if_mhz=float(fp["if_mhz"]),
        beams=tuple(beams.keys()),
        beam_angles={b: (float(v["az_deg"]), float(v["el_deg"])) for b, v in beams.items()},
        waveform=dict(c["waveform"]),
        ai_skip_below=float(c.get("ai", {}).get("retest_skip_below", 0.2)),
        anomaly_flag_pct=float(c.get("ai", {}).get("anomaly_flag_pct", 2.0)),
        retest_point_seconds=float(c.get("assumptions", {}).get("retest_point_seconds", 30.0)),
        source=p.name,
    )
