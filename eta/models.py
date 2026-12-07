"""Three AI models.

1) AnomalyModel        : among spec-passing units, finds units that deviate from the normal population
                         (Isolation Forest, unsupervised).
2) FaultClassifier     : estimates the fault cause from unit-level features (Gradient Boosting, supervised).
                         In production the labels come from failure analysis (FA); here we use the
                         synthetic ground truth.
3) RetestRecoveryModel : predicts whether a point whose first test was Retest will recover on retest.
                         If recovery is unlikely, the retest is skipped and the point goes straight to
                         analysis, saving test time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from .features import RETEST_FEATURES
from .freq_plan import HIGH_LO_POS

def anomaly_features(columns) -> list[str]:
    """Anomaly features: per-beam EVM/power residuals plus cross-beam and frequency-dependence metrics."""
    beams = [c[len("evm_mean_"):] for c in columns if c.startswith("evm_mean_")]
    return ([f"evm_res_{b}" for b in beams] + [f"pwr_res_{b}" for b in beams]
            + ["evm_scan_minus_bore", "evm_axis_absdiff", "pwr_beam_spread", "evm_res_hiLO_minus_ref",
               "evm_res_wide_minus_narrow", "evm_res_edge_minus_ctr", "evm_res_std"])


class AnomalyModel:
    def __init__(self, flag_pct: float = 2.0, seed: int = 0):
        self.flag_pct = flag_pct
        self.scaler = RobustScaler()
        self.model = IsolationForest(n_estimators=400, random_state=seed, n_jobs=-1)
        self.threshold = None
        self.features: list[str] = []

    def fit(self, feats: pd.DataFrame):
        self.features = anomaly_features(feats.columns)
        X = self.scaler.fit_transform(feats[self.features])
        self.model.fit(X)
        s = -self.model.score_samples(X)
        self.threshold = float(np.percentile(s, 100 - self.flag_pct))
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(self.scaler.transform(feats[self.features]))

    def flag(self, feats: pd.DataFrame) -> np.ndarray:
        return self.score(feats) > self.threshold

    def top_drivers(self, feats: pd.DataFrame, k: int = 2) -> list[str]:
        """Features that contributed most to the anomaly flag (largest deviation from reference first)."""
        z = np.abs(self.scaler.transform(feats[self.features]))
        names = np.array(self.features)
        return [", ".join(names[np.argsort(-row)[:k]]) for row in z]


class FaultClassifier:
    def __init__(self, seed: int = 0):
        self.model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=seed
        )
        self.features = None

    def fit(self, feats: pd.DataFrame, labels: pd.Series):
        self.features = list(feats.columns)
        self.model.fit(feats[self.features], labels)
        return self

    def predict(self, feats: pd.DataFrame):
        proba = self.model.predict_proba(feats[self.features])
        cls = self.model.classes_[proba.argmax(1)]
        return cls, proba.max(1)


class RetestRecoveryModel:
    def __init__(self, skip_below: float = 0.2, seed: int = 0):
        self.skip_below = skip_below
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed)

    def fit(self, rt: pd.DataFrame):
        self.model.fit(rt[RETEST_FEATURES], rt["retest_recovered"].astype(int))
        return self

    def predict_proba(self, rt: pd.DataFrame) -> np.ndarray:
        if rt.empty:
            return np.array([])
        return self.model.predict_proba(rt[RETEST_FEATURES])[:, 1]


# ---- Simple-rule baselines (to check whether AI beats rules) ---------------
RULE_DESC = {
    "anomaly_worst": "Flag the same number of units, highest worst-case EVM first",
    "anomaly_axisdiff": "Flag the same number of units, largest EVM spread between beam states first",
    "cause": "Classify by fail reason (power high -> bias high, power low -> bias low, "
             "EIRP not reached -> steered gain shortfall, fails only on high-LO channels -> LO spur, "
             "fails on one steered axis only -> scan-axis degradation)",
    "retest": "Skip if the same unit/beam has >= 5 Retest points and >= 80% of them are EIRP-low",
}


def rule_cause(units: pd.DataFrame, steered=("AZ30", "EL30")) -> np.ndarray:
    out = np.full(len(units), "none", dtype=object)
    fail = (units["grade"] == "Fail").to_numpy()
    r = units["fail_reasons"].fillna("").to_numpy()
    lo = units["fail_min_lo_pos"].to_numpy(float)
    fb = units["fail_beams"].fillna("").to_numpy()
    for i in np.flatnonzero(fail):
        if "POWER_HIGH" in r[i]:
            out[i] = "bias_high"
        elif "POWER_LOW" in r[i]:
            out[i] = "bias_low"
        elif "EIRP_UNREACHABLE" in r[i] or "RETEST_SKIPPED_AI" in r[i]:
            out[i] = "scan_gain_short"
        elif lo[i] >= HIGH_LO_POS:
            out[i] = "lo_spur"
        elif fb[i] in steered:          # the only failing beam is one steered beam
            out[i] = "scan_degraded"
    return out


def rule_retest_skip(rt: pd.DataFrame) -> np.ndarray:
    return ((rt["unit_beam_n_retest"] >= 5) & (rt["unit_beam_eirp_low_share"] >= 0.8)).to_numpy()


def _topk(score: np.ndarray, k: int) -> np.ndarray:
    flag = np.zeros(len(score), bool)
    if k > 0:
        flag[np.argsort(-score)[:k]] = True
    return flag


def _pr(truth: np.ndarray, flag: np.ndarray):
    tp = (truth & flag).sum()
    return tp / max(flag.sum(), 1), tp / max(truth.sum(), 1)


def compare_anomaly(is_fault, ai_flag, worst_evm, axisdiff, labels=None) -> dict:
    k = int(ai_flag.sum())
    out = {"k": k, "n_hidden": int(is_fault.sum()), "base_rate": float(is_fault.mean())}
    flags = {"ai": ai_flag, "rule_worst": _topk(worst_evm, k), "rule_axisdiff": _topk(axisdiff, k)}
    for name, flag in flags.items():
        p, r = _pr(is_fault, flag)
        out[name] = {"precision": float(p), "recall": float(r), "found": int((is_fault & flag).sum())}
    if labels is not None:
        d = pd.DataFrame({"type": labels, **flags})
        d = d[d["type"] != "none"]
        bt = d.groupby("type")[list(flags)].sum()
        bt.insert(0, "total", d.groupby("type").size())
        out["by_type"] = bt
    return out


def compare_retest(unrecoverable: np.ndarray, retests_if_done: np.ndarray, ai_skip, rule_skip) -> dict:
    out = {"n": int(len(unrecoverable)), "n_unrecoverable": int(unrecoverable.sum())}
    for name, skip in [("ai", ai_skip), ("rule", rule_skip)]:
        out[name] = {
            "skip": int(skip.sum()),
            "caught": int((skip & unrecoverable).sum()),
            "wrong": int((skip & ~unrecoverable).sum()),
            "saved": int(retests_if_done[skip].sum()),
        }
    out["total_retests"] = int(retests_if_done.sum())
    return out


# ---- Training + validation (scored against the synthetic ground truth) -----
def train_all(units: pd.DataFrame, feats: pd.DataFrame, truth: pd.DataFrame, rt: pd.DataFrame, seed: int = 0,
              flag_pct: float = 2.0, skip_below: float = 0.2, steered=("AZ30", "EL30")):
    lab = truth.assign(serial=truth["serial"].astype(str)).set_index("serial").reindex(feats.index)["fault_type"]
    u = units.set_index("serial").reindex(feats.index)
    metrics = {}

    # 1) Anomaly detection - trained and scored on spec-passing (Pass/Marginal) units only
    passed = u["grade"].isin(["Pass", "Marginal"]).to_numpy()
    am = AnomalyModel(flag_pct=flag_pct, seed=seed).fit(feats[passed])
    flag = am.flag(feats[passed])
    is_fault = (lab[passed] != "none").to_numpy()
    cmp_a = compare_anomaly(is_fault, flag, u.loc[passed, "worst_evm_pct"].to_numpy(float),
                            feats.loc[passed, "evm_beam_spread"].to_numpy(float),
                            labels=lab[passed].to_numpy())
    metrics["anomaly"] = {
        "n_passed_units": int(passed.sum()),
        "n_flagged": int(flag.sum()),
        "n_hidden_faults": int(is_fault.sum()),
        "precision": cmp_a["ai"]["precision"],
        "recall": cmp_a["ai"]["recall"],
        "base_rate": cmp_a["base_rate"],
        "by_type": pd.crosstab(lab[passed].to_numpy(), flag, rownames=["fault"], colnames=["flagged"]),
        "compare": cmp_a,
    }

    # 2) Cause classification - 80/20 split
    idx = np.arange(len(feats))
    tr_i, te_i = train_test_split(idx, test_size=0.2, stratify=lab.to_numpy(), random_state=seed)
    fc = FaultClassifier(seed=seed).fit(feats.iloc[tr_i], lab.iloc[tr_i])
    pred, _ = fc.predict(feats.iloc[te_i])
    yte = lab.iloc[te_i].to_numpy()
    labels = sorted(lab.unique())
    te_fail = (u["grade"].iloc[te_i] == "Fail").to_numpy()
    rc = rule_cause(u.iloc[te_i].reset_index(), steered)
    metrics["fault"] = {
        "report": classification_report(yte, pred, output_dict=True, zero_division=0),
        "confusion": pd.DataFrame(confusion_matrix(yte, pred, labels=labels), index=labels, columns=labels),
        "n_test": int(len(yte)),
        "compare": {
            "n_fail": int(te_fail.sum()),
            "ai_acc": float((pred[te_fail] == yte[te_fail]).mean()) if te_fail.any() else float("nan"),
            "rule_acc": float((rc[te_fail] == yte[te_fail]).mean()) if te_fail.any() else float("nan"),
        },
    }
    fc = FaultClassifier(seed=seed).fit(feats, lab)  # refit on all data for deployment

    # 3) Retest recovery - split by unit (so points of one unit never land on both sides)
    rt = rt[rt["retest_recovered"].notna()]
    ser = np.asarray(rt["serial"].astype(str).unique(), dtype=object)
    s_tr, s_te = train_test_split(ser, test_size=0.25, random_state=seed)
    rs = rt["serial"].astype(str)
    tr, te = rt[rs.isin(s_tr).to_numpy()], rt[rs.isin(s_te).to_numpy()]
    rm = RetestRecoveryModel(skip_below=skip_below, seed=seed).fit(tr)
    pr = rm.predict_proba(te)
    y = te["retest_recovered"].astype(int).to_numpy()
    skip = pr < rm.skip_below
    cmp_r = compare_retest(y == 0, te["retests_done"].to_numpy(int), skip, rule_retest_skip(te))
    metrics["retest"] = {
        "n_test_points": int(len(te)),
        "auc": float(roc_auc_score(y, pr)) if len(np.unique(y)) > 1 else float("nan"),
        "recovery_rate": float(y.mean()),
        "n_skip": cmp_r["ai"]["skip"],
        "skip_wrong": cmp_r["ai"]["wrong"],
        "retests_total": cmp_r["total_retests"],
        "retests_saved": cmp_r["ai"]["saved"],
        "compare": cmp_r,
    }
    rm = RetestRecoveryModel(skip_below=skip_below, seed=seed).fit(rt)
    return am, fc, rm, metrics
