"""Command line.

  # Batch 1 (before AI): generate -> process with rules + train AI
  python -m eta.cli generate --units 50000 --seed 42 --start 2026-09-01 --prefix SN --out data/batch1 \\
                             --drift-station ST3 --drift-start 2026-11-02 --drift-end 2026-11-15
  python -m eta.cli train    --data data/batch1 --out reports/batch1_before

  # Batch 2 (after AI): generate -> process with AI + comparison report
  python -m eta.cli generate --units 50000 --seed 7 --start 2026-12-01 --prefix NW --out data/batch2 \\
                             --drift-station ST2 --drift-start 2027-01-18 --drift-end 2027-01-31
  python -m eta.cli judge    --input data/batch2 --truth data/batch2/truth.csv --out reports/batch2_after \\
                             --comparison reports/comparison.html

  python -m eta.cli demo     # all 4 steps above in one go (add --no-pdf to skip PDFs)

  # PDF: train and judge also save a PDF next to each HTML report (turn off with --no-pdf)
  python -m eta.cli pdf --input reports/report_all.html     # convert an existing HTML report to PDF

Real data: judge --input <CSV/Parquet> (without --truth). --mode rule runs rules only, no AI.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .config import load_spec
from .judge import kpis, run_judgement
from .pipeline import judge, train
from .pdf import find_browser, html_to_pdf
from .simulate import SimParams, simulate

ROOT = Path(__file__).resolve().parent.parent


def read_meas(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():
        path = path / "measurements.parquet"
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    dt = {"serial": "category", "lot": "category", "test_date": "category", "station": "category",
          "plan": "category", "beam": "category", "attempt": "int8"}
    df = pd.read_csv(path, dtype=dt)
    for c in ["eirp_dbm", "vsupply_v", "current_a", "power_w", "evm_pct", "if_mhz", "rf_mhz", "lo_mhz", "temp_c",
              "az_deg", "el_deg"]:
        if c in df:
            df[c] = df[c].astype("float32")
    if "power_w" not in df and {"vsupply_v", "current_a"} <= set(df.columns):
        df["power_w"] = (df["vsupply_v"] * df["current_a"]).astype("float32")  # power = voltage x current
    return df


def cmd_generate(a, spec):
    t = time.time()
    prm = SimParams(drift_station=None if a.drift_station.lower() == "none" else a.drift_station,
                    drift_start=a.drift_start, drift_end=a.drift_end)
    meas, truth = simulate(spec, n_units=a.units, seed=a.seed, start_date=a.start, days=a.days,
                           serial_prefix=a.prefix, first_only=a.first_only, params=prm)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meas.to_parquet(out / "measurements.parquet", index=False)
    # sample CSV for checking the format (first 20 units)
    first20 = meas["serial"].cat.categories[:20]
    meas[meas["serial"].isin(first20)].to_csv(out / "sample_measurements.csv", index=False)
    if a.csv:
        meas.to_csv(out / "measurements.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    print(f"[generate] {a.units:,} units · {len(meas):,} rows → {out}  ({time.time() - t:.1f}s)")


def export_pdfs(paths, enabled=True):
    """Export HTML reports to PDF (uses Chrome/Edge)."""
    if not enabled:
        return
    browser = find_browser()
    for p in paths:
        if p is None:
            continue
        p = Path(p)
        if not p.exists():
            continue
        t = time.time()
        out = html_to_pdf(p, browser=browser)
        if out:
            print(f"  [pdf] {out}  ({time.time() - t:.1f}s)")
        elif browser is None:
            return  # print the hint only once


def cmd_pdf(a, spec):
    out = html_to_pdf(Path(a.input), Path(a.output) if a.output else None)
    if out:
        print(f"[pdf] {out}")


def cmd_train(a, spec):
    t = time.time()
    d = Path(a.data)
    truth = pd.read_csv(d / "truth.csv")
    R, m, summ = train(read_meas(d), truth, spec, Path(a.models), Path(a.out), label=a.label)
    an, rt, fc = m["anomaly"], m["retest"], m["fault"]["compare"]
    print(f"[train] {summ['n_units']:,} units · final yield {summ['final_yield']:.2%} · FPY {summ['fpy']:.2%} · "
          f"Fail {summ['n_fail']:,} · retests {summ['retests_performed']:,} ({time.time() - t:.1f}s)")
    ac = an["compare"]
    print(f"  Anomaly detection: precision {an['precision']:.1%}, recall {an['recall']:.1%} (base rate {an['base_rate']:.1%}) | "
          f"rule (worst EVM) {ac['rule_worst']['precision']:.1%}, rule (beam spread) {ac['rule_axisdiff']['precision']:.1%}")
    print(f"  Cause classification: macro F1 {m['fault']['report']['macro avg']['f1-score']:.3f}, "
          f"accuracy on failed units AI {fc['ai_acc']:.1%} vs rule {fc['rule_acc']:.1%}")
    rc = rt["compare"]
    print(f"  Retest prediction: AUC {rt['auc']:.3f}, saved AI {rc['ai']['saved']}/{rc['total_retests']} "
          f"(wrong {rc['ai']['wrong']}) vs rule {rc['rule']['saved']} (wrong {rc['rule']['wrong']})")
    print(f"  models → {a.models} · report → {a.out}/report.html")
    export_pdfs([Path(a.out) / "report.html"], not a.no_pdf)


def cmd_judge(a, spec):
    t = time.time()
    truth = pd.read_csv(a.truth) if a.truth else None
    comp = Path(a.comparison) if a.comparison else None
    comb = Path(a.combined) if a.combined else None
    R, s = judge(read_meas(Path(a.input)), spec, Path(a.models), Path(a.out), mode=a.mode, truth=truth,
                 label=a.label, comparison_path=comp, combined_path=comb, before_report=Path(a.before_report))
    print(f"[judge:{a.mode}] {s['n_units']:,} units · final yield {s['final_yield']:.2%} · FPY {s['fpy']:.2%} · "
          f"Fail {s['n_fail']:,} · retests {s['retests_performed']:,} ({time.time() - t:.1f}s)")
    if a.mode == "ai":
        if s["retests_saved"]:
            print(f"  AI skipped {s['ai_skipped_points']:,} retest points ({s['retests_saved']:,} retests saved)")
        else:
            print(f"  AI recommends skipping {s['ai_skipped_points']:,} retest points (pre-retest data)")
        if "cf" in s:
            print(f"  Reference - without AI: final yield {s['cf']['final_yield']:.2%}, retests {s['cf']['retests_performed']:,}")
    print(f"  results → {a.out}/" + (f" · comparison → {comp}" if comp and comp.exists() else "")
          + (f" · combined → {comb}" if comb and comb.exists() else ""))
    export_pdfs([Path(a.out) / "report.html", comp, comb], not a.no_pdf)


def main(argv=None):
    p = argparse.ArgumentParser(prog="eta", description="RF ProdTest AI")
    p.add_argument("--spec", default=None, help="spec file (default config/spec.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate synthetic measurement data")
    g.add_argument("--units", type=int, default=50_000)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--start", default="2026-09-01")
    g.add_argument("--days", type=int, default=90)
    g.add_argument("--prefix", default="SN")
    g.add_argument("--first-only", action="store_true", help="first tests only (state before retests)")
    g.add_argument("--csv", action="store_true", help="also save the full CSV (50k units ≈ 500 MB)")
    g.add_argument("--drift-station", default="none", help="station to drift (default none = no drift)")
    g.add_argument("--drift-start", default="2026-10-31")
    g.add_argument("--drift-end", default=None)
    g.add_argument("--out", default=str(ROOT / "data" / "batch1"))

    t = sub.add_parser("train", help="batch 1: process with rules + train AI models")
    t.add_argument("--data", default=str(ROOT / "data" / "batch1"))
    t.add_argument("--models", default=str(ROOT / "models"))
    t.add_argument("--out", default=str(ROOT / "reports" / "batch1_before"))
    t.add_argument("--label", default="Batch 1 — before AI")
    t.add_argument("--no-pdf", action="store_true", help="turn off PDF export")

    j = sub.add_parser("judge", help="judge new measurement data")
    j.add_argument("--input", required=True, help="CSV, Parquet, or a folder containing measurements.parquet")
    j.add_argument("--truth", default=None, help="(synthetic data only) ground-truth file -> score AI vs rules")
    j.add_argument("--models", default=str(ROOT / "models"))
    j.add_argument("--out", default=str(ROOT / "reports" / "batch2_after"))
    j.add_argument("--mode", choices=["ai", "rule"], default="ai", help="ai: rules + AI, rule: rules only")
    j.add_argument("--label", default="Batch 2 — after AI")
    j.add_argument("--comparison", default=None, help="(with --truth) path of the before/after comparison report")
    j.add_argument("--combined", default=None, help="(with --comparison) path of the combined report: summary + comparison + batch 1 + batch 2")
    j.add_argument("--before-report", default=str(ROOT / "reports" / "batch1_before" / "report.html"))
    j.add_argument("--no-pdf", action="store_true", help="turn off PDF export")

    q = sub.add_parser("pdf", help="export an HTML report to PDF (needs Chrome/Edge)")
    q.add_argument("--input", required=True, help="HTML file")
    q.add_argument("--output", default=None, help="PDF path (default: same name, .pdf)")

    d = sub.add_parser("demo", help="run everything: generate -> train -> generate new batch -> judge")
    d.add_argument("--no-pdf", action="store_true", help="turn off PDF export")

    a = p.parse_args(argv)
    spec = load_spec(a.spec)
    if a.cmd != "demo" and argv is None:
        print(f"[spec] {spec.source}")
    if a.cmd == "generate":
        cmd_generate(a, spec)
    elif a.cmd == "train":
        cmd_train(a, spec)
    elif a.cmd == "judge":
        cmd_judge(a, spec)
    elif a.cmd == "pdf":
        cmd_pdf(a, spec)
    elif a.cmd == "demo":
        print(f"[spec] {spec.source}")
        pre = ["--spec", a.spec] if a.spec else []
        nopdf = ["--no-pdf"] if a.no_pdf else []
        main(pre + ["generate", "--units", "50000", "--seed", "42", "--start", "2026-09-01", "--days", "90",
              "--prefix", "SN", "--out", str(ROOT / "data" / "batch1"),
              "--drift-station", "ST3", "--drift-start", "2026-11-02", "--drift-end", "2026-11-15"])
        main(pre + ["train"] + nopdf)
        main(pre + ["generate", "--units", "50000", "--seed", "7", "--start", "2026-12-01", "--days", "90",
              "--prefix", "NW", "--out", str(ROOT / "data" / "batch2"),
              "--drift-station", "ST2", "--drift-start", "2027-01-18", "--drift-end", "2027-01-31"])
        main(pre + ["judge", "--input", str(ROOT / "data" / "batch2"), "--truth", str(ROOT / "data" / "batch2" / "truth.csv"),
              "--comparison", str(ROOT / "reports" / "comparison.html"),
              "--combined", str(ROOT / "reports" / "report_all.html")] + nopdf)


if __name__ == "__main__":
    main()
