# RF ProdTest AI — production test judgement + AI analysis for RF modules

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rf-mfgtest-ai.streamlit.app) [![tests](https://github.com/every1320/rf-prodtest-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/every1320/rf-prodtest-ai/actions/workflows/tests.yml)

**Live demo:** <https://rf-mfgtest-ai.streamlit.app>. Build a synthetic production lot and compare rules only vs rules + AI on the same lot, inspect any unit, or upload your own CSV. No install needed. On first start the models train for about 15 s.

A tool that takes production test data (EIRP, EVM, DC power) from a **synthetic production scenario** — a
5G NR FR2 (n260, 37–40 GHz) phased-array transmit module — **judges it with rules**, then uses **AI to skip
hopeless retests, screen hidden faults and classify fail causes**, and writes HTML/PDF reports.
It compares 50,000 units before AI with 50,000 units after AI to show, in numbers, **what AI improves and
what it does not**.

![Before/after AI summary](docs/summary.png)

📄 Sample reports: [Combined report (PDF)](docs/report_all.pdf) · [Before/after comparison (PDF)](docs/comparison.pdf) · [Combined report (HTML)](docs/report_all.html)

> **All data is synthetic**, generated from a physical model. The channel plan, EIRP and power limits are
> example values. Only the EVM limit follows a public standard (3GPP TS 38.104, 256QAM 3.5%).

---

## Results (batch 1: 50k units before AI / batch 2: 50k units after AI)

| Metric | Batch 1 · before AI | Batch 2 · no AI | Batch 2 · with AI | Batch 2 · simple rules instead of AI |
|---|---|---|---|---|
| Final yield | 93.01% | 93.18% | 93.18% | 93.18% |
| FPY (first-pass yield) | 88.59% | 88.83% | 88.83% | 88.83% |
| Retests performed | 9,385 | 9,086 | **2,618** | 2,611 |
| Points skipped by mistake (would have recovered) | – | – | **0** | 4 |
| Hidden faults shipped (spec-passing faulty units) | 1,135 | 1,153 | 645 | **557** (but finds 0 of 50 LO spurs; AI finds 21) |
| Automatic fail-cause classification | none (all to FA) | none | **99.6% accuracy** | 95.3% |

The simple rules are one-line baselines written by someone who already knows the fault symptoms. Hidden faults: "EVM spread between
beam states", flagging the same 922 units as the AI.

The AI effect is measured on the same batch 2, processed once without AI and once with AI
(this removes batch-to-batch differences).

- ✅ **Improved with AI**: **71% fewer retests** (about 54 h, assuming 30 s per point) · **44% fewer hidden faults shipped** · automatic fail-cause classification
- ⚖️ **Improved by AI beyond simple rules**: cause classification (99.6% vs 95.3%), no wrong retest skips (0 vs 4) and LO-spur faults (21 vs 0 of 50). For the retest count and the total of hidden faults, a simple rule does as well or better
- ➖ **Not improved by AI**: final yield, FPY, Cpk (yield is set by design and process), equipment drift detection (a rule, not AI)
- ⚠️ **AI costs**: 414 false-alarm units sent to extra inspection; 0 wrong retest skips here (real data may produce some)
- 🔍 **Honest limits**: the fault symptoms in synthetic data were designed in advance, so **a well-written simple rule performs about as well**
  (e.g. the "EVM spread between beam states" rule reaches 64.6% anomaly precision vs 55.1% for the AI, but it misses every LO spur,
  because a spur looks the same on all beams). The reports score every AI result side by side with simple rules.

![EVM by channel × beam and EVM vs LO — LO-spur faults missed when only the center channel is tested](docs/evm_vs_lo.png)

---

## What it does

```
Test CSV ─▶ Rule judgement ─▶ Features ─▶ 3 AI models ─▶ HTML/PDF reports + CSV
            (Pass/Marginal/   (45 points/    ① Retest recovery prediction → skip retest
             Fail/Retest)      unit → ~30)   ② Anomaly detection (hidden faults in spec-passing units)
                                             ③ Fail-cause classification (FA priority)
```

- 1 unit = 15 channels (400 MHz × 7 + 100 MHz × 8, fixed 9 GHz IF, tuned LO) × 3 beam states (boresight B0, azimuth 30° AZ30, elevation 30° EL30) = **45 points**
- Each point records EIRP, EVM, voltage, current and power (= voltage × current)
- **Pass/fail is decided by rules, not AI.** It is fully determined by the spec and must be traceable and auditable.
  AI helps with the decisions that come after judgement: whether to retest, whether to inspect further, and where to start failure analysis.

### Judgement rules

| Item | Limit | Result |
|---|---|---|
| EIRP | outside 43 ± 0.5 dBm (example) | **Retest** (measurement invalid) |
| Power (per beam state, 9 V) | outside 18.0–21.5 W (example) | Fail |
| EVM (5G NR 256QAM) | ≤ 3.15% (90% of the limit) | Pass (Bin 1) |
| | > 3.15% and ≤ 3.5% | Marginal (Bin 2) |
| | > 3.5% (3GPP TS 38.104 256QAM limit) | Fail (Bin 9) |

- Retest: only that channel/beam is retested, up to 2 times; if EIRP is still out of window the point fails (a product defect such as gain shortfall when steered)
- Unit grade = worst of its 45 points (Fail > Retest > Marginal > Pass); a unit with missing points is Retest
- Limits are inclusive; values are rounded before comparison so float32 storage error (e.g. 28.7 → 28.70000076) never flips a result
- Station monitoring: alert when the Retest rate over the whole period or **in any week** exceeds 2× the average (catches short equipment drift). A weekly alert also needs a statistically clear excess of units with retests (z > 4), so small lots do not raise alerts on random noise

### The three AI models

| Model | Method | Input | Output |
|---|---|---|---|
| Retest recovery prediction | Gradient Boosting | first-test information only (EIRP offset, Retest pattern on the same unit/beam, steered or not, station state, …) | recovery probability < 20% → skip retest, send to analysis |
| Anomaly detection | Isolation Forest (unsupervised) | residuals vs the normal population (differences between beam states, steering degradation, LO / bandwidth / band-edge dependence, power) | flag the top 2% of spec-passing units → extra inspection |
| Fail-cause classification | Gradient Boosting | ~30 unit-level features | 7 classes (bias high/low, LO spur, scan-axis degradation, gain shortfall when steered, …) |

---

## Web demo
An interactive version runs in the browser: build a synthetic production lot, see rules-only vs rules + AI on the same lot
(retests, hidden faults shipped, fail-cause accuracy, station drift), inspect any unit's EVM by channel and beam, or upload
your own measurement CSV.
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
At start-up the three AI models are trained once (about 15 s) on a separate 8,000-unit synthetic batch, so no model files are
needed. Numbers differ slightly from the 50k-unit study below.

## Quick start

```bash
git clone https://github.com/every1320/rf-prodtest-ai.git
cd rf-prodtest-ai
pip install -r requirements.txt
python -m eta.cli demo        # about 1-2 min, peak memory about 1.8 GB, free libraries only
```

| Step | What happens | Output |
|---|---|---|
| 1 | Generate batch 1 (50k units, Sep–Nov 2026, 2-week drift on station ST3) | `data/batch1/` |
| 2 | Process batch 1 with rules + train the AI (**before AI**) | `reports/batch1_before/`, `models/` |
| 3 | Generate batch 2 (50k units, Dec 2026–Feb 2027, 2-week drift on station ST2) | `data/batch2/` |
| 4 | Process batch 2 with rules + AI (**after AI**), build comparison and combined reports | `reports/batch2_after/`, `reports/report_all.html/.pdf` |

PDFs are created automatically with the Chrome or Edge already on the PC (Edge ships with Windows).
Turn this off with `--no-pdf` (for example `python -m eta.cli demo --no-pdf`); convert an existing HTML report with `python -m eta.cli pdf --input reports/report_all.html`.

### Using your own data and spec

```bash
python -m eta.cli judge --input my_lot.csv --out reports/my_lot                  # rules + AI
python -m eta.cli judge --input my_lot.csv --out reports/my_lot --mode rule      # rules only
```

- Input format: see `data/batch1/sample_measurements.csv` (created by demo) — one row = one measurement of one channel/beam; retests are `attempt` 2 and 3
- Limits, channel table and beam states live in `config/spec.yaml`. Frequency-dependent logic uses normalized positions, so it keeps working when the channel table changes.
- A private spec can go in `config/spec.local.yaml` (gitignored) and is picked up automatically.
  Precedence: `--spec` > env `ETA_SPEC` > `config/spec.local.yaml` > `config/spec.yaml`

---

## Synthetic data model

`EVM = √(floor² + phase noise(LO)² + bandwidth² + band-edge flatness² + PA compression(EIRP, bias, steering)² + spur²)`

Steered beams are driven harder to compensate for scan loss, so they show slightly more compression and power and less gain headroom.
The faults below are injected and the ground truth is saved separately (`truth.csv`); the model is calibrated for about 93% final yield and about 88% FPY.

| Fault type | Rate | Symptom |
|---|---|---|
| scan_degraded | 2.2% | EVM rises on one steering axis only (AZ or EL) — **missed if only boresight (B0) is tested** |
| lo_spur | 1.8% | EVM rises on high-LO channels only — **missed if only the center channel is tested** |
| bias_high / bias_low | 1.4% each | power above / below its limit |
| scan_gain_short | 1.1% | EIRP not reached on upper-RF channels of one steering axis → repeated Retest |
| scan_imbalance_mild | 1.2% | within spec, but one steering axis slightly worse (latent fault) |
| station drift | chosen period | wider EIRP setting spread → higher Retest rate |

---

## Verification

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests        # 30 tests (limits, float32 rounding, Retest flow, AI skip, missing points / config errors, PDF)
python tests/check_outputs.py    # recomputes the demo results independently from the raw data and compares
```

`check_outputs.py` re-implements the judgement rules without using the tool code and checks, for 2.25 million points per batch,
the point and unit results, FPY, the key numbers in the batch and comparison reports, P = V × I, and that no unnecessary retests exist.
The same seed always produces the same data, and judging without the ground-truth file gives the same results.

## Layout

```
config/spec.yaml     synthetic-scenario limits, channel table, beam states (no limits hard-coded in the code)
eta/freq_plan.py     channels, measurement slots (channel × beam), normalized positions, config checks (LO = RF − IF)
eta/simulate.py      synthetic data generator (physical model, fault injection, drift periods)
eta/judge.py         rule judgement, Retest resolution, AI retest skip, KPIs, Cpk, station monitoring
eta/features.py      unit-level and Retest-point features (numpy matrices)
eta/models.py        3 AI models + simple-rule baselines + side-by-side scoring
eta/pipeline.py      rule / AI processing flow, batch summary
eta/report.py        HTML reports (batch, comparison, combined) and charts
eta/pdf.py           PDF export via Chrome/Edge
eta/cli.py           generate / train / judge / pdf / demo
tests/               unit tests, independent output check
docs/                sample reports and images
```

Memory: strings are categorical, values float32, points are grouped by integer keys, and features are (unit × point) matrices,
so 2 batches of 50,000 units run on an ordinary laptop.

## Limits

- Everything is based on synthetic data. The AI advantage — catching unanticipated patterns with one model — must be re-validated with real measurements and real FA results.
- "Hidden faults shipped" can only be counted with ground truth. In production, use field returns and reliability test results instead.
- Retest time is converted with the assumed value in `config/spec.yaml` (30 s per point).

## How AI was used

The code and most of the text were written with an AI coding assistant (Claude). My part was:

- choosing the topic and setting the requirements and specifications
- setting the production test conditions from my hands-on RF experience
- reviewing the results and deciding what to change
- running and testing the program and the demo

## License
Code is released under the [MIT License](LICENSE).
