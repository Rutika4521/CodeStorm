# AI Defense Lab for Payment Security

> A closed-loop, red-team/blue-team AI system that discovers emerging GenAI payment fraud, generates controlled synthetic attack scenarios, and evaluates detection methods.
>
> **Team Codestorm**

---

## Run the project

Run these commands from a terminal. Python **3.11 or newer** is required.

### Linux / macOS

```bash
# 1. Enter the repository
cd CodeStorm-main

# 2. Create and activate an isolated environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install all project dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Verify the installation and bundled official evidence. The first command
#    automatically restores the compressed official dataset and verifies SHA-256.
python -m pytest -q
python -m fraud_detection.demo_rehearsal

# 5. Rebuild the source-linked 10k Fast Demo asset when the official run changes
python -m fraud_detection.prepare_demo_assets --rows 10000 --seed 42

# 6. Start the dashboard
streamlit run app.py
```

Open **http://localhost:8501**. Stop the dashboard with **Ctrl+C**.

### Windows PowerShell

```powershell
cd CodeStorm-main
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m fraud_detection.demo_rehearsal
python -m fraud_detection.prepare_demo_assets --rows 10000 --seed 42
streamlit run app.py
```

### Optional benchmark and service commands

```bash
# Run, validate and promote a complete 150k Full Spectrum experiment
python -m fraud_detection.run_experiment --scenario full_spectrum --seed 42 --promote

# Benchmark the currently promoted scoring service
python -m fraud_detection.benchmark_service \
  --requests 10000 --concurrency 4 --warmup 500 --executor process

# Run the authenticated scoring API (set secrets first)
export FRAUD_API_KEY='replace-with-scoring-secret'
export FRAUD_ADMIN_KEY='replace-with-separate-admin-secret'
uvicorn fraud_detection.api:app --workers 1 --host 0.0.0.0 --port 8000
```

The Attack Simulator and Closed Loop open in **Offline Benchmark** mode by
default. Switch explicitly to **Fast Demo** when a short jury rehearsal is
needed. Heavy operations run as background jobs; keep the dashboard open or
reattach through **Background Jobs / Recovery**.

---

## Submission at a glance

| Hackathon requirement | Project evidence |
|:--|:--|
| Identify | 40 researched and executable vectors across 10 payment-fraud categories, with evidence maturity, geography, rails and 24 numbered sources |
| Generate | 14 reusable agent families, 40 distinct vector specifications, stateful campaigns, Poisson timing, Zipf merchant concentration and mutation policies |
| Defend | Campaign-disjoint transaction/behavioral ensemble plus asynchronous content and document inspection |
| Closed loop | Detection gaps change vector weights and mutation parameters; calibration and fresh challenges select candidates, then an untouched audit is reported once |
| Walkthrough | [`Word`](AI_Defense_Lab_Hackathon_Walkthrough.docx) · [`PDF`](AI_Defense_Lab_Hackathon_Walkthrough.pdf) |
| Web prototype | `streamlit run app.py` |
| Official evidence | `runs/official.json` is the single atomic pointer to the current promoted run |

The official synthetic benchmark evaluates **all 40 vectors** in training,
calibration and final test. Every vector has at least 25 training campaigns,
10 calibration campaigns, 10 final-test campaigns, and 57 final-test fraud
rows, with zero campaign or customer-group overlap. Results are synthetic
stress-test evidence, not a claim of production-network validation.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        AI DEFENSE LAB                              │
│                                                                     │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────┐         │
│  │  IDENTIFY    │────▶│  GENERATE    │────▶│   DEFEND     │         │
│  │  40 attack   │     │  14 fraud    │     │  4-detector  │         │
│  │  vectors     │     │  agents      │     │  classifier  │         │
│  └─────────────┘     └──────────────┘     └──────┬───────┘         │
│                             ▲                      │                │
│                             │   Gap Analysis       │                │
│                             │  (False Negatives)   │                │
│                             └──────────────────────┘                │
│                               CLOSED-LOOP FEEDBACK                  │
└─────────────────────────────────────────────────────────────────────┘
```

## Three Pillars

### Pillar 1 — Identify (`genai_payment_fraud_landscape.md`)
Research landscape mapping **exactly 40 distinct GenAI-powered attack vectors** across 10 categories: Identity Layer, Social Engineering, Document Forgery, Card-Present, Card-Not-Present, Real-Time Rails, B2B Payments, Crypto, Meta-Attacks on AI, and Fraud Infrastructure. A numbered evidence register labels every vector as **Observed, Emerging, Plausible, or Speculative** and records its geography, rail/channel, publication date, and source URL.

### Pillar 2 — Generate (`fraud_sim/`)
A modular Python simulation framework with **14 stateful fraud agents** that generate multi-step attack campaigns with realistic statistical distributions:
- **40 identified / 40 executable / 14 agent families**. Each vector has a
  validated specification for preconditions, rail/channel, stages, amount,
  timing, entity graph, artifacts, evasion, and expected detection signals.
- Log-normal transaction amounts and ranked Zipf merchant selection
- Non-homogeneous Poisson arrivals with retail, payroll, B2B,
  card-present, and e-commerce hourly curves plus weekday/holiday seasonality
- Per-dataset statistical conformance report (`*.validation.json`) against the
  declared synthetic profiles (not an external real-payment certification)
- Automatic no-upload multi-reference fidelity report. ULB/Worldline (OpenML
  1597) checks card amount, hour and base-rate context; a non-identifying
  BankSim aggregate profile checks legitimate customer frequency, merchant
  concentration, inter-arrival time and receiver reuse. Official runs record
  provenance, access terms, hashes, timestamp coverage and predeclared
  KS/normalized-Wasserstein/Jensen-Shannon gates. BankSim is an **external
  synthetic structural reference**, not real payment data; ULB weekday is
  unavailable because its timestamps are elapsed seconds over only two days.
- Agents: Synthetic Identity Bust-out, Account Takeover, Card Testing, APP Scam, BEC Invoice, Mule Network, Fake Merchant, Check Fraud, Payroll Diversion, Pig Butchering, Deepfake CEO, NFC Relay, Friendly Fraud, Prompt Injection
- 4 preset scenarios: `real_world`, `rtp_stress_test`, `genai_emergence`,
  and the evaluation-grade `full_spectrum` benchmark
- Seeded randomness for full reproducibility

Here, simulation fidelity means measurable conformance to declared payment and
fraud-behaviour profiles: Zipf merchant concentration, rail-aware amount
distributions, non-homogeneous Poisson timing, weekday/holiday seasonality,
stateful campaigns, identity/account/device reuse, and adversarial edge cases.
The UI reports those checks automatically. It does not claim certification
against private production payment data.

### Pillar 3 — Defend (`fraud_detection/`)
A four-detector ensemble (XGBoost transaction model, TF-IDF content model,
document anomaly scorer, and behavioral anomaly model) with:
- Synchronous live-payment decisions calibrated from transaction and behavioral
  scores; content/document deep inspection is separately measured and routed to
  asynchronous review so simulated artifact availability cannot inflate the
  primary payment metric
- Robust feature engineering (no label leakage / anti-overfitting guardrails)
- 10,000 text and 6,000 document benchmark artifacts, balanced by modality,
  including urgent-invoice, genuine-executive, verified bank-change, and
  low-quality-scan hard negatives
- Content evaluation only on content-bearing rows and document evaluation only
  on document-bearing rows, with modality-specific confusion matrices
- OCR consistency, layout, MICR checksum, metadata, and image-frequency document
  features derived from raw measurements rather than generator anomaly labels
- Point-in-time velocity and entity-graph behavioral features with a supervised,
  class-balanced histogram gradient-boosting scorer trained only on the
  campaign-separated training partition. The API uses a persistent
  `BehavioralStateStore`, scores before committing the event, deduplicates by
  transaction ID, rejects out-of-order entity events, and is parity-tested
  against chronological batch features.
- Campaign/customer-disjoint evaluation splits with serialized leakage audits
- 65/15/20 train/calibration/final-test protocol; thresholds and ensemble
  weights are locked before the final test is scored
- Group-bootstrap 95% confidence intervals for final-test metrics
- PR-AUC as the primary metric (appropriate for imbalanced datasets)
- **Closed-loop adversarial feedback engine** (`closed_loop.py`): analyses defense gaps, re-weights attack generation, and applies a connected mutation policy to transaction amounts, timing, authentication, content urgency, account age, graph hops, and device/IP reuse. Every candidate retrains the transaction and behavioral detectors, chronologically replays calibration, relearns ensemble weights and threshold, and seals one immutable service bundle. Only a one-time final-audit `SUCCESS` is promotion-eligible; `MIXED` remains research evidence.

### Web Prototype (`app.py`)
A Streamlit dashboard with 4 interactive modules:
1. **Threat Intelligence Hub** — Visual taxonomy of 40 executable attack vectors
2. **Attack Simulator** — Configure & run scenarios, view generated datasets
3. **Defense Engine** — Train model, view metrics, score individual transactions
4. **Closed-Loop Dashboard** — Run adversarial feedback iterations, visualize improvement

Heavy simulation, training, closed-loop, and latency operations run as persistent
background process groups. Each has a job ID, atomic status, live log, progress,
validated result checkpoint, and cancellation cleanup. Restarting Streamlit does
not stop a job; use the sidebar **Background Jobs / Recovery** panel to reattach.
The participant-facing default is **Offline Benchmark** for both simulation and
closed-loop execution. A source-linked, campaign-complete 10,000-row **Fast
Demo** remains available for short rehearsals and is rejected if its manifest
does not match the promoted official run.

---

## 🚀 Quick Start reference

```bash
# 1. Clone the submitted public GitHub repository, then enter it
git clone https://github.com/SwarajPatil2318/Code_Storm_Mastercard_submission.git
cd CodeStorm-main

# 2. Create virtual environment and install dependencies
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt

# 3. Run the fast verification suite
python -m pytest -q
python -m fraud_detection.demo_rehearsal

# 4. Optional offline benchmark: generate, train, evaluate, verify, and promote
python -m fraud_detection.run_experiment --scenario full_spectrum --seed 42 --promote

# 5. Launch the web prototype (it loads only the promoted run)
streamlit run app.py
```

Add the deployed Streamlit URL to the hackathon write-up form when deployment
is complete.

---

## 📂 Project Structure

```
Codestorm/
├── app.py                              # Streamlit web prototype (4-tab dashboard)
├── demo_assets/
│   ├── fast_demo_10000.csv             # Campaign-complete precomputed demo
│   └── fast_demo_10000.manifest.json   # Official source/hash/coverage provenance
├── requirements.txt                    # Unified dependencies
├── README.md
├── AI_Defense_Lab_Hackathon_Walkthrough.docx # Required jury walkthrough
├── AI_Defense_Lab_Hackathon_Walkthrough.pdf  # Convenient read-only walkthrough
├── generate_walkthrough.py             # Rebuilds walkthrough from official evidence
├── .gitignore
├── genai_payment_fraud_landscape.md    # Pillar 1: 40 attack-vector research
│
├── fraud_sim/                          # Pillar 2: Attack simulation framework
│   ├── __init__.py
│   ├── config.py                       # Global config, seeds, enums
│   ├── main.py                         # CLI entry point
│   ├── vector_specs.py                 # 40 validated executable vector mechanics
│   ├── mutation.py                     # Closed-loop mutation policy + distribution audit
│   ├── fidelity.py                     # Standardized reference comparison
│   ├── reference_data/                 # Provenance policy + manifest template
│   ├── core/                           # Foundational generators
│   │   ├── identity.py                 # Synthetic identity factory
│   │   ├── merchant.py                 # Merchant pool generator
│   │   ├── card.py                     # Luhn-valid card number generator
│   │   ├── account.py                  # Bank account generator
│   │   ├── distributions.py            # Log-normal, Zipf distributions
│   │   └── temporal.py                 # Profile-based NHPP arrivals and seasonality
│   ├── generators/
│   │   ├── base.py                     # Transaction dataclass schema
│   │   └── legitimate.py               # Baseline legitimate generator
│   ├── agents/                         # 14 attack agents + base class
│   │   ├── base_agent.py
│   │   ├── synthetic_identity.py       # Synthetic ID bust-out
│   │   ├── account_takeover.py         # Credential ATO
│   │   ├── card_testing.py             # BIN attack + carding
│   │   ├── friendly_fraud.py           # Chargeback abuse
│   │   ├── mule_network.py             # Multi-hop money mule layering
│   │   ├── bec_invoice.py              # Business email compromise
│   │   ├── app_scam.py                 # Authorized push payment
│   │   ├── fake_merchant.py            # Triangulation fraud
│   │   ├── payroll_diversion.py        # HR portal phishing
│   │   ├── check_fraud.py              # AI-forged check deposit
│   │   ├── pig_butchering.py           # Romance/investment scam
│   │   ├── deepfake_ceo.py             # Deepfake executive wire fraud
│   │   ├── nfc_relay.py                # Ghost Tap NFC relay
│   │   └── prompt_injection.py         # LLM jailbreak in transaction memo
│   ├── scenarios/
│   │   ├── runner.py                   # Campaign orchestrator
│   │   └── presets.py                  # Pre-built scenario profiles
│   └── output/
│       ├── formatter.py                # CSV/JSONL exporters
│       └── statistics.py               # Dataset summary analytics
│
└── fraud_detection/                    # Pillar 3: AI/ML defense
    ├── __init__.py
    ├── train.py                        # XGBoost training pipeline
    ├── ensemble_train.py               # Calibrated four-detector evaluation
    ├── run_registry.py                 # Atomic run storage and official pointer
    ├── run_experiment.py               # Isolated end-to-end experiment runner
    ├── promote_run.py                  # Verified manual promotion CLI
    ├── inference.py                    # Real-time scoring engine
    ├── api.py                          # Authenticated HTTP/WebSocket service
    ├── monitoring.py                   # Latency/drift/action/feedback metrics + audit
    ├── benchmark_service.py            # Warm concurrent 10,000-request benchmark
    ├── job_manager.py                  # Persistent job IDs/status/log/cancellation
    ├── job_worker.py                   # Isolated heavy-task worker and cleanup
    ├── prepare_demo_assets.py          # Deterministic official demo sampler
    ├── feature_context.py              # Shared vectorized artifact parsing
    └── closed_loop.py                  # Adversarial feedback engine
│
└── runs/
    ├── official.json                   # Atomic pointer to the promoted run
    ├── jobs/<job-id>/                  # Request/status/log + validated job artifacts
    └── <timestamp>-<scenario>-<seed>/  # Immutable data/models/metrics/logs
```

---

## 📊 Detection Results

### Official same-simulator, campaign-disjoint live-streaming replay

| Metric | Value |
|:--|:--|
| PR-AUC | 0.99997 (95% CI: 0.99994–0.99999) |
| ROC-AUC | 1.00000 (95% CI: 0.99999–1.00000) |
| F1-Score | 0.99820 (95% CI: 0.99694–0.99926) |
| Precision | 0.99948 (95% CI: 0.99872–1.00000) |
| Recall / micro vector recall | 0.99692 (95% CI: 0.99437–0.99904) |
| Macro recall across 40 vectors | 0.99634 |
| Worst-vector recall | 0.95161 (friendly-fraud chargeback) |
| False-positive rate | 0.000067 (95% CI: 0.000000–0.000166) |

These are the immutable results resolved through `runs/official.json`, with the
dataset and source SHA-256 values recorded in that run's manifest. They come
from a fraud-vector-stratified, campaign/customer-disjoint 33,917-row final-test
split (3,893 fraud cases): TN=30,022, FP=2, FN=12, TP=3,881. Detector training uses 65% of the data,
ensemble weight/threshold calibration uses 15%, and the final 20% is evaluated
once with all settings locked. The recorded audit reports zero evaluation-group
overlap and zero fraud-campaign overlap across all three sets. All 40 executable
vectors occur in training, calibration, and final test; minima are 25/10/10
independent campaigns and 57 final-test fraud rows per vector. Per-vector recall uses campaign-bootstrap 95%
confidence intervals.
The final test is replayed one event at a time through the same
`BehavioralStateStore` contract used by the API. Its recorded batch/stream
parity audit covers all 33,917 rows with maximum absolute score delta **0.0**.
Resolve `runs/official.json`, then inspect that run's `metrics.json`,
`split_manifest.json`, and `manifest.json` for the complete evidence.

### Forty-vector final-test coverage

| Coverage measure | Official result |
|:--|--:|
| Vectors in training | 40 / 40 |
| Vectors in calibration | 40 / 40 |
| Vectors in final test | 40 / 40 |
| Minimum campaigns (train/calibration/final) | 25 / 10 / 10 |
| Minimum final-test rows per vector | 57 |
| Micro recall | 0.99692 |
| Macro vector recall | 0.99634 |
| Worst-vector recall | 0.95161 |
| Worst vector | Friendly-fraud chargeback |
| Fraud-campaign overlap | 0 |
| Customer/evaluation-group overlap | 0 |

Every vector includes a campaign-bootstrap 95% recall interval in
`metrics.json → ensemble → vector_evaluation → per_vector`.

Specialist metrics use their declared evaluation populations rather than the
entire transaction table. A separate template-independent, manually authored
audit records content F1 0.8947, precision 0.9444, recall 0.8500 and FPR 5.0%
on 40 artifacts (`[[19,1],[3,17]]`); document F1 is 0.8571, recall 0.7500 and
FPR 0% on 24 artifacts (`[[12,0],[3,9]]`). Thresholds were locked using a
disjoint calibration cohort. Behavioral F1 is 0.9956 with recall 0.9945 on all
33,917 final-test payments (`[[30022,2],[28,3865]]`). Generated-corpus and
manual-audit results are reported separately and are not production-bank claims.

### Independent-seed stability

Five complete runs from the preceding source snapshot (seeds 42–46) are
aggregated without best-seed selection in
`runs/evaluations/dcabcb2c3ed2-five-seed-summary.json`. This table is retained
as **historical stability evidence** and is not combined with the current
official point estimate; the current-source five-seed rerun remains outstanding.

| Metric | Mean | Standard deviation | Worst seed |
|:--|--:|--:|--:|
| F1 | 0.9882 | 0.0049 | 0.9807 |
| Precision | 0.9887 | 0.0037 | 0.9861 |
| Recall | 0.9877 | 0.0082 | 0.9753 |
| PR-AUC | 0.9988 | 0.0007 | 0.9977 |
| FPR | 0.00065 | 0.00021 | 0.00080 |
| Macro vector recall | 0.9878 | 0.0089 | 0.9739 |
| Worst-vector recall | 0.8549 | 0.1134 | 0.6571 |

This is still **same-simulator, campaign-disjoint** evidence. It demonstrates
seed stability, not generalization to an unknown bank or unseen fraud process.

### Out-of-simulator and ablation evidence

The locked official model is also evaluated after training on evidence that is
never used for model selection:

- A five-seed, manually authored challenge does not call `VectorSpec`, the
  scenario runner, mapping tables, or fraud agents. With independently supplied
  institution context it records mean F1 0.9494, recall 0.9500, precision
  0.9489, PR-AUC 0.9872 and FPR 0.00246. This is strong development evidence,
  but the cohort informed the current architecture and is not called an
  untouched external validation set.
- An intentionally severe generator-v3 transformation remaps fraud into
  legitimate amount quantiles, rotates rails, substitutes strong auth and
  removes device/IP reuse. Recall is 0.00054. This exposes the fact that payment
  fields alone cannot identify fraud made observationally identical to a
  legitimate authorization; the report declares the missing vendor-change,
  consortium, payroll-roster or post-transaction signals rather than hiding the
  failure. Its current recall is 0.00726 (macro vector recall 0.00964; worst
  vector 0.0), so the project still does not claim detection of fully
  camouflaged attacks when the required institution evidence is unavailable.
- Auxiliary leave-one-vector-out and leave-one-family-out evaluations remain
  below the predeclared claim bar: vector macro recall is 0.8429 (worst
  0.0820), while family macro recall is 0.7798 (worst 0.4186). The required
  unseen-family macro recall of 0.80 has not been met.
- Calibration-locked signal-removal results are: transaction-only F1 0.9873,
  behavioral-only F1 0.9940, no rail/MCC F1 0.9953, and no entity-reuse F1
  0.7871. The served model therefore still depends materially on point-in-time entity
  history, which the production API state-store contract must supply.

These limitations are first-class findings in the source-identical robustness
artifact
`runs/evaluations/20260830T175534Z-full_spectrum-42-robustness.json`. That run
has the same dataset SHA-256 and source-manifest SHA-256 as the current promoted
run. The findings prevent the same-simulator 0.9982 F1 from being presented as
out-of-network performance.

### Base-rate-adjusted operating scenarios

The official benchmark prevalence is 11.48%, so its 99.95% measured precision is
not a production precision claim. Holding the measured TPR/FPR fixed gives:

| Assumed fraud prevalence | Expected precision | False positives / 1M | Review/block volume / 1M |
|:--|--:|--:|--:|
| 0.10% | 93.74% | 67 | 1,063 |
| ULB 0.173% | 96.28% | 66 | 1,789 |
| 0.50% | 98.69% | 66 | 5,051 |
| 1.00% | 99.34% | 66 | 10,035 |

The benchmark Brier score is 0.00095. The artifact includes a 10-bin
reliability curve, Bayes prior-shift probabilities, expected false negatives,
review volume and an explicitly illustrative cost model. Institution-specific
outcomes are still required for deployment recalibration.

### Multi-reference fidelity boundary

The current official report passes every predeclared gate for the supported
dimensions. ULB card comparisons report amount KS 0.1798, hour KS 0.0680 and
fraud-rate distance 0.0236. The BankSim structural profile adds customer
frequency, merchant concentration, inter-arrival and receiver-reuse checks.
Production-like legitimate traffic, production base-rate context and the
deliberately oversampled red-team stress cohort are reported separately.
Device reuse, campaign duration, decline/reversal behavior and rail-specific
external validation remain unavailable until an appropriately licensed
reference exposes those concepts.

## Reproducible experiment records

Every end-to-end run is first written to a staging directory. Dataset,
configuration, source hashes and source snapshot, split manifest, model artifacts, detector metrics,
validation report, and pipeline log are written atomically and SHA-256 hashed.
Only a fully completed run that passes the statistical, leakage, final-test,
timestamp, model-sanity, precision, and false-positive-rate gates can update
`runs/official.json`. Interrupted and failed runs cannot replace the official
models.

Winner-level promotion additionally requires ensemble precision ≥95%, FPR
≤0.10%, macro vector recall ≥90%, worst-vector recall ≥80%, behavioral F1
≥85%, exact streaming parity, at least ten final campaigns per vector, and a
hashed 10,000-request current-run latency benchmark with p95 ≤50 ms. The
registry checks that these named gates exist and pass; an older permissive
manifest cannot be promoted merely by setting `promotion_eligible: true`.

Cancellation sends `SIGTERM` to the job's isolated process group, which also
stops child cross-validation processes. The worker removes its temporary work
directory and never commits a failed statistical audit. Experiment cancellation
also removes the run staging directory. Failures retain a status and log with
recovery guidance but cannot alter the official pointer.

The supplied source checkout does not contain usable Git metadata, so the
official manifest records `git_commit: unavailable` instead of inventing a
revision. `source_manifest.json` records the exact source-file hashes and
`source_snapshot.zip` preserves those files inside the run. A complete Git
checkout will record its commit automatically.

To promote an already-complete eligible run after independently checking it:

```bash
python -m fraud_detection.promote_run <complete-eligible-run-id>
```

## Live payment service

The synchronous scoring path parses each request once, shares artifact features
across detectors, computes every detector exactly once, and loads models once per
worker at startup. Content/document requests can receive an immediate `REVIEW`
decision followed by asynchronous deep inspection. HTTP and WebSocket scoring,
health, monitoring, analyst feedback, and rollback endpoints are implemented in
`fraud_detection/api.py`.

```bash
export FRAUD_API_KEY='<scoring-secret>'
export FRAUD_ADMIN_KEY='<separate-admin-secret>'
uvicorn fraud_detection.api:app --workers 1 --host 0.0.0.0 --port 8000

# Reproduce the recorded feasibility benchmark
python -m fraud_detection.benchmark_service \
  --requests 10000 --concurrency 4 --warmup 500 --executor process
```

The current promoted model `20260831T061938Z-full_spectrum-42` completed the
following implementation benchmark after 500 warm-up requests. Worker processes
are spawned with OpenMP/BLAS limited before ML libraries load, preventing CPU
oversubscription while matching independent Uvicorn-worker deployment.

| Serving measurement | Result |
|:--|--:|
| Requests / workers | 10,000 / 4 |
| Mean | 34.21 ms |
| p50 | 33.67 ms |
| p95 | 37.06 ms |
| p99 | 48.42 ms |
| Wall-clock throughput | 115.63 transactions/second |
| Project p95 target | **PASS** (<50 ms) |

The version-linked artifact is
`runs/benchmarks/20260831T061938Z-full_spectrum-42.json`. This is a local
implementation benchmark, not a production SLA; target infrastructure still
requires load, soak, network and shared-state-store testing.

The bundled implementation uses an in-memory state store for the one-process
demo. A multi-worker or multi-host deployment must replace it with an atomic
shared `BehavioralStateStore` adapter (for example Redis or an online feature
store), or use entity-keyed sticky stream partitions. Running independent
in-memory stores across workers would invalidate behavioral history.

Operational telemetry includes latency percentiles, score-mean drift,
allow/review/block rates, and false positives recorded through analyst feedback.
Audit records contain decision IDs, model version, reasons, scores and an input
SHA-256 rather than raw payment payloads. Rollback promotion is authenticated,
hash-verified and atomic; workers must restart to load the selected version.

---

## 🔄 Closed-Loop Feedback

The key differentiator: after training, we analyse which fraud types the model **misses** (False Negatives), re-weight the attack mix, and translate detection gaps into executable mutations. Amount-sensitive defenses push fraud amounts toward legitimate distributions, content-sensitive defenses reduce or paraphrase trigger language, velocity-sensitive defenses slow campaign timing, and graph-sensitive defenses vary hop count and entity reuse. The exact policy and measured before/after distributions are saved for every iteration. Iteration selection uses a fixed campaign-disjoint calibration cohort plus separately seeded, never-trained-on challenges. The selected model and threshold are then locked before a distinct final audit is evaluated exactly once.

The final-audit policy is declared in source before execution. Its primary
endpoints are **macro recall across fraud vectors** and **PR-AUC**. Precision
must remain at least 0.95 and FPR at most 0.20%; any point regression in either
safety metric prevents a `SUCCESS`. Outcomes are therefore reported as:

- `SUCCESS`: primary endpoints improve and both safety constraints pass.
- `MIXED`: efficacy improves but a safety metric regresses.
- `FAILED`: a primary endpoint regresses.

This design deliberately does **not** guarantee that every metric rises. Such a
guarantee would require tuning on the final audit and would invalidate it.

The latest official full-spectrum `SUCCESS` run is
`runs/jobs/20260831T062554Z-closed_loop-926660b6/artifacts/closed_loop_report.json`.
It is linked to official run `20260831T061938Z-full_spectrum-42`, its dataset
SHA-256, full source-manifest SHA-256, closed-loop source SHA-256, and result
SHA-256. Iteration 1 was selected without consulting the final audit and sealed
as a complete transaction + behavioral ensemble bundle. The one-time audit
verdict is **SUCCESS**:

| Metric | Before | After | Paired delta (95% campaign/group-bootstrap CI) |
|:--|--:|--:|--:|
| Macro vector recall | 0.8690 | 0.9762 | +0.1072 (+0.1032 to +0.1115) |
| PR-AUC | 0.9553 | 0.9997 | +0.0445 (+0.0424 to +0.0462) |
| F1 | 0.9167 | 0.9874 | +0.0708 (+0.0665 to +0.0751) |
| Recall | 0.8635 | 0.9754 | +0.1119 (+0.1061 to +0.1180) |
| Precision | 0.9768 | 0.9998 | +0.0230 (+0.0182 to +0.0273) |
| FPR | 0.2498% | 0.0028% | -0.2471 pp (-0.2970 to -0.1938 pp) |

Both primary endpoints improved, precision improved, FPR decreased, and every
paired interval supports the reported direction. The final audit remained
unused for selection, model selection was locked first, and no post-audit
retuning was performed.

```bash
# Development/stress-test operation; it does not replace the promoted official run
python fraud_detection/closed_loop.py
```

---

## 🛠️ Technology Stack

- **Python 3.11+**
- **XGBoost** — Gradient-boosted classifier
- **scikit-learn** — Pipeline, feature engineering, evaluation
- **Faker** — Realistic synthetic identity generation
- **NumPy / Pandas** — Data processing
- **Streamlit** — Web prototype
- **Plotly** — Interactive visualizations

---

## Team
**Codestorm**

## Submission checklist

- [x] Public GitHub repository URL added.
- [x] Include the required Word walkthrough.
- [x] Include runnable Identify, Generate and Defend source code.
- [x] Include a working local web prototype and fast-demo assets.
- [ ] Add the deployed web URL to the hackathon submission form.
- [x] Verify `python -m pytest -q` and `python -m fraud_detection.demo_rehearsal`.
- [x] Confirm `runs/official.json` resolves to a complete, hash-verified run.
