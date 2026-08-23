# AI Defense Lab for Payment Security

> A closed-loop, red-team/blue-team AI system that discovers emerging GenAI payment fraud, recreates it with high fidelity, and reliably detects it.
>
> **Team Codestorm**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        AI DEFENSE LAB                              │
│                                                                     │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────┐         │
│  │  IDENTIFY    │────▶│  GENERATE    │────▶│   DEFEND     │         │
│  │  40+ attack  │     │  15 fraud    │     │  XGBoost     │         │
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
Research landscape mapping **40+ distinct GenAI-powered attack vectors** across 11 categories: Identity Layer, Social Engineering, Document Forgery, Card-Present, Card-Not-Present, Real-Time Rails, B2B Payments, Crypto, Meta-Attacks on AI, and Fraud Infrastructure.

### Pillar 2 — Generate (`fraud_sim/`)
A modular Python simulation framework with **15 stateful fraud agents** that generate multi-step attack campaigns with realistic statistical distributions:
- Log-normal transaction amounts, Zipf merchant frequency, Poisson temporal modeling
- Agents: Synthetic Identity Bust-out, Account Takeover, Card Testing, APP Scam, BEC Invoice, Mule Network, Fake Merchant, Check Fraud, Payroll Diversion, Pig Butchering, Deepfake CEO, NFC Relay, Friendly Fraud, Prompt Injection
- 3 preset scenarios: `real_world`, `rtp_stress_test`, `genai_emergence`
- Seeded randomness for full reproducibility

### Pillar 3 — Defend (`fraud_detection/`)
An XGBoost-based fraud classifier with:
- Robust feature engineering (no label leakage / anti-overfitting guardrails)
- Automatic threshold optimization (maximizes F1-score)
- PR-AUC as the primary metric (appropriate for imbalanced datasets)
- **Closed-loop adversarial feedback engine** (`closed_loop.py`): analyses defense gaps, re-weights attack generation to stress weak points, retrains, and measures iterative improvement

### Web Prototype (`app.py`)
A Streamlit dashboard with 4 interactive modules:
1. **Threat Intelligence Hub** — Visual taxonomy of 40+ attack vectors
2. **Attack Simulator** — Configure & run scenarios, view generated datasets
3. **Defense Engine** — Train model, view metrics, score individual transactions
4. **Closed-Loop Dashboard** — Run adversarial feedback iterations, visualize improvement

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone <repo-url>
cd Codestorm

# 2. Create virtual environment and install dependencies
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt

# 3. Generate synthetic fraud data
python -m fraud_sim.main --scenario real_world --output-csv output_real_world.csv

# 4. Train the detection model
python fraud_detection/train.py

# 5. Launch the web prototype
streamlit run app.py
```

---

## 📂 Project Structure

```
Codestorm/
├── app.py                              # Streamlit web prototype (4-tab dashboard)
├── requirements.txt                    # Unified dependencies
├── README.md
├── .gitignore
├── genai_payment_fraud_landscape.md    # Pillar 1: 40+ attack vector research
│
├── fraud_sim/                          # Pillar 2: Attack simulation framework
│   ├── __init__.py
│   ├── config.py                       # Global config, seeds, enums
│   ├── main.py                         # CLI entry point
│   ├── core/                           # Foundational generators
│   │   ├── identity.py                 # Synthetic identity factory
│   │   ├── merchant.py                 # Merchant pool generator
│   │   ├── card.py                     # Luhn-valid card number generator
│   │   ├── account.py                  # Bank account generator
│   │   ├── distributions.py            # Log-normal, Zipf distributions
│   │   └── temporal.py                 # Poisson temporal modeling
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
    ├── inference.py                    # Real-time scoring engine
    ├── closed_loop.py                  # Adversarial feedback engine
    └── models/
        ├── fraud_model.pkl             # Trained model artifact
        └── eval_results.json           # Evaluation metrics
```

---

## 📊 Detection Results

| Metric | Value |
|:--|:--|
| PR-AUC | See latest `eval_results.json` |
| ROC-AUC | See latest `eval_results.json` |
| F1-Score | See latest `eval_results.json` |
| Precision | See latest `eval_results.json` |
| Recall | See latest `eval_results.json` |

Results improve across closed-loop iterations as the model is stress-tested against adversarially reweighted attack datasets.

---

## 🔄 Closed-Loop Feedback

The key differentiator: after training, we analyse which fraud types the model **misses** (False Negatives), re-weight the attack mix to generate more of those hard-to-detect patterns, retrain on the combined dataset, and measure improvement. This creates a continuous hardening cycle.

```bash
# Run 3 iterations of the adversarial feedback loop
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
