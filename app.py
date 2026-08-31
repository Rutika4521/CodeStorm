"""

AI Defense Lab — Streamlit Web Prototype



A closed-loop red-team / blue-team dashboard for GenAI payment fraud.

Four tabs: Threat Intelligence . Attack Simulator . Defense Engine . Closed-Loop

"""

import streamlit as st

import pandas as pd

import numpy as np

import plotly.express as px

import plotly.graph_objects as go

import json

import sys

import os

import time

from pathlib import Path

from collections import Counter



# ── Project paths ──

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))



_LAST_DATASET_FILE = PROJECT_ROOT / "last_dataset.txt"

_DEFAULT_DATA_PATH  = PROJECT_ROOT / "output_real_world.csv"

from fraud_detection.run_registry import atomic_write_json, get_official_run
from fraud_detection.job_manager import cancel_job, get_job, list_jobs, start_job

OFFICIAL_RUN = get_official_run(verify_hashes=True)
OFFICIAL_MANIFEST = (
    json.loads((OFFICIAL_RUN / "manifest.json").read_text())
    if OFFICIAL_RUN else {}
)


@st.cache_data(show_spinner=False)
def _cached_transaction_shap(model_path: str, data_path: str,
                             model_mtime_ns: int) -> pd.DataFrame:
    """Cache explanations by the exact saved model version."""
    del model_mtime_ns  # cache-version key only
    from fraud_detection.explainability import transaction_shap_importance
    return transaction_shap_importance(Path(model_path), Path(data_path))


@st.cache_resource(show_spinner=False)
def _live_fraud_detector(model_dir: str, model_version: str):
    """Load one model and one online behavioral state store per app process."""
    os.environ["FRAUD_MODEL_DIR"] = model_dir
    from fraud_detection.inference import FraudDetector
    return FraudDetector(model_version=model_version)



def _resolve_data_path() -> Path:

    """Return only the explicitly promoted official experiment dataset."""
    return (OFFICIAL_RUN / "dataset.csv" if OFFICIAL_RUN
            else PROJECT_ROOT / "runs" / ".no-official-run")



DATA_PATH = _resolve_data_path()



MODEL_DIR = (OFFICIAL_RUN / "models" if OFFICIAL_RUN
             else PROJECT_ROOT / "runs" / ".no-official-models")

if OFFICIAL_RUN:
    os.environ["FRAUD_MODEL_DIR"] = str(MODEL_DIR)

MODEL_PATH = MODEL_DIR / "fraud_model.pkl"

RESULTS_PATH = MODEL_DIR / "eval_results.json"

def _resolve_closed_loop_results() -> Path:
    """Prefer full-spectrum SUCCESS evidence tied to the official source run."""
    if OFFICIAL_RUN:
        candidates = []
        for report_path in sorted(
            (PROJECT_ROOT / "runs" / "jobs").glob(
                "*/artifacts/closed_loop_report.json"
            ),
            reverse=True,
        ):
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            results_path = report_path.with_name("closed_loop_results.json")
            if (
                report.get("status") == "complete"
                and report.get("source_official_run") == OFFICIAL_RUN.name
                and results_path.is_file()
            ):
                candidates.append((report, results_path))
        if candidates:
            _, results_path = max(candidates, key=lambda item: (
                item[0].get("source_dataset_kind")
                == "official full-spectrum dataset",
                item[0].get("final_audit_outcome", {}).get("outcome")
                == "SUCCESS",
                str(item[1]),
            ))
            return results_path
    legacy = MODEL_DIR / "closed_loop_results.json"
    if legacy.is_file():
        return legacy
    return PROJECT_ROOT / "demo_assets" / "accepted_closed_loop_results.json"


CLOSED_LOOP_RESULTS = _resolve_closed_loop_results()

LANDSCAPE_PATH = PROJECT_ROOT / "genai_payment_fraud_landscape.md"



# ── Page Config ──

st.set_page_config(

    page_title="AI Defense Lab",

    page_icon="🛡️",

    layout="wide",

    initial_sidebar_state="expanded",

)


@st.fragment(run_every=2.0)
def render_background_job(job_id: str, panel_key: str) -> None:
    """Live status/log panel for a process that survives Streamlit reruns."""
    try:
        job = get_job(job_id)
    except Exception as exc:
        st.error(f"Cannot read background job {job_id}: {exc}")
        return
    status = job.get("status", "unknown")
    st.caption(f"Job ID: `{job_id}` · status: **{status.upper()}**")
    st.progress(int(job.get("progress", 0)) / 100, text=job.get("message", status))
    with st.expander("Live job log", expanded=status in {"failed", "cancelled"}):
        st.code(job.get("log_tail") or "Worker has not emitted logs yet.", language="text")

    if status in {"queued", "running", "cancelling"}:
        if st.button("Cancel and clean temporary outputs", key=f"cancel-{panel_key}-{job_id}"):
            cancel_job(job_id)
            st.rerun()
        return
    if status == "failed":
        st.error(job.get("error", "Background job failed."))
        st.info(job.get("recovery", (
            "The official model was not changed. Inspect the log, verify the promoted "
            "run, and retry in Fast Demo mode."
        )))
        return
    if status == "cancelled":
        st.warning("Job cancelled. Its unvalidated working files were removed; official artifacts are unchanged.")
        return
    if status != "complete":
        return

    result = job.get("result", {})
    st.success("Background job completed and its validated checkpoint was committed.")
    if st.button("Load completed result", key=f"load-{panel_key}-{job_id}"):
        job_type = job.get("job_type")
        if job_type == "simulation":
            st.session_state["sim_df"] = pd.read_csv(result["dataset_path"], low_memory=False)
            st.session_state["sim_audit"] = json.loads(Path(result["audit_path"]).read_text())
        elif job_type == "closed_loop":
            st.session_state["loop_results"] = json.loads(Path(result["results_path"]).read_text())
        elif job_type == "benchmark":
            st.session_state["latency_bench"] = json.loads(Path(result["results_path"]).read_text())
        elif job_type == "experiment":
            st.session_state.pop("eval_results", None)
            st.session_state.pop("split_audit", None)
        st.rerun()



# ── Custom CSS — Creamy Vanilla Theme ──

st.markdown("""

<style>

    /* ── Global background & Text Colors (Fixes Dark Mode clash) ── */

    .stApp {

        background: linear-gradient(135deg, #FFF8F0 0%, #FDF5E6 40%, #FAF0DC 100%);

    }

    .stApp, .stApp p, .stApp span, .stApp label {
        color: #1A202C;
    }





    /* ── Sidebar ── */

    section[data-testid="stSidebar"] {

        background: linear-gradient(180deg, #2C1810 0%, #3D2317 100%);

    }

    section[data-testid="stSidebar"], section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div, section[data-testid="stSidebar"] li, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {

        color: #FDF5E6 !important;

    }

    section[data-testid="stSidebar"] .stRadio label:hover {

        background-color: rgba(253, 245, 230, 0.1);

        border-radius: 6px;

    }



    /* ── Headers & Tabs ── */

    h1, h2, h3, h4, h5, h6 {

        color: #922B21 !important; /* Elegant Dark Red for Headers */

    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #FDF5E6 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stAlert"] * {
        color: #1A202C !important;
    }

    button[data-baseweb="tab"] p {

        color: #922B21 !important;

        font-weight: 600;

    }



    /* ── Metric cards ── */

    [data-testid="stMetric"] {

        background: rgba(255, 255, 255, 0.7);

        border: 1px solid #E8D5C4;

        border-radius: 12px;

        padding: 14px 18px;

        box-shadow: 0 2px 8px rgba(44, 24, 16, 0.06);

    }

    [data-testid="stMetricValue"] {

        color: #2C1810 !important;

        font-size: clamp(1.45rem, 2.1vw, 2.15rem) !important;

        line-height: 1.15 !important;

        white-space: nowrap !important;

        overflow: visible !important;

    }

    [data-testid="stMetricLabel"] * {

        color: #6B4C3B !important;

    }



    /* ── Buttons ── */

    .stButton > button[kind="primary"] {

        background: linear-gradient(135deg, #C0392B 0%, #E74C3C 100%);

        border: none;

        border-radius: 8px;

        font-weight: 600;

    }

    .stButton > button[kind="primary"] * {

        color: white !important;

    }

    .stButton > button[kind="primary"]:hover {

        background: linear-gradient(135deg, #A93226 0%, #C0392B 100%);

    }



    /* ── Expanders, Dividers & Containers ── */

    [data-testid="stExpander"] {

        border: 2px solid #D5BDB1 !important;

        border-radius: 8px !important;

        background-color: rgba(255, 255, 255, 0.6) !important;

    }

    .streamlit-expanderHeader {

        background-color: transparent !important;

    }

    hr {

        border-bottom-color: #D5BDB1 !important;

        border-bottom-width: 2px !important;

    }

    .block-container { padding-top: 1.5rem; }



    /* ── Dataframes ── */

    [data-testid="stDataFrame"] { 

        background-color: rgba(255, 255, 255, 0.8) !important;

        border-radius: 8px; 

        overflow: hidden; 

    }

    [data-testid="stDataFrame"] * {

        color: #1A202C !important;

    }



    /* ── Architecture diagram cards ── */

    .arch-card {

        background: rgba(255,255,255,0.85);

        border-radius: 14px;

        padding: 20px;

        border: 1px solid #E8D5C4;

        box-shadow: 0 4px 12px rgba(44,24,16,0.08);

        text-align: center;

        margin: 5px;

    }

    .arch-card h4 { margin: 8px 0 4px 0; color: #2C1810 !important; }

    .arch-card p, .arch-card b { margin: 0; font-size: 0.85rem; color: #6B4C3B !important; }

    .arch-arrow {

        font-size: 2rem;

        color: #C0392B;

        display: flex;

        align-items: center;

        justify-content: center;

    }

    .arch-feedback {

        background: linear-gradient(135deg, #FDEBD0 0%, #F9E4C8 100%);

        border: 2px dashed #E67E22;

        border-radius: 14px;

        padding: 16px;

        text-align: center;

        margin-top: 16px;

    }

    .arch-feedback h4 { color: #E67E22 !important; margin: 4px 0; }

    .arch-feedback p { color: #6B4C3B !important; font-size: 0.85rem; margin: 0; }

</style>

""", unsafe_allow_html=True)





# ══════════════════════════════════════════════════════════════════

#  SIDEBAR

# ══════════════════════════════════════════════════════════════════

with st.sidebar:

    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)

    st.title("AI Defense Lab")

    st.caption("GenAI Payment Fraud Defense Platform")

    if OFFICIAL_RUN:
        st.success(f"Official run: `{OFFICIAL_RUN.name}`")
        st.caption(
            f"Dataset SHA-256: `{OFFICIAL_MANIFEST.get('dataset_sha256', 'unknown')[:12]}…`  \n"
            f"Source SHA-256: `{OFFICIAL_MANIFEST.get('source_manifest_sha256', 'unknown')[:12]}…`"
        )
    else:
        st.error("No promoted official run")

    st.divider()

    st.markdown("### Navigation")

    tab_choice = st.radio(

        "Select Module",

        ["🔍 Threat Intelligence", "⚔️ Attack Simulator", "🛡️ Defense Engine", "🔄 Closed-Loop"],

        label_visibility="collapsed"

    )

    st.divider()



    # Live model stats

    ensemble_path_sb = MODEL_DIR / "ensemble_results.json"

    if ensemble_path_sb.exists():

        try:

            with open(ensemble_path_sb) as f:

                sb_res = json.load(f).get('ensemble', {})

            st.markdown("**Defense Engine Status**")

            fpr_sb = sb_res.get('fpr', 0)

            fpr_badge = "🟢 EXCELLENT" if fpr_sb < 0.005 else ("🟡 GOOD" if fpr_sb < 0.02 else "🔴 HIGH")

            st.markdown(f"- Precision: **{sb_res.get('precision', 0):.3f}**")

            st.markdown(f"- F1: **{sb_res.get('f1', 0):.3f}**")

            st.markdown(f"- ROC-AUC: **{sb_res.get('roc_auc', 0):.3f}**")

            st.markdown(f"- FPR: **{fpr_sb:.4f}** {fpr_badge}")

            st.divider()

        except Exception:

            pass



    st.markdown("**System**")

    st.markdown("- **40 identified / 40 executable / 14 agent families**")

    st.markdown("- 4-detector ensemble")

    st.markdown("- Closed-loop adversarial training")

    st.divider()

    with st.expander("Background Jobs / Recovery"):
        recent_jobs = list_jobs(limit=8)
        if recent_jobs:
            selected_job_id = st.selectbox(
                "Recent job",
                [job["job_id"] for job in recent_jobs],
                format_func=lambda job_id: next(
                    f"{item['status'].upper()} · {item['job_type']} · {job_id}"
                    for item in recent_jobs if item["job_id"] == job_id
                ),
            )
            selected_job = next(item for item in recent_jobs
                                if item["job_id"] == selected_job_id)
            st.caption(selected_job.get("message", ""))
            if st.button("Monitor / recover this job", use_container_width=True):
                state_key = {
                    "simulation": "simulation_job_id",
                    "experiment": "experiment_job_id",
                    "closed_loop": "closed_loop_job_id",
                    "benchmark": "benchmark_job_id",
                }[selected_job["job_type"]]
                st.session_state[state_key] = selected_job_id
                st.rerun()
        else:
            st.caption("No background jobs have been started.")

    st.divider()



    # Dataset status

    data_exists = DATA_PATH.exists()

    model_exists = MODEL_PATH.exists()

    active_data_name = DATA_PATH.name if data_exists else "none"

    st.markdown("**Quick Start**")

    st.markdown(

        ("✅" if data_exists else "⬜") + f" **Step 1** — Official full-spectrum dataset"

        + (f"  \n&nbsp;&nbsp;&nbsp;&nbsp;*(`{active_data_name}`)*" if data_exists else "")

    )



    st.markdown(

        ("✅" if model_exists else "⬜") + " **Step 2** — Verified official model artifacts"

    )

    st.markdown(

        ("✅" if OFFICIAL_RUN else "⬜") +

        " **Step 3** — Manifest and artifact hashes verified"

    )

    if data_exists and model_exists:

        st.success("All steps complete — system ready!")

    elif data_exists:

        st.warning("Dataset ready — train the model next.")

    else:

        st.info("Start by running a simulation.")

    st.divider()





    st.markdown("**Team:** Codestorm")









# ══════════════════════════════════════════════════════════════════

#  TAB 1: THREAT INTELLIGENCE

# ══════════════════════════════════════════════════════════════════

if tab_choice == "🔍 Threat Intelligence":

    st.header("🔍 Threat Intelligence Hub")

    st.markdown("*Research landscape of exactly 40 executable GenAI-powered payment-fraud vectors, separated by evidence maturity and applicability.*")

    st.info(
        "Evidence boundary: 7 Observed · 20 Emerging · 12 Plausible · 1 Speculative. "
        "Observed means the complete core attack is documented in the cited scope; "
        "the other classes must not be presented as confirmed incidents. See the "
        "numbered evidence register in genai_payment_fraud_landscape.md."
    )



    # Attack taxonomy data

    attack_categories = {

        "Identity Layer": {

            "count": 4, "risk": "Critical",

            "vectors": ["Synthetic ID Creation at Scale", "Deepfake Liveness Bypass",

                        "AI-Forged KYC/KYB Documents", "Voice Biometric Cloning"],

            "genai_role": "LLMs generate backstories; diffusion models create photorealistic documents and faces",

            "icon": "🪪"

        },

        "Social Engineering": {

            "count": 7, "risk": "Critical",

            "vectors": ["LLM-Powered Spear Phishing", "Deepfake CEO Video Calls",

                        "AI Pig Butchering Chatbots", "Fake Bank Support Bots",

                        "AI Emotional Extortion", "Impersonation at Scale", "Romance Scams"],

            "genai_role": "LLMs can automate personalized, multilingual social-engineering content",

            "icon": "🎭"

        },

        "Document Forgery": {

            "count": 4, "risk": "High",

            "vectors": ["AI-Generated Checks", "Synthetic Invoices",

                        "Forged Tax Documents", "Fake Shipping Proof"],

            "genai_role": "Image generation models can produce convincing financial-document forgeries",

            "icon": "📄"

        },

        "Card-Present": {

            "count": 2, "risk": "High",

            "vectors": ["NFC Ghost Tap Relay (observed in Czechia, 2024)", "QR Code Quishing"],

            "genai_role": "GenAI may strengthen installation lures and generate convincing QR overlays",

            "icon": "💳"

        },

        "Card-Not-Present": {

            "count": 4, "risk": "High",

            "vectors": ["AI Card Testing Bots", "Fake Storefronts",

                        "AI-Powered Shopping Bots", "Friendly Fraud Abuse"],

            "genai_role": "Bots automate BIN attacks; AI generates convincing fake merchant sites",

            "icon": "🛒"

        },

        "Real-Time Rails": {

            "count": 3, "risk": "Critical",

            "vectors": ["APP Scams (The All-Green Problem)", "AI Mule Layering",

                        "Confirmation of Payee Defeat"],

            "genai_role": "AI-driven social engineering + instant rails eliminate investigation time",

            "icon": "⚡"

        },

        "B2B Payments": {

            "count": 5, "risk": "Critical",

            "vectors": ["BEC Invoice Redirect", "Fabricated Vendors",

                        "Payroll Diversion", "Real Estate Wire Fraud", "Trade Finance"],

            "genai_role": "LLMs generate perfect business correspondence; deepfakes impersonate executives",

            "icon": "🏢"

        },

        "Crypto": {

            "count": 3, "risk": "High",

            "vectors": ["Pig Butchering Platforms", "Smart Contract Scams",

                        "Wallet Drainer Phishing"],

            "genai_role": "AI chatbots maintain long-con relationships; generate fake trading platforms",

            "icon": "₿"

        },

        "Meta-Attacks on AI": {

            "count": 4, "risk": "Critical",

            "vectors": ["Adversarial Evasion", "Model Extraction",

                        "Data Poisoning", "Prompt Injection"],

            "genai_role": "AI attacks the AI defenses themselves — evasion, extraction, poisoning",

            "icon": "🧠"

        },

        "Fraud Infrastructure": {

            "count": 4, "risk": "High",

            "vectors": ["Fraud-as-a-Service", "Deepfake-as-a-Service",

                        "AI Mule Networks", "Autonomous Agent Swarms"],

            "genai_role": "Industrialized GenAI fraud toolkits available on dark web for $200/month",

            "icon": "🏭"

        },

    }



    # Summary metrics

    total_vectors = sum(c["count"] for c in attack_categories.values())

    critical_cats = sum(1 for c in attack_categories.values() if c["risk"] == "Critical")



    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Identified Vectors", "40")

    col2.metric("Attack Categories", len(attack_categories))

    col3.metric("Critical Risk Categories", critical_cats)

    col4.metric("Projected Losses (2027)", "$40B")

    st.success("**40 identified / 40 executable / 14 agent families**")



    st.divider()



    # Attack category cards

    st.subheader("Attack Taxonomy")



    for i, (cat_name, cat_data) in enumerate(attack_categories.items()):

        if i % 2 == 0:

            cols = st.columns(2)



        with cols[i % 2]:

            risk_color = "🔴" if cat_data["risk"] == "Critical" else "🟡"

            st.markdown(f"### {cat_data['icon']} {cat_name}")

            st.markdown(f"**{cat_data['count']} vectors** · {risk_color} {cat_data['risk']} Risk")

            st.markdown(f"*GenAI Role:* {cat_data['genai_role']}")

            with st.expander("View Attack Vectors"):

                for v in cat_data["vectors"]:

                    st.markdown(f"- {v}")

            st.markdown("---")



    # Risk heatmap

    st.subheader("Risk Matrix: Payment Rail × Attack Family")



    rails = ["CARD_CP", "CARD_CNP", "ACH", "WIRE", "RTP", "CHECK", "CRYPTO", "P2P"]

    families = list(attack_categories.keys())

    # Data-driven risk matrix (0=Low, 1=Med, 2=High, 3=Critical)

    risk_matrix = np.array([

        [1, 2, 3, 2, 3, 1, 1, 2],  # Identity Layer

        [1, 3, 2, 3, 3, 1, 3, 3],  # Social Engineering

        [0, 2, 2, 2, 1, 3, 0, 0],  # Document Forgery

        [3, 0, 0, 0, 0, 0, 0, 0],  # Card-Present

        [0, 3, 1, 0, 0, 0, 1, 0],  # Card-Not-Present

        [0, 0, 1, 1, 3, 0, 2, 3],  # Real-Time Rails

        [0, 1, 3, 3, 2, 2, 0, 0],  # B2B Payments

        [0, 0, 1, 1, 1, 0, 3, 2],  # Crypto

        [2, 2, 2, 2, 2, 2, 2, 2],  # Meta-Attacks on AI

        [1, 2, 2, 2, 3, 1, 3, 2],  # Fraud Infrastructure

    ])

    risk_labels = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}



    fig_heat = go.Figure(data=go.Heatmap(

        z=risk_matrix,

        x=rails,

        y=[f"{v['icon']} {k}" for k, v in attack_categories.items()],

        colorscale=[[0, '#2ecc71'], [0.33, '#f1c40f'], [0.66, '#e67e22'], [1, '#e74c3c']],

        text=[[risk_labels[v] for v in row] for row in risk_matrix],

        texttemplate="%{text}",

        showscale=False,

    ))

    fig_heat.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0))

    st.plotly_chart(fig_heat, use_container_width=True)





# ══════════════════════════════════════════════════════════════════

#  TAB 2: ATTACK SIMULATOR

# ══════════════════════════════════════════════════════════════════

elif tab_choice == "⚔️ Attack Simulator":

    st.header("⚔️ Attack Simulator (Red Team — GenAI Threat Emulation)")

    st.markdown(

        "*Simulate GenAI-powered fraud attacks at scale. Each agent produces realistic "

        "multi-step attack campaigns **with synthesized GenAI artifacts** (phishing emails, "

        "voice transcripts, forged documents, bot signatures) embedded in every fraudulent transaction.*"

    )



    # GenAI vector label map — reframe traditional names to show GenAI enablement

    GENAI_VECTOR_LABELS = {

        "synthetic_identity":  "🤖 LLM Synthetic Identity Nurture",

        "account_takeover":    "🎭 Deepfake-Enabled Account Takeover",

        "card_testing":        "🦾 LLM-Automated Card Testing Bots",

        "friendly_fraud":      "📝 AI-Coached Friendly Fraud Abuse",

        "app_scam":            "📱 AI Authorised Push Payment Scam",

        "bec_invoice":         "📧 LLM BEC Invoice Redirect",

        "check_fraud":         "📄 Diffusion-Forged Check Fraud",

        "mule_network":        "🕸️ AI Mule Layering Network",

        "fake_merchant":       "🏪 AI-Generated Fake Merchant",

        "nfc_relay":           "📡 AI-Coordinated NFC Ghost Tap",

        "pig_butchering":      "₿ AI Pig-Butchering Chatbot",

        "deepfake_ceo":        "🎬 Deepfake CEO Wire Fraud",

        "prompt_injection":    "💉 LLM Prompt Injection Attack",

        "payroll_diversion":   "💰 AI Payroll Diversion",

    }



    # Controls

    col1, col2 = st.columns([1, 2])



    with col1:

        st.subheader("Scenario Configuration")

        execution_mode = st.radio(
            "Execution mode", ["Fast Demo", "Offline Benchmark"], index=1,
            help=("Fast Demo generates about 10,000 rows in a background job. "
                  "Offline Benchmark uses the full preset volume, including the "
                  "150,000-row Full Spectrum benchmark."),
        )
        demo_dataset_path = PROJECT_ROOT / "demo_assets" / "fast_demo_10000.csv"
        demo_audit_path = PROJECT_ROOT / "demo_assets" / "fast_demo_10000.manifest.json"
        from fraud_detection.prepare_demo_assets import demo_asset_matches_official
        if execution_mode == "Fast Demo" and demo_asset_matches_official(OFFICIAL_RUN):
            st.success("Precomputed 10,000-row demo dataset ready—no generation wait.")
            if st.button("⚡ Load Precomputed Demo", use_container_width=True):
                st.session_state["sim_df"] = pd.read_csv(demo_dataset_path, low_memory=False)
                st.session_state["sim_audit"] = json.loads(demo_audit_path.read_text())
                st.rerun()



        scenario_name = st.selectbox("Preset Scenario", [

            "full_spectrum", "real_world", "rtp_stress_test", "genai_emergence", "custom"

        ], format_func=lambda x: {

            "full_spectrum":   "🎯 Full Spectrum (All 40 Executable Vectors)",

            "real_world":      "🌍 Real-World Mix (10 vectors)",

            "rtp_stress_test": "⚡ RTP Stress Test (AI APP Scams)",

            "genai_emergence": "🧬 GenAI Emergence (Deepfake + LLM)",

            "custom":          "⚙️ Custom",

        }.get(x, x))



        if scenario_name == "custom":

            if execution_mode == "Fast Demo":
                txn_volume = st.slider("Legitimate Transaction Volume", 5_000, 9_500, 9_500, 250)
            else:
                txn_volume = st.slider("Legitimate Transaction Volume", 10_000, 200_000, 150_000, 5_000)

            fraud_rate = st.slider("Fraud Rate (%)", 0.5, 10.0, 2.0, 0.5) / 100

            duration = st.slider("Duration (days)", 7, 180, 30)

        else:

            from fraud_sim.scenarios.presets import PRESETS

            preset = PRESETS.get(scenario_name, PRESETS["real_world"])

            txn_volume = preset["base_txn_volume"]

            fraud_rate = preset["fraud_rate"]

            duration = preset["duration_days"]

            if execution_mode == "Fast Demo":
                txn_volume = 9_500



            st.metric("Legitimate volume", f"{txn_volume:,}")

            st.metric("Fraud Rate", f"{fraud_rate*100:.1f}%")

            st.metric("Duration", f"{duration} days")



            # Full-spectrum varies weights but executes every vector.
            if scenario_name == "full_spectrum":
                st.info("**40 identified / 40 executable / 14 agent families.** "
                        "Every Full Spectrum run executes all 40 vectors with seeded weights.")
                from fraud_sim.vector_specs import VECTOR_SPECS
                with st.expander("View all 40 executable vector mechanics"):
                    coverage_rows = [{
                        "Vector": spec.vector_id.replace('_', ' ').title(),
                        "Agent family": spec.base_agent.replace('_', ' ').title(),
                        "Rail / channel": f"{spec.rail} / {spec.channel}",
                        "Attack stages": " → ".join(spec.attack_stages),
                        "Amount model": spec.amount_model.distribution,
                        "Timing model": spec.timing_model.pattern,
                        "Entity graph": spec.entity_graph.topology,
                        "Artifact": spec.artifact.modality,
                    } for spec in VECTOR_SPECS.values()]
                    st.dataframe(pd.DataFrame(coverage_rows), use_container_width=True,
                                 hide_index=True, height=420)

            st.markdown("**GenAI Attack Vector Mix:**")

            for agent, weight in sorted(preset["fraud_mix"].items(),

                                        key=lambda x: -x[1]):

                label = GENAI_VECTOR_LABELS.get(agent, agent.replace('_', ' ').title())

                bar = "█" * int(weight * 30)

                st.caption(f"{label}: {weight*100:.0f}%  {bar}")



        import hashlib
        import time
        _default_seed = int(hashlib.md5(str(time.time()).encode()).hexdigest()[:8], 16) % 100000
        seed = st.number_input("Random Seed", value=_default_seed, min_value=0, help="Change seed for different data. Leave auto-generated for unique runs.")

        run_sim = st.button("🚀 Run Simulation", type="primary", use_container_width=True)



    with col2:

        if run_sim:
            from fraud_sim.scenarios.presets import PRESETS
            fraud_mix = (PRESETS["real_world"]["fraud_mix"]
                         if scenario_name == "custom"
                         else PRESETS[scenario_name]["fraud_mix"])
            st.session_state["simulation_job_id"] = start_job("simulation", {
                "scenario": scenario_name,
                "seed": int(seed),
                "duration_days": int(duration),
                "base_txn_volume": int(txn_volume),
                "fraud_rate": float(fraud_rate),
                "fraud_mix": fraud_mix,
                "execution_mode": execution_mode,
            })

        if st.session_state.get("simulation_job_id"):
            render_background_job(st.session_state["simulation_job_id"], "simulation")







        if 'sim_df' in st.session_state:

            df = st.session_state['sim_df']

            fraud_df = df[df['is_fraud'] == True]



            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Transactions", f"{len(df):,}")

            c2.metric("Fraudulent", f"{len(fraud_df):,}")

            c3.metric("Fraud Rate", f"{len(fraud_df)/len(df)*100:.2f}%")

            c4.metric("Total Fraud Value", f"${fraud_df['amount'].sum():,.0f}")



            simulation_audit = st.session_state.get('sim_audit')
            if simulation_audit is None:
                active_path = Path(st.session_state.get('active_data_path', DATA_PATH))
                audit_path = Path(str(active_path) + ".validation.json")
                if audit_path.exists():
                    try:
                        simulation_audit = json.loads(audit_path.read_text(encoding="utf-8"))
                    except Exception:
                        simulation_audit = None

            with st.expander("📐 Synthetic Generation Quality Audit", expanded=True):
                if simulation_audit:
                    audit_status = "PASS" if simulation_audit.get('passed') else "FAIL"
                    st.markdown(f"**Declared statistical profile conformance: {audit_status}**")
                    if simulation_audit.get("audit_type") == "precomputed_campaign_complete_official_sample":
                        st.caption(
                            f"Precomputed campaign-complete sample from verified official run "
                            f"`{simulation_audit.get('official_run')}`; source statistical audit: "
                            f"{'PASS' if simulation_audit.get('source_statistical_validation_passed') else 'FAIL'}."
                        )
                    qa1, qa2, qa3, qa4 = st.columns(4)
                    qa1.metric("Generated Legitimate", f"{simulation_audit.get('legitimate_count', 0):,}")
                    qa2.metric(
                        "Poisson Count Z",
                        f"{simulation_audit.get('poisson_z_score', 0):.2f}",
                        help="Absolute values below 4 pass the configured Poisson-volume check.",
                    )
                    qa3.metric(
                        "Top 10% Merchant Share",
                        f"{simulation_audit.get('merchant_top_decile_transaction_share', 0) * 100:.1f}%",
                    )
                    qa4.metric(
                        "B2B Weekday Share",
                        f"{simulation_audit.get('b2b_weekday_share', 0) * 100:.1f}%",
                    )
                    hourly = simulation_audit.get('hourly_profile_correlations', {})
                    if hourly:
                        hourly_table = pd.DataFrame([
                            {"Profile": profile.replace('_', ' ').title(),
                             "Expected-vs-generated correlation": correlation,
                             "Result": "PASS" if correlation >= 0.80 else "FAIL"}
                            for profile, correlation in hourly.items()
                        ])
                        st.dataframe(hourly_table, use_container_width=True, hide_index=True)
                    vector_coverage = simulation_audit.get('vector_coverage')
                    if vector_coverage:
                        coverage_result = "PASS" if vector_coverage.get('passed') else "FAIL"
                        st.markdown(
                            f"**Executable vector coverage: {coverage_result} — "
                            f"{vector_coverage.get('observed', 0)}/"
                            f"{vector_coverage.get('expected', 0)} vectors across "
                            f"{vector_coverage.get('agent_families_observed', 0)} agent families**"
                        )
                        if vector_coverage.get('missing'):
                            st.error("Missing vectors: " + ", ".join(vector_coverage['missing']))
                    st.caption(
                        "This audit verifies the generated data against the simulator's declared "
                        "Zipf, Poisson, hourly and seasonal profiles. It is not external "
                        "real-payment certification."
                    )
                else:
                    st.info("Generate a new scenario to create its automatic statistical audit.")

            with st.expander("🌍 Public External Fidelity Benchmark", expanded=False):
                fidelity_path = OFFICIAL_RUN / "external_fidelity.json" if OFFICIAL_RUN else None
                if fidelity_path and fidelity_path.is_file():
                    external = json.loads(fidelity_path.read_text(encoding="utf-8"))
                    sections = external.get("references") or {
                        "ulb": {
                            "reference": external.get("reference", {}),
                            "distances": external.get("distances", []),
                            "passed": external.get("passed", False),
                        }
                    }
                    for reference_id, section in sections.items():
                        reference = section.get("reference", {})
                        result = "PASS" if section.get("passed") else "FAIL"
                        st.markdown(
                            f"**{reference.get('label', reference_id)} — {result}**"
                        )
                        terms = reference.get("license_or_access_terms") or reference.get(
                            "source", {}
                        ).get("license_or_access_terms", "not recorded")
                        st.caption(
                            f"{reference.get('reference_type', '')} · Terms: {terms} · "
                            f"Official run: `{OFFICIAL_RUN.name}`"
                        )
                        rows = [
                            row for row in section.get("distances", []) if row.get("available")
                        ]
                        if rows:
                            display = pd.DataFrame(rows)
                            columns = [column for column in [
                                "dimension", "simulated_n", "reference_n", "ks_statistic",
                                "normalized_wasserstein_distance",
                                "jensen_shannon_divergence",
                            ] if column in display]
                            st.dataframe(display[columns], use_container_width=True,
                                         hide_index=True)
                        for limitation in reference.get("limitations", []):
                            st.caption(f"• {limitation}")
                    st.warning(external.get("claim", "Limited external benchmark only."))
                else:
                    st.info(
                        "The next official experiment will generate the bundled no-upload "
                        "ULB/OpenML and BankSim structural fidelity report."
                    )

            tab_charts = st.tabs([

                "📊 GenAI Attack Types", "💰 Amount Distribution", "🕐 Temporal Distribution",

                "🛤️ Payment Rails", "🧬 GenAI Artifacts"

            ])



            with tab_charts[0]:

                if not fraud_df.empty and 'fraud_type' in fraud_df.columns:

                    type_counts = fraud_df['fraud_type'].value_counts().reset_index()

                    type_counts.columns = ['Fraud Type', 'Count']

                    # Preserve all executable vector identities in the chart;
                    # only old family-level datasets use the legacy labels.
                    from fraud_sim.vector_specs import VECTOR_SPECS
                    type_counts['Fraud Type'] = type_counts['Fraud Type'].apply(
                        lambda t: (t.replace('_', ' ').title()
                                   if t in VECTOR_SPECS
                                   else GENAI_VECTOR_LABELS.get(str(t).lower(), t))
                    )

                    fig = px.bar(type_counts, x='Count', y='Fraud Type', orientation='h',

                                 color='Count', color_continuous_scale='Reds',

                                 title="GenAI-Powered Attack Distribution")

                    fig.update_layout(height=420)

                    st.plotly_chart(fig, use_container_width=True)



            with tab_charts[1]:
                st.markdown("**Generated amount distributions**")
                fig_amt = go.Figure()
                fig_amt.add_trace(go.Histogram(
                    x=np.log1p(df[df['is_fraud'] == False]['amount']),
                    name='Simulated Legit', opacity=0.7, marker_color='#2ecc71',
                    histnorm='probability density',
                ))
                fig_amt.add_trace(go.Histogram(
                    x=np.log1p(fraud_df['amount']),
                    name='Simulated Fraud', opacity=0.7, marker_color='#e74c3c',
                    histnorm='probability density',
                ))
                fig_amt.update_layout(
                    title="Amount Distribution (Log Scale)",
                    barmode='overlay',
                    xaxis_title="log(1 + Amount $)",
                    yaxis_title="Probability Density",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_amt, use_container_width=True)
                st.caption(
                    "Legitimate and attack amounts are generated from declared, rail-aware "
                    "statistical profiles for defense training and stress testing."
                )

            with tab_charts[2]:

                st.markdown("**Generated temporal distributions**")

                df_ts = df.copy()

                df_ts['timestamp'] = pd.to_datetime(df_ts['timestamp'], errors='coerce')

                df_ts['hour'] = df_ts['timestamp'].dt.hour

                hour_data = df_ts.groupby(['hour', 'is_fraud']).size().reset_index(name='count')

                hour_data['label'] = hour_data['is_fraud'].map({True: 'Simulated Fraud', False: 'Simulated Legit'})
                hour_data['share'] = hour_data.groupby('label')['count'].transform(
                    lambda values: values / values.sum()
                )



                fig_time = go.Figure()

                for label, grp in hour_data.groupby('label'):

                    color = '#e74c3c' if 'Fraud' in label else '#2ecc71'

                    fig_time.add_trace(go.Scatter(

                        x=grp['hour'], y=grp['share'], name=label,

                        mode='lines+markers', line=dict(color=color, width=2)

                    ))



                fig_time.update_layout(

                    title="Hourly Transaction Share",

                    xaxis_title="Hour of Day", yaxis_title="Share of Transactions"

                )

                st.plotly_chart(fig_time, use_container_width=True)
                st.caption(
                    "Hourly patterns are produced by the retail, payroll, B2B, card-present "
                    "and e-commerce Poisson intensity profiles."
                )



            with tab_charts[3]:

                rail_data = df.groupby(['payment_rail', 'is_fraud']).size().reset_index(name='count')

                rail_data['label'] = rail_data['is_fraud'].map({True: 'Fraud', False: 'Legit'})

                fig_rail = px.bar(rail_data, x='payment_rail', y='count', color='label',

                                  barmode='group', title="Transactions by Payment Rail",

                                  color_discrete_map={'Legit': '#2ecc71', 'Fraud': '#e74c3c'})

                st.plotly_chart(fig_rail, use_container_width=True)



            with tab_charts[4]:

                # Show GenAI artifacts from fraud transactions

                st.markdown("**GenAI Artifact Samples** — actual synthesized content attached to attack transactions")

                if 'genai_artifact' in fraud_df.columns:

                    import json as json_mod

                    artifact_rows = []

                    for _, row in fraud_df.iterrows():

                        art = row.get('genai_artifact', '')

                        if pd.isna(art) or not art:

                            continue

                        if isinstance(art, str):

                            try:

                                art = json_mod.loads(art)

                            except Exception:

                                continue

                        if isinstance(art, dict) and art.get('content'):

                            artifact_rows.append({

                                'Fraud Type': row.get('fraud_type', '?'),

                                'Modality': art.get('modality', '?'),

                                'Content Preview': str(art.get('content', ''))[:200],

                            })

                        if len(artifact_rows) >= 15:

                            break



                    if artifact_rows:

                        st.dataframe(pd.DataFrame(artifact_rows), use_container_width=True, hide_index=True)

                        st.caption(f"Showing {len(artifact_rows)} of {len(fraud_df)} fraud transactions with synthesized GenAI artifacts")

                    else:

                        st.info("Run the simulation to populate GenAI artifacts.")

                else:

                    st.info("Run a simulation to see GenAI artifact samples.")



            with st.expander("📋 Sample Transactions (first 100)"):

                st.dataframe(df.head(100), use_container_width=True)



        else:

            st.info("👆 Configure and run a scenario to see results here.")









# ══════════════════════════════════════════════════════════════════

#  TAB 3: DEFENSE ENGINE

# ══════════════════════════════════════════════════════════════════

elif tab_choice == "\U0001f6e1\ufe0f Defense Engine":

    st.header("\U0001f6e1\ufe0f Defense Engine (Blue Team)")
    st.markdown(
        "*4-detector ensemble: XGBoost (structured) + TF-IDF LR (GenAI content) + "
        "Derived document features + history/graph gradient-boosting behavioral scoring. "
        "Evaluated with campaign-disjoint train/calibration/final-test sets, "
        "calibration-locked thresholds, and group-bootstrap confidence intervals.*"
    )

    # Latency benchmark expander
    with st.expander("\u26a1 Real-World Feasibility \u2014 Inference Latency Benchmark", expanded=False):
        st.markdown(
            "The project target is **p95 below 50 ms** for synchronous scoring. "
            "The verified benchmark warms the models, sends 10,000 real inference requests, "
            "and uses four isolated workers matching the Uvicorn deployment model."
        )
        benchmark_path = (
            PROJECT_ROOT / "runs" / "benchmarks" / f"{OFFICIAL_RUN.name}.json"
            if OFFICIAL_RUN else None
        )
        if st.button("\U0001f4ca Run Verified Benchmark (10,000 requests)",
                     use_container_width=True, disabled=not bool(OFFICIAL_RUN)):
            st.session_state["benchmark_job_id"] = start_job("benchmark", {
                "requests": 10_000, "concurrency": 4, "warmup": 500,
                "executor_type": "process",
            })
        if st.session_state.get("benchmark_job_id"):
            render_background_job(st.session_state["benchmark_job_id"], "benchmark")
        if "latency_bench" not in st.session_state and benchmark_path and benchmark_path.exists():
            st.session_state["latency_bench"] = json.loads(benchmark_path.read_text())
        bench = st.session_state.get("latency_bench", {})
        if bench:
            bc1, bc2, bc3, bc4 = st.columns(4)
            bc1.metric("p50 Latency", f"{bench.get('p50_ms', 0):.2f} ms")
            bc2.metric("p95 Latency", f"{bench.get('p95_ms', 0):.2f} ms")
            bc3.metric("p99 Latency", f"{bench.get('p99_ms', 0):.2f} ms")
            bc4.metric("Throughput", f"{bench.get('throughput_tps', 0):.1f} TPS")
            if bench.get("requests", 0) >= 10_000 and bench.get("target_passed"):
                st.success(
                    f"PASS: {bench['requests']:,} requests at concurrency "
                    f"{bench['concurrency']}; p95 is below 50 ms."
                )
            else:
                st.warning("This is not yet a passing 10,000-request production benchmark.")
        else:
            st.info("No verified 10,000-request benchmark exists for this model version yet.")
        st.code(
            "FRAUD_API_KEY='<secret>' FRAUD_ADMIN_KEY='<admin-secret>' "
            "uvicorn fraud_detection.api:app --workers 4 --host 0.0.0.0 --port 8000",
            language="bash",
        )
        st.caption(
            "The API loads models once per worker, requires API keys, returns structured "
            "reasons and model version, records hashed audit events, accepts analyst feedback, "
            "exports operational metrics, and provides an authenticated rollback endpoint."
        )

    st.divider()

    # Two-column layout: controls left, metrics right
    col_left, col_right = st.columns([1, 2])

    with col_left:
        # Dataset status
        st.subheader("\U0001f4e6 Dataset")
        if data_exists:
            try:
                _n = sum(1 for _ in open(DATA_PATH)) - 1
            except Exception:
                _n = "?"
            st.success(f"Dataset ready: **{DATA_PATH.name}** (~{_n:,} rows)" if isinstance(_n, int)
                       else f"Dataset ready: **{DATA_PATH.name}**")
        else:
            st.warning("No dataset found. Run a simulation in Attack Simulator first.")

        st.divider()

        st.caption(
            f"Official source: **{OFFICIAL_RUN.name if OFFICIAL_RUN else 'none'}**. "
            "Preview datasets and legacy model files are never loaded here."
        )
        if OFFICIAL_RUN:
            st.caption(
                f"Dataset SHA-256: `{OFFICIAL_MANIFEST.get('dataset_sha256', 'unknown')}`  \n"
                f"Source manifest SHA-256: "
                f"`{OFFICIAL_MANIFEST.get('source_manifest_sha256', 'unknown')}`  \n"
                f"Git commit: `{OFFICIAL_MANIFEST.get('git_commit', 'unavailable')}`"
            )

        st.warning(
            "Offline benchmark operation: this generates the full 150,000-row scenario and "
            "trains all detectors. It runs outside Streamlit and may take several minutes. "
            "The existing verified official dataset/model remain available throughout."
        )
        if st.button("\U0001f3af Start Offline Full-Spectrum Experiment", type="primary",
                     use_container_width=True):
            st.session_state["experiment_job_id"] = start_job("experiment", {
                "scenario": "full_spectrum", "seed": 42, "promote": True,
                "execution_mode": "offline_benchmark",
            })
        if st.session_state.get("experiment_job_id"):
            render_background_job(st.session_state["experiment_job_id"], "experiment")

        # Load existing results if available
        ensemble_results_path = MODEL_DIR / "ensemble_results.json"
        if "eval_results" not in st.session_state:
            if ensemble_results_path.exists():
                with open(ensemble_results_path) as f:
                    _ensemble_payload = json.load(f)
                    st.session_state["eval_results"] = _ensemble_payload.get("ensemble", {})
                    st.session_state["split_audit"] = _ensemble_payload.get("split_audit", {})
            elif RESULTS_PATH.exists():
                with open(RESULTS_PATH) as f:
                    _single_payload = json.load(f)
                    st.session_state["eval_results"] = _single_payload
                    st.session_state["split_audit"] = _single_payload.get("split_audit", {}).get("final_test", {})

        # Coverage map
        st.divider()
        st.subheader("\U0001f5fa\ufe0f Threat Coverage Map")
        coverage_data = {
            "Threat Category": [
                "1. Identity Layer", "2. Social Engineering", "3. Document Forgery",
                "4. Card-Present", "5. Card-Not-Present", "6. Real-Time Rails",
                "7. B2B Payments", "8. Crypto", "9. Meta-Attacks on AI", "10. Fraud Infrastructure"
            ],
            "Primary Detector": [
                "Document Detector", "Content Detector", "Document Detector",
                "Transaction Detector", "Transaction Detector", "Transaction Detector",
                "Content + Transaction", "Content Detector", "Content + Behavioral", "Behavioral Detector"
            ],
            "Live-System Signal": [
                "OCR/layout/image measurements", "Raw email / SMS / transcript", "OCR/MICR/image measurements",
                "Transaction amount/auth/time", "Historical velocity and entity reuse", "Historical graph flow",
                "Raw message + payment context", "Raw chat text", "Raw memo + historical behavior", "Velocity + entity graph"
            ],
        }
        coverage_df = pd.DataFrame(coverage_data)
        st.dataframe(coverage_df, use_container_width=True, hide_index=True)

        # Real-time scoring
        st.divider()
        st.subheader("\U0001f50e Real-Time Ensemble Scoring")

        with st.form("score_txn"):
            txn_amount = st.number_input("Amount ($)", min_value=0.0, value=150.0)
            txn_rail = st.selectbox("Payment Rail", ["CARD_CNP", "CARD_CP", "ACH", "WIRE", "RTP", "CHECK", "P2P", "CRYPTO"])
            txn_channel = st.selectbox("Channel", ["ONLINE", "MOBILE", "BRANCH", "ATM", "PHONE", "API"])
            txn_auth = st.selectbox("Auth Method", ["PASSWORD", "BIOMETRIC", "MFA", "VOICE", "NONE"])
            txn_mcc = st.text_input("Merchant MCC", "5411")
            txn_hour = st.slider("Hour of Day", 0, 23, 14)
            txn_memo = st.text_area("Transaction Memo (paste suspected injection payload)", "")
            txn_sender = st.text_input("Demo Customer ID", "DEMO-CUSTOMER-1")
            txn_receiver = st.text_input("Demo Merchant ID", "DEMO-MERCHANT-1")
            submitted = st.form_submit_button("Score Transaction", use_container_width=True)

        if submitted:
            detector = _live_fraud_detector(
                str(MODEL_DIR), OFFICIAL_RUN.name if OFFICIAL_RUN else "unversioned"
            )
            artifact = {}
            if txn_memo:
                artifact = {"modality": "prompt_injection", "content": txn_memo, "red_flags": []}
            try:
                result = detector.score_transaction({
                    "txn_id": f"UI-{time.time_ns()}",
                    "sender_id": txn_sender, "sender_account": f"ACCOUNT-{txn_sender}",
                    "receiver_id": txn_receiver,
                    "sender_device_fingerprint": f"DEVICE-{txn_sender}",
                    "sender_ip": f"198.51.100.{abs(hash(txn_sender)) % 200 + 1}",
                    "amount": txn_amount, "payment_rail": txn_rail, "channel": txn_channel,
                    "auth_method": txn_auth, "receiver_mcc": txn_mcc, "currency": "USD",
                    "timestamp": f"2026-10-15T{txn_hour:02d}:30:00",
                    "genai_artifact": artifact,
                })
            except Exception as exc:
                from fraud_detection.behavioral_state import BehavioralStateError
                if isinstance(exc, BehavioralStateError):
                    st.error(
                        "The event time is older than this entity's committed demo history. "
                        "Use a later hour or restart the app to reset the in-memory state."
                    )
                    st.stop()
                raise
            ensemble_risk = result.get("ensemble_score", 0.0)
            action = result.get("action", "ALLOW")
            if action == "BLOCK":
                st.error(f"\U0001f6ab **BLOCK** \u2014 Ensemble Risk: {ensemble_risk:.1%}")
            elif action == "REVIEW":
                st.warning(f"\u26a0\ufe0f **REVIEW** \u2014 Ensemble Risk: {ensemble_risk:.1%}")
            else:
                st.success(f"\u2705 **ALLOW** \u2014 Ensemble Risk: {ensemble_risk:.1%}")
            # Two columns keep both the label and 0.xxx value visible in the
            # narrow scoring pane. Four columns caused Streamlit ellipses.
            score_cols = st.columns(2)
            score_cols[0].metric("Transaction Score", f"{result.get('transaction_score', 0):.3f}")
            score_cols[1].metric("Content Score", f"{result.get('content_score', 0):.3f}")
            score_cols = st.columns(2)
            score_cols[0].metric("Document Score", f"{result.get('document_score', 0):.3f}")
            score_cols[1].metric("Behavioral Score", f"{result.get('behavioral_score', 0):.3f}")

    with col_right:
        if "eval_results" in st.session_state:
            results = st.session_state["eval_results"]

            fpr_val = results.get("fpr", 0)
            prec_val = results.get("precision", 0)
            split_audit = st.session_state.get("split_audit", {})
            if split_audit:
                if (split_audit.get("zero_group_leakage") and
                        split_audit.get("zero_campaign_leakage")):
                    st.success(
                        "Evaluation integrity: **0 customer/group overlaps** and "
                        "**0 fraud-campaign overlaps** between train and held-out test."
                    )
                else:
                    st.error("Evaluation leakage audit failed; do not use these metrics.")
            fpr_color = "#1E8449" if fpr_val < 0.005 else ("#B9770E" if fpr_val < 0.02 else "#e74c3c")
            fpr_label = "\U0001f7e2 EXCELLENT" if fpr_val < 0.005 else ("\U0001f7e1 GOOD" if fpr_val < 0.02 else "\U0001f534 HIGH")

            fpr_banner = (
                '<div style="background:rgba(46,204,113,0.1);border:2px solid ' + fpr_color + ';'
                'border-radius:10px;padding:12px 18px;margin-bottom:12px;">'
                '<b style="color:' + fpr_color + ';font-size:1.1rem;">False Positive Rate: '
                + f"{fpr_val:.4f} ({fpr_label})</b><br>"
                '<span style="font-size:0.88rem;color:#1A202C;">'
                "For every 10,000 legitimate transactions, this model incorrectly blocks "
                f"<b>{fpr_val*10000:.1f}</b>. Real payment rails (Visa/MC) target FPR &lt; 0.5% (50/10K)."
                "</span></div>"
            )
            st.markdown(fpr_banner, unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("PR-AUC", f"{results.get('pr_auc', 0):.4f}")
            m2.metric("F1-Score", f"{results.get('f1', 0):.4f}")
            m3.metric("Precision", f"{prec_val:.4f}", delta="Zero false positives" if prec_val >= 1.0 else None)
            m4.metric("Recall", f"{results.get('recall', 0):.4f}")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("ROC-AUC", f"{results.get('roc_auc', 0):.4f}")
            threshold_val = results.get("threshold", results.get("best_threshold", 0))
            m6.metric("Decision Threshold", f"{threshold_val:.4f}")
            m7.metric("False Positive Rate", f"{fpr_val:.4f}")
            m8.metric("Fraud Caught (TP)", f"{results.get('true_positives', 0)}")

            threshold_source = results.get("threshold_source")
            if threshold_source:
                st.caption(
                    f"Decision threshold locked from {threshold_source}; "
                    "the final test was not used for model selection."
                )

            confidence_intervals = results.get("confidence_intervals_95", {})
            if confidence_intervals:
                with st.expander("95% Group-Bootstrap Confidence Intervals", expanded=False):
                    ci_rows = []
                    for metric in ("f1", "precision", "recall", "pr_auc", "roc_auc", "fpr"):
                        ci = confidence_intervals.get(metric)
                        if not ci:
                            continue
                        ci_rows.append({
                            "Metric": metric.upper().replace("_", "-"),
                            "Estimate": round(ci.get("point", 0), 4),
                            "95% Lower": round(ci.get("lower", 0), 4),
                            "95% Upper": round(ci.get("upper", 0), 4),
                        })
                    st.dataframe(pd.DataFrame(ci_rows), use_container_width=True,
                                 hide_index=True)

            base_rate = results.get("base_rate_operating_analysis", {})
            if base_rate:
                with st.expander("Deployment Base-Rate Scenario Analysis", expanded=False):
                    st.warning(base_rate.get("claim", "Scenario analysis only."))
                    operating_rows = []
                    for scenario in base_rate.get("scenarios", []):
                        operating_rows.append({
                            "Fraud prevalence": f"{100 * scenario['fraud_prevalence']:.3f}%",
                            "Expected precision": f"{100 * scenario['base_rate_adjusted_precision']:.2f}%",
                            "False positives / 1M": f"{scenario['expected_false_positives_per_million']:,.0f}",
                            "False negatives / 1M": f"{scenario['expected_false_negatives_per_million']:,.0f}",
                            "Review/block volume / 1M": f"{scenario['expected_review_or_block_volume_per_million']:,.0f}",
                            "Illustrative cost / 1M": f"${scenario['illustrative_operational_cost_per_million']:,.0f}",
                        })
                    st.dataframe(pd.DataFrame(operating_rows), use_container_width=True,
                                 hide_index=True)
                    st.caption(
                        f"Benchmark Brier score: {base_rate.get('benchmark_brier_score', 0):.5f}. "
                        "Probabilities use a declared prior-prevalence shift; production "
                        "recalibration still requires issuer/acquirer outcomes."
                    )

            selected_weights = results.get("selected_weights", {})
            if selected_weights:
                st.caption(
                    "Calibration-selected ensemble weights: "
                    + " · ".join(
                        f"{name}={weight:.2f}"
                        for name, weight in selected_weights.items()
                    )
                )

            st.divider()

            # Confusion matrix
            cm_col, insight_col = st.columns([1, 1])
            with cm_col:
                st.subheader("Confusion Matrix")
                tn = results.get("true_negatives", 0)
                fp = results.get("false_positives", 0)
                fn = results.get("false_negatives", 0)
                tp = results.get("true_positives", 0)
                cm_data = pd.DataFrame(
                    [[tn, fp], [fn, tp]],
                    index=["Actual Legit", "Actual Fraud"],
                    columns=["Predicted Legit", "Predicted Fraud"]
                )
                fig_cm = px.imshow(
                    cm_data.values,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=["Legit (Allow)", "Fraud (Block)"],
                    y=["Actual Legit", "Actual Fraud"],
                    text_auto=True, color_continuous_scale="Blues",
                    title=f"Ensemble Confusion Matrix (FPR={fpr_val:.4f})"
                )
                fig_cm.update_layout(height=320)
                st.plotly_chart(fig_cm, use_container_width=True)

            with insight_col:
                st.subheader("Model Insights")
                st.markdown(
                    f"| Metric | Value | Target |\n"
                    f"|--------|-------|--------|\n"
                    f"| True Negatives | **{tn:,}** legit allowed | Maximize |\n"
                    f"| False Positives | **{fp:,}** legit blocked | → **0** |\n"
                    f"| False Negatives | **{fn:,}** fraud missed | Minimize |\n"
                    f"| True Positives | **{tp:,}** fraud caught | Maximize |\n"
                    f"| **FPR** | **{fpr_val:.4f}** ({fpr_label}) | < 0.005 |\n"
                    f"| **Precision** | **{prec_val:.4f}** | > 0.90 |"
                )

                if "overfit_gap" in results:
                    gap = results["overfit_gap"]
                    st.markdown(f"**Overfit Gap:** {gap:.4f} {'\u2705 OK' if gap < 0.05 else '\u26a0\ufe0f WARNING'}")
                if "cv_f1_mean" in results:
                    st.markdown(f"**5-Fold CV F1:** {results['cv_f1_mean']:.4f} \u00b1 {results.get('cv_f1_std', 0):.4f}")
                if "best_n_estimators" in results:
                    st.markdown(f"**Early stopping:** {results['best_n_estimators']} trees (max 500)")

            st.divider()

            # Per-detector breakdown
            st.subheader("Per-Detector Metrics")
            ensemble_path = MODEL_DIR / "ensemble_results.json"
            if ensemble_path.exists():
                with open(ensemble_path) as f:
                    all_results = json.load(f)
                det_rows = []
                det_meta = {
                    "transaction": ("XGBoost (Structured TX)", "Cards \u00b7 ACH \u00b7 Rails \u00b7 Mule"),
                    "content":     ("Word/Character TF-IDF + LR", "BEC \u00b7 APP Scam \u00b7 Prompt Injection \u00b7 Crypto"),
                    "document":    ("Derived Document Features + LR", "Forged KYC \u00b7 AI Checks \u00b7 Fake Invoices"),
                    "behavioral":  ("Gradient Boosting (History/Graph)", "Meta-Attacks \u00b7 Mule Infrastructure"),
                    "ensemble":    ("Live TX + Behavioral Ensemble", "Synchronous payment decision"),
                }
                for det_key, (det_name, coverage) in det_meta.items():
                    d = all_results.get(det_key, {})
                    if not d:
                        continue
                    det_rows.append({
                        "Detector": det_name, "Coverage": coverage,
                        "Precision": f"{d.get('precision', 0):.3f}",
                        "Recall": f"{d.get('recall', 0):.3f}",
                        "F1": f"{d.get('f1', 0):.3f}",
                        "PR-AUC": f"{d.get('pr_auc', 0):.3f}",
                        "Evaluation Scope": d.get('evaluation_scope', 'untouched final transaction test'),
                        "Test N": str(d.get('n_samples', d.get('n_test', '\u2014'))),
                        "Confusion [[TN,FP],[FN,TP]]": str(d.get('confusion_matrix', '\u2014')),
                    })
                if det_rows:
                    st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Train all 4 detectors to see per-detector breakdown.")

            # SHAP Explainability
            st.divider()
            st.subheader("\U0001f52c Model Explainability (SHAP)")
            st.caption("Why did the model flag transactions? SHAP values show each feature's contribution.")

            txn_model_path = MODEL_DIR / "transaction_model.pkl"
            if txn_model_path.exists():
                try:
                    import joblib as _jl
                    _bundle = _jl.load(txn_model_path)
                    # Training saves {'pipeline': ..., 'threshold': ...}; the old
                    # lookup for 'model' made this panel silently disappear.
                    _xgb_model = _bundle.get("pipeline") if isinstance(_bundle, dict) else _bundle

                    if _xgb_model is not None and DATA_PATH.exists():
                        with st.spinner("Explaining the promoted transaction model..."):
                            _mean_shap = _cached_transaction_shap(
                                str(txn_model_path), str(DATA_PATH),
                                txn_model_path.stat().st_mtime_ns,
                            )
                            fig_shap = px.bar(
                                _mean_shap.sort_values("SHAP Importance"),
                                x="SHAP Importance", y="Feature", orientation="h",
                                color="SHAP Importance", color_continuous_scale="RdBu_r",
                                title="Top 12 Features by Mean |SHAP| \u2014 Transaction Detector"
                            )
                            fig_shap.update_layout(height=380, showlegend=False,
                                                   yaxis_title="", xaxis_title="Mean |SHAP value|")
                            st.plotly_chart(fig_shap, use_container_width=True)
                            top3 = _mean_shap.head(3)["Feature"].tolist()
                            st.info(
                                f"**Top global drivers:** **{top3[0]}**, **{top3[1]}**, "
                                f"**{top3[2]}**. These explain the saved promoted model; "
                                "no substitute model is fitted."
                            )
                except ImportError:
                    st.warning("SHAP not installed. Run `pip install shap` to enable explainability.")
                except Exception as _e:
                    try:
                        import joblib as _jl2
                        _b2 = _jl2.load(txn_model_path)
                        _p2 = _b2.get("pipeline") if isinstance(_b2, dict) else _b2
                        _m2 = (_p2.named_steps.get("classifier")
                               if hasattr(_p2, "named_steps") else _p2)
                        if hasattr(_m2, "feature_importances_"):
                            _fi_arr = _m2.feature_importances_
                            _prep2 = (_p2.named_steps.get("preprocessor")
                                      if hasattr(_p2, "named_steps") else None)
                            try:
                                _names2 = _prep2.get_feature_names_out()
                            except Exception:
                                _names2 = [f"f{i}" for i in range(len(_fi_arr))]
                            _fi_df2 = pd.DataFrame({"Feature": _names2,
                                                    "Importance": _fi_arr})
                            _fi_df2 = _fi_df2.sort_values("Importance", ascending=True).tail(10)
                            fig_fi2 = px.bar(_fi_df2, x="Importance", y="Feature", orientation="h",
                                             title="Feature Importance (XGBoost native)", height=300)
                            st.plotly_chart(fig_fi2, use_container_width=True)
                    except Exception:
                        st.caption(f"Explainability unavailable: {_e}")
            else:
                st.info("Train the model first to enable SHAP explainability.")

        else:
            st.info("Train a model or load existing results to see evaluation metrics.")

elif tab_choice == "🔄 Closed-Loop":

    st.header("🔄 Closed-Loop Adversarial Feedback")

    st.markdown("""

    *The core differentiator: defense gaps feed back into attack generation, creating a harder 

    dataset, which retrains and strengthens the model — a continuous improvement loop.*

    """)



    # Architecture diagram — styled HTML cards

    st.subheader("\U0001f504 System Architecture \u2014 Closed-Loop GenAI Adversarial Feedback")

    arc_c1, arc_c2, arc_c3, arc_c4, arc_c5 = st.columns([3, 1, 3, 1, 3])
    with arc_c1:
        st.info("\U0001f50d **IDENTIFY**\n\n**40 GenAI vectors**\nDeepfake, Synthetic ID, LLM Phishing")
    with arc_c2:
        st.markdown("<h2 style='text-align:center;color:#C0392B;margin-top:20px;'>\u27a1\ufe0f</h2>", unsafe_allow_html=True)
    with arc_c3:
        st.info("\u2694\ufe0f **GENERATE**\n\n**40 executable vectors**\n14 reusable agent families")
    with arc_c4:
        st.markdown("<h2 style='text-align:center;color:#C0392B;margin-top:20px;'>\u27a1\ufe0f</h2>", unsafe_allow_html=True)
    with arc_c5:
        st.info("\U0001f6e1\ufe0f **DEFEND**\n\n**4-Detector Blue Team**\nXGBoost, text/document review, history gradient boosting")

    st.success("\U0001f504 **CLOSED-LOOP ADVERSARIAL FEEDBACK ENGINE**\n\n"
               "**Step 1:** Blue Team flags calibration False Negatives \u2192 "
               "**Step 2:** Red Team mutates attack parameters \u2192 "
               "**Step 3:** Generate adversarially re-weighted dataset \u2192 "
               "**Step 4:** Retrain from scratch \u2192 "
               "**Step 5:** Measure improvement")
    
    st.divider()

    st.subheader("Connected Red Team Mutation Policy")

    st.markdown(

        "This policy is passed into every closed-loop scenario. Detection gaps further adapt "
        "the same policy before adversarial and challenge datasets are generated."

    )



    mut_col1, mut_col2 = st.columns([1, 1])

    with mut_col1:

        from fraud_sim.vector_specs import VECTOR_SPECS
        from fraud_sim.mutation import MutationPolicy
        attack_type = st.selectbox(
            "Mutation target",
            ["ADAPTIVE_WEAKEST_VECTORS", *VECTOR_SPECS.keys()],
            format_func=lambda value: (
                "Adaptive weakest vectors" if value == "ADAPTIVE_WEAKEST_VECTORS"
                else value.replace('_', ' ').title()
            ),
        )

        mutation_intensity = st.slider("Red Team mutation intensity (1=mild, 5=extreme)", 1, 5, 3)

        mutation_targets = (() if attack_type == "ADAPTIVE_WEAKEST_VECTORS"
                            else (attack_type,))
        mutation_policy = MutationPolicy.from_intensity(
            mutation_intensity, target_vectors=mutation_targets,
        )

        st.caption(
            "Blue Team decisions keep the calibration-locked model threshold; "
            "this control changes only executable Red Team behavior."
        )



        policy_rows = mutation_policy.parameter_comparison()
        mutation_desc = [
            "Amount-sensitive gaps blend fraud amounts toward legitimate transaction amounts.",
            "Content-sensitive gaps lower urgency and paraphrase/remove trigger phrases.",
            "Velocity-sensitive gaps widen inter-arrival times.",
            "Graph-sensitive gaps change hops plus device/IP reuse.",
        ]
        st.markdown("**Applied Mutation Strategy:**")

        for d in mutation_desc:

            st.markdown(f"- {d}")

        st.caption(

            "This exact serialized policy is passed to run_closed_loop()."

        )



    with mut_col2:
        st.markdown("**Policy Parameters Passed to Generation**")
        st.dataframe(pd.DataFrame(policy_rows), use_container_width=True, hide_index=True)
        st.json(mutation_policy.to_dict(), expanded=False)

        st.caption(

            "Iteration results save this policy plus empirical before/after amount, timing, "
            "authentication, urgency, account-age, hop, device and IP distributions."

        )



    st.markdown("")  # spacer





    col1, col2 = st.columns([1, 2])





    with col1:

        st.subheader("Run Closed-Loop")

        loop_execution_mode = st.radio(
            "Closed-loop execution mode",
            ["Fast Demo (10k source)", "Offline Benchmark (150k source)"],
            index=1,
        )

        n_iterations = st.slider("Number of iterations", 1, 5, 3)

        base_volume = st.slider("Base volume per iteration", 5_000, 30_000, 5_000, 5_000)

        loop_dataset = DATA_PATH
        if not loop_dataset.exists():
            st.warning("Promote an official experiment before reviewing closed-loop results.")

        st.info(
            "The closed loop runs in an isolated background workspace copied from the official "
            "model. Candidates cannot mutate or replace the promoted model. Fast Demo defaults "
            "to 5,000 base rows per iteration."
        )



        if st.button("🔄 Run Adversarial Loop", type="primary", use_container_width=True,
                     disabled=not bool(OFFICIAL_RUN)):
            st.session_state["closed_loop_job_id"] = start_job("closed_loop", {
                "n_iterations": int(n_iterations),
                "base_volume": int(base_volume),
                "mutation_policy": mutation_policy.to_dict(),
                "official_run": OFFICIAL_RUN.name if OFFICIAL_RUN else None,
                "execution_mode": (
                    "fast_demo" if loop_execution_mode.startswith("Fast Demo")
                    else "offline_benchmark"
                ),
            })

        if st.session_state.get("closed_loop_job_id"):
            render_background_job(st.session_state["closed_loop_job_id"], "closed-loop")



        # Load existing results

        if 'loop_results' not in st.session_state and CLOSED_LOOP_RESULTS.exists():

            with open(CLOSED_LOOP_RESULTS) as f:

                st.session_state['loop_results'] = json.load(f)



    with col2:

        if 'loop_results' in st.session_state:

            loop_results = st.session_state['loop_results']



            # Helper: extract from either old flat or new holdout_metrics structure

            def get_m(r, key, default=0):

                if 'holdout_metrics' in r:

                    return r['holdout_metrics'].get(key, default)

                return r.get(key, default)



            st.info(

                "Iteration 0 is the clean baseline. Solid lines show the retained champion "
                "on fixed **selection calibration**; the grey dotted F1 line shows every "
                "candidate before acceptance or rollback. A candidate must strictly improve "
                "all calibration metrics and pass a pre-declared finite-sample safety gate "
                "on new attacks."

            )


            baseline = loop_results[0].get('holdout_metrics_before', {})
            iters      = [0] + [r['iteration'] for r in loop_results]
            pr_aucs    = [baseline.get('pr_auc', 0)] + [get_m(r, 'pr_auc') for r in loop_results]
            f1s        = [baseline.get('f1', 0)] + [get_m(r, 'f1') for r in loop_results]
            precisions = [baseline.get('precision', 0)] + [get_m(r, 'precision') for r in loop_results]
            recalls    = [baseline.get('recall', 0)] + [get_m(r, 'recall') for r in loop_results]
            fprs       = [baseline.get('fpr', 0)] + [get_m(r, 'fpr') for r in loop_results]
            candidate_f1s = [baseline.get('f1', 0)] + [
                r.get('candidate_holdout_metrics', {}).get('f1', get_m(r, 'f1'))
                for r in loop_results
            ]



            fig_improve = go.Figure()

            fig_improve.add_trace(go.Scatter(x=iters, y=pr_aucs, name='PR-AUC (calibration)',

                                             mode='lines+markers',

                                             line=dict(width=3, color='#e74c3c')))

            fig_improve.add_trace(go.Scatter(x=iters, y=f1s, name='F1 (calibration)',

                                             mode='lines+markers',

                                             line=dict(width=3, color='#3498db')))

            fig_improve.add_trace(go.Scatter(
                x=iters, y=candidate_f1s, name='Candidate F1 (pre-gate)',
                mode='lines+markers',
                line=dict(width=2, dash='dot', color='#7f8c8d'),
            ))

            fig_improve.add_trace(go.Scatter(x=iters, y=precisions, name='Precision',

                                             mode='lines+markers',

                                             line=dict(width=2, dash='dash', color='#2ecc71')))

            fig_improve.add_trace(go.Scatter(x=iters, y=recalls, name='Recall',

                                             mode='lines+markers',

                                             line=dict(width=2, dash='dash', color='#f39c12')))

            fig_improve.add_trace(go.Scatter(x=iters, y=fprs, name='FPR',

                                             mode='lines+markers',
                                             yaxis='y2',
                                             line=dict(width=2, dash='dot', color='#9b59b6')))

            fig_improve.update_layout(

                title="Retained Champion vs Candidate — Fixed Calibration",

                xaxis_title="Iteration", yaxis_title="Score",

                yaxis=dict(range=[0, 1]),
                yaxis2=dict(title="FPR", overlaying="y", side="right",
                            rangemode="tozero", showgrid=False),
                height=430

            )

            st.plotly_chart(fig_improve, use_container_width=True)



            # Summary table

            st.subheader("Iteration Summary — Frozen Holdout")

            summary_rows = [{
                'Iteration': 0,
                'PR-AUC': round(baseline.get('pr_auc', 0), 4),
                'F1': round(baseline.get('f1', 0), 4),
                'F1 Delta': 0.0,
                'Candidate F1': round(baseline.get('f1', 0), 4),
                'Precision': round(baseline.get('precision', 0), 4),
                'Recall': round(baseline.get('recall', 0), 4),
                'FPR': round(baseline.get('fpr', 0), 6),
                'Decision': 'Baseline',
                'Reason': '—',
                'Overfit Gap': '—',
                'Train Size': '—',
            }]

            for r in loop_results:

                og = r.get('overfit_gap', None)
                retained_f1 = get_m(r, 'f1')
                before_f1 = r.get('holdout_metrics_before', {}).get('f1', retained_f1)
                candidate_f1 = r.get('candidate_holdout_metrics', {}).get(
                    'f1', retained_f1
                )

                summary_rows.append({

                    'Iteration':   r['iteration'],

                    'PR-AUC':      round(get_m(r, 'pr_auc'), 4),

                    'F1':          round(retained_f1, 4),

                    'F1 Delta':    round(retained_f1 - before_f1, 4),

                    'Candidate F1': round(candidate_f1, 4),

                    'Precision':   round(get_m(r, 'precision'), 4),

                    'Recall':      round(get_m(r, 'recall'), 4),

                    'FPR':         round(get_m(r, 'fpr'), 6),

                    'Decision':    'Accepted' if r.get('accepted', True) else 'Rolled back',

                    'Reason':      r.get('rejection_reason') or 'All gates passed',

                    'Overfit Gap': round(og, 4) if og is not None else 'N/A',

                    'Train Size':  r.get('dataset_size', '?'),

                })

            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            mutation_rows = []
            for r in loop_results:
                before_mut = r.get('mutation_distribution_before', {})
                after_mut = r.get('mutation_distribution_after', {})
                if not before_mut or not after_mut:
                    continue
                mutation_rows.append({
                    "Iteration": r['iteration'],
                    "Targeted rows": r.get('mutation_targeted_fraud_rows', 0),
                    "Amount mean before": round(before_mut.get('amount_mean', 0), 2),
                    "Amount mean after": round(after_mut.get('amount_mean', 0), 2),
                    "Amount SD before": round(before_mut.get('amount_std', 0), 2),
                    "Amount SD after": round(after_mut.get('amount_std', 0), 2),
                    "Median gap before": round(before_mut.get('median_interarrival_seconds', 0), 1),
                    "Median gap after": round(after_mut.get('median_interarrival_seconds', 0), 1),
                    "Urgency before": round(before_mut.get('text_urgency_mean', 0), 3),
                    "Urgency after": round(after_mut.get('text_urgency_mean', 0), 3),
                    "Account age before": round(before_mut.get('account_age_days_mean', 0), 1),
                    "Account age after": round(after_mut.get('account_age_days_mean', 0), 1),
                    "Hops before": round(before_mut.get('effective_hop_count_mean', 0), 2),
                    "Hops after": round(after_mut.get('effective_hop_count_mean', 0), 2),
                    "Device unique ratio before": round(before_mut.get('unique_device_ratio', 0), 3),
                    "Device unique ratio after": round(after_mut.get('unique_device_ratio', 0), 3),
                    "IP unique ratio before": round(before_mut.get('unique_ip_ratio', 0), 3),
                    "IP unique ratio after": round(after_mut.get('unique_ip_ratio', 0), 3),
                    "Authentication before": str(before_mut.get('auth_distribution', {})),
                    "Authentication after": str(after_mut.get('auth_distribution', {})),
                })
            if mutation_rows:
                st.subheader("Applied Mutation Distributions")
                st.caption(
                    "These values are measured from the actual adversarial transactions "
                    "before and after the policy—not preview-only values."
                )
                st.dataframe(pd.DataFrame(mutation_rows), use_container_width=True,
                             hide_index=True)
                for r in loop_results:
                    if r.get('mutation_policy'):
                        with st.expander(f"Iteration {r['iteration']} mutation policy"):
                            st.json(r['mutation_policy'])



            # A separately generated challenge is never included in training.

            # Its before/after values expose the real effect of each iteration,

            # even when the safety gate rolls the candidate model back.

            challenge_rows = []

            for r in loop_results:

                before = r.get('challenge_metrics_before')

                after = r.get('challenge_metrics_after')

                if not before or not after:

                    continue

                challenge_rows.append({

                    'Iteration': r['iteration'],

                    'F1 Before': round(before.get('f1', 0), 4),

                    'F1 After': round(after.get('f1', 0), 4),

                    'F1 Delta': round(after.get('f1', 0) - before.get('f1', 0), 4),

                    'Recall Before': round(before.get('recall', 0), 4),

                    'Recall After': round(after.get('recall', 0), 4),

                    'Precision Before': round(before.get('precision', 0), 4),

                    'Precision After': round(after.get('precision', 0), 4),

                    'PR-AUC Before': round(before.get('pr_auc', 0), 4),

                    'PR-AUC After': round(after.get('pr_auc', 0), 4),

                    'FPR Before': round(before.get('fpr', 0), 6),

                    'FPR After': round(after.get('fpr', 0), 6),

                    'Extra FP': r.get('challenge_pareto_gate', {}).get(
                        'observed_false_positive_delta', '—'
                    ),

                    'Safety Gate': (
                        'PASS' if r.get('challenge_pareto_gate', {}).get('passed')
                        else 'FAIL'
                    ),

                })

            if challenge_rows:

                st.subheader("Iteration Effect — Fresh Adversarial Validation")

                st.caption(

                    "Before and after use the same newly generated cohort for each "
                    "iteration. These rows are never used for training; they are a "
                    "declared selection safety gate. The final audit below remains untouched."

                )

                st.dataframe(pd.DataFrame(challenge_rows), use_container_width=True,

                             hide_index=True)

            final_record = loop_results[-1]
            final_before = final_record.get('final_audit_metrics_before')
            final_after = final_record.get('final_audit_metrics_after')
            if final_before and final_after:
                st.subheader("Untouched Final Audit — Scored Once After Selection")
                final_rows = []
                delta_intervals = final_record.get(
                    'final_audit_metric_delta_intervals', {}
                )
                for key, label, lower_better in [
                    ('f1', 'F1', False), ('precision', 'Precision', False),
                    ('recall', 'Recall', False), ('pr_auc', 'PR-AUC', False),
                    ('roc_auc', 'ROC-AUC', False), ('fpr', 'FPR', True),
                    ('macro_vector_recall', 'Macro Vector Recall', False),
                ]:
                    interval = delta_intervals.get(key, {})
                    before_value = interval.get('before', final_before.get(key, 0))
                    after_value = interval.get('after', final_after.get(key, 0))
                    delta = interval.get('delta', after_value - before_value)
                    improved = delta < 0 if lower_better else delta > 0
                    unchanged = abs(delta) < 1e-12
                    final_rows.append({
                        'Metric': label,
                        'Before': round(before_value, 6),
                        'After': round(after_value, 6),
                        'Delta': round(delta, 6),
                        'Paired 95% CI': (
                            f"[{interval['lower']:.6f}, {interval['upper']:.6f}]"
                            if interval else 'legacy result'
                        ),
                        'Outcome': 'Unchanged' if unchanged else (
                            'Improved' if improved else 'Regressed'
                        ),
                    })
                st.dataframe(pd.DataFrame(final_rows), use_container_width=True,
                             hide_index=True)
                audit_outcome = final_record.get('final_audit_outcome', {})
                classification = audit_outcome.get('outcome')
                if classification == 'SUCCESS':
                    st.success(
                        "SUCCESS — both predeclared primary endpoints improved "
                        "and precision/FPR safety constraints passed."
                    )
                elif classification == 'FAILED':
                    st.error(
                        "FAILED — at least one predeclared primary endpoint regressed."
                    )
                elif classification == 'MIXED':
                    st.warning(
                        "MIXED — efficacy is not a clean failure, but not every primary "
                        "endpoint and safety constraint passed. No post-audit retuning occurred."
                    )
                else:
                    st.info("Legacy final-audit result; no endpoint classification recorded.")



            # Per-vector breakdown with N counts

            st.subheader("Per-Vector Detection — Selection Calibration")

            st.caption(

                "Rows marked LOW-N have fewer than 30 calibration examples. "

                "100% recall on N<10 is statistically unreliable — flagged with ***."

            )

            for r in loop_results:

                pv = r.get('per_vector_after') or r.get('per_vector_before', {})

                if not pv:

                    continue

                with st.expander(f"Iteration {r['iteration']} — per-vector detail"):

                    rows = []

                    for ftype, stats in sorted(pv.items(),

                                               key=lambda x: x[1].get('recall', 0)):

                        n = stats.get('n_test_holdout', '?')

                        rec = stats.get('recall', 0)

                        # A fraud-type slice contains only positives, so precision
                        # is not identifiable there. Show the measurable capture
                        # rate instead of the old misleading '~Precision' label.
                        prec = stats.get('recall', 0)

                        reliable = stats.get('reliable', True)

                        if not reliable and rec >= 0.95:

                            note = f"*** UNRELIABLE HIGH RECALL (N={n}) ***"

                        elif not reliable:

                            note = f"Low-N ({n}) — interpret cautiously"

                        else:

                            note = "OK"

                        rows.append({

                            'Fraud Type':  ftype,

                            'Holdout N':   n,

                            'Recall':      f"{rec*100:.1f}%",

                            'Capture Rate': f"{prec*100:.1f}%",

                            'Note':        note,

                        })

                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)



            # Adversarial re-weighting details

            with st.expander("Adversarial Re-weighting (cap=30% per vector prevents memorisation)"):

                for r in loop_results:

                    st.markdown(f"**Iteration {r['iteration']}** — attack mix emphasising detection gaps:")

                    if 'fraud_mix' in r:

                        mix_df = pd.DataFrame(list(r['fraud_mix'].items()),

                                              columns=['Agent', 'Weight'])

                        mix_df = mix_df.sort_values('Weight', ascending=False)

                        fig_mix = px.bar(mix_df, x='Weight', y='Agent', orientation='h',

                                         color='Weight', color_continuous_scale='Reds')

                        fig_mix.update_layout(height=300, showlegend=False)

                        st.plotly_chart(fig_mix, use_container_width=True)

                    st.divider()

        else:

            st.info("Run the closed-loop or load previous results to see improvement metrics.")



# ── Footer ──

st.divider()

st.caption("AI Defense Lab for Payment Security | Team Codestorm")
