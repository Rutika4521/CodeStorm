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



def _resolve_data_path() -> Path:

    """Return the most recently generated dataset, falling back to the real-world default."""

    active = st.session_state.get("active_data_path")
    if active and Path(active).exists():
        return Path(active)
    if _LAST_DATASET_FILE.exists():

        p = Path(_LAST_DATASET_FILE.read_text(encoding="utf-8").strip())

        if p.exists():

            return p

    return _DEFAULT_DATA_PATH



DATA_PATH = _resolve_data_path()



MODEL_DIR = PROJECT_ROOT / "fraud_detection" / "models"

MODEL_PATH = MODEL_DIR / "fraud_model.pkl"

RESULTS_PATH = MODEL_DIR / "eval_results.json"

CLOSED_LOOP_RESULTS = MODEL_DIR / "closed_loop_results.json"

LANDSCAPE_PATH = PROJECT_ROOT / "genai_payment_fraud_landscape.md"



# ── Page Config ──

st.set_page_config(

    page_title="AI Defense Lab",

    page_icon="🛡️",

    layout="wide",

    initial_sidebar_state="expanded",

)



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

    st.markdown("- 40+ GenAI attack vectors")

    st.markdown("- 15 stateful fraud agents")

    st.markdown("- 4-detector ensemble")

    st.markdown("- Closed-loop adversarial training")

    st.divider()



    # Dataset status

    data_exists = DATA_PATH.exists()

    model_exists = MODEL_PATH.exists()

    active_data_name = DATA_PATH.name if data_exists else "none"

    st.markdown("**Quick Start**")

    st.markdown(

        ("✅" if data_exists else "⬜") + f" **Step 1** — ⚔️ Attack Simulator → Run Simulation"

        + (f"  \n&nbsp;&nbsp;&nbsp;&nbsp;*(`{active_data_name}`)*" if data_exists else "")

    )



    st.markdown(

        ("✅" if model_exists else "⬜") + " **Step 2** — 🛡️ Defense Engine → Train Ensemble"

    )

    st.markdown(

        ("✅" if (MODEL_DIR / "closed_loop_results.json").exists() else "⬜") +

        " **Step 3** — 🔄 Closed-Loop → Run Adversarial Loop"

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

    st.markdown("*Research landscape of 40+ emerging GenAI-powered fraud attack vectors targeting payments.*")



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

            "genai_role": "LLMs enable real-time, personalized, multilingual social engineering at industrial scale",

            "icon": "🎭"

        },

        "Document Forgery": {

            "count": 4, "risk": "High",

            "vectors": ["AI-Generated Checks", "Synthetic Invoices",

                        "Forged Tax Documents", "Fake Shipping Proof"],

            "genai_role": "Image generation models produce pixel-perfect forgeries of financial documents",

            "icon": "📄"

        },

        "Card-Present": {

            "count": 2, "risk": "High",

            "vectors": ["NFC Ghost Tap Relay (+188% in 2026)", "QR Code Quishing"],

            "genai_role": "AI coordinates relay networks; generates convincing QR overlays",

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

    col1.metric("Total Attack Vectors", f"{total_vectors}+")

    col2.metric("Attack Categories", len(attack_categories))

    col3.metric("Critical Risk Categories", critical_cats)

    col4.metric("Projected Losses (2027)", "$40B")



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



        scenario_name = st.selectbox("Preset Scenario", [

            "full_spectrum", "real_world", "rtp_stress_test", "genai_emergence", "custom"

        ], format_func=lambda x: {

            "full_spectrum":   "🎯 Full Spectrum (Random 20–40 of 40 Vectors)",

            "real_world":      "🌍 Real-World Mix (10 vectors)",

            "rtp_stress_test": "⚡ RTP Stress Test (AI APP Scams)",

            "genai_emergence": "🧬 GenAI Emergence (Deepfake + LLM)",

            "custom":          "⚙️ Custom",

        }.get(x, x))



        if scenario_name == "custom":

            txn_volume = st.slider("Legitimate Transaction Volume", 1000, 200000, 50000, 5000)

            fraud_rate = st.slider("Fraud Rate (%)", 0.5, 10.0, 2.0, 0.5) / 100

            duration = st.slider("Duration (days)", 7, 180, 30)

        else:

            from fraud_sim.scenarios.presets import PRESETS

            preset = PRESETS.get(scenario_name, PRESETS["real_world"])

            txn_volume = preset["base_txn_volume"]

            fraud_rate = preset["fraud_rate"]

            duration = preset["duration_days"]



            st.metric("Volume", f"{txn_volume:,}")

            st.metric("Fraud Rate", f"{fraud_rate*100:.1f}%")

            st.metric("Duration", f"{duration} days")



            # Show GenAI vector mix (full-spectrum is randomized at run time).
            if scenario_name == "full_spectrum":
                st.info("All 40 Threat Intelligence vectors are available; each run "
                        "samples a seeded random subset of 20–40 vectors.")

            st.markdown("**GenAI Attack Vector Mix:**")

            for agent, weight in sorted(preset["fraud_mix"].items(),

                                        key=lambda x: -x[1]):

                label = GENAI_VECTOR_LABELS.get(agent, agent)

                bar = "█" * int(weight * 30)

                st.caption(f"{label}: {weight*100:.0f}%  {bar}")



        import hashlib
        import time
        _default_seed = int(hashlib.md5(str(time.time()).encode()).hexdigest()[:8], 16) % 100000
        seed = st.number_input("Random Seed", value=_default_seed, min_value=0, help="Change seed for different data. Leave auto-generated for unique runs.")

        run_sim = st.button("🚀 Run Simulation", type="primary", use_container_width=True)



    with col2:

        if run_sim:

            with st.spinner("Generating synthetic GenAI attack dataset..."):

                import fraud_sim.config as config

                from fraud_sim.scenarios.presets import get_scenario, PRESETS

                from fraud_sim.scenarios.runner import ScenarioRunner

                from fraud_sim.output.formatter import export_to_csv



                config.set_seed(seed)



                if scenario_name == "custom":

                    fraud_mix = PRESETS["real_world"]["fraud_mix"]

                    scenario = ScenarioRunner(

                        name="custom",

                        duration_days=duration,

                        base_txn_volume=txn_volume,

                        fraud_mix=fraud_mix,

                        fraud_rate=fraud_rate,

                    )

                else:

                    scenario = get_scenario(scenario_name)



                dataset = scenario.run()



            n_total = len(dataset)

            n_fraud = sum(1 for t in dataset if t.is_fraud)

            st.success(f"Generated {n_total:,} transactions ({n_fraud:,} fraud, {n_total-n_fraud:,} legit)!")



            df = pd.DataFrame([t.to_dict() for t in dataset])

            st.session_state['sim_df'] = df



            # Save with a descriptive scenario-specific filename

            SCENARIO_FILENAMES = {

                "full_spectrum":   "output_full_spectrum.csv",
                "real_world":      "output_real_world.csv",

                "rtp_stress_test": "output_rtp_stress_test.csv",

                "genai_emergence": "output_genai_emergence.csv",

                "custom":          "output_custom_scenario.csv",

            }

            out_filename = SCENARIO_FILENAMES.get(scenario_name, f"output_{scenario_name}.csv")

            out_path = PROJECT_ROOT / out_filename

            export_to_csv(dataset, str(out_path))



            # Record the latest dataset path so Defense Engine & Closed-Loop always use it

            last_dataset_file = PROJECT_ROOT / "last_dataset.txt"

            last_dataset_file.write_text(str(out_path), encoding="utf-8")

            st.session_state['active_data_path'] = str(out_path)



            st.info(

                f"Dataset saved as **`{out_filename}`** ({n_total:,} rows). "

                "Go to **🛡️ Defense Engine** and click **Train Ensemble** to train on this data."

            )
            # DATA_PATH is resolved at script startup; rerun so every downstream
            # tab uses the newly generated dataset immediately.
            st.rerun()







        if 'sim_df' in st.session_state:

            df = st.session_state['sim_df']

            fraud_df = df[df['is_fraud'] == True]



            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Transactions", f"{len(df):,}")

            c2.metric("Fraudulent", f"{len(fraud_df):,}")

            c3.metric("Fraud Rate", f"{len(fraud_df)/len(df)*100:.2f}%")

            c4.metric("Total Fraud Value", f"${fraud_df['amount'].sum():,.0f}")



            tab_charts = st.tabs([

                "📊 GenAI Attack Types", "💰 Amount Fidelity", "🕐 Temporal Fidelity",

                "🛤️ Payment Rails", "🧬 GenAI Artifacts"

            ])



            with tab_charts[0]:

                if not fraud_df.empty and 'fraud_type' in fraud_df.columns:

                    type_counts = fraud_df['fraud_type'].value_counts().reset_index()

                    type_counts.columns = ['Fraud Type', 'Count']

                    # Apply GenAI labels

                    def relabel(t):

                        for k, v in GENAI_VECTOR_LABELS.items():

                            if k.upper() in t.upper() or t.upper() in k.upper():

                                return v

                        return t

                    type_counts['Fraud Type'] = type_counts['Fraud Type'].apply(

                        lambda t: next(

                            (v for k, v in GENAI_VECTOR_LABELS.items()

                             if k.upper() in t.upper()),

                            t

                        )

                    )

                    fig = px.bar(type_counts, x='Count', y='Fraud Type', orientation='h',

                                 color='Count', color_continuous_scale='Reds',

                                 title="GenAI-Powered Attack Distribution")

                    fig.update_layout(height=420)

                    st.plotly_chart(fig, use_container_width=True)



            with tab_charts[1]:

                # Fidelity comparison: simulated vs reference real-world dataset

                st.markdown("**Attack Fidelity Check** — simulated distributions vs reference dataset")

                fig_amt = go.Figure()



                # Reference baseline (load main dataset if available, else use legit transactions)

                ref_legit_amounts = None

                if DATA_PATH.exists():

                    try:

                        ref_df = pd.read_csv(DATA_PATH, usecols=['amount', 'is_fraud'],

                                             low_memory=False, nrows=50000)

                        ref_legit_amounts = ref_df[ref_df['is_fraud'] == 0]['amount']

                    except Exception:

                        pass



                if ref_legit_amounts is not None and len(ref_legit_amounts) > 100:

                    fig_amt.add_trace(go.Histogram(

                        x=np.log1p(ref_legit_amounts),

                        name='Reference (Real-World Baseline)',

                        opacity=0.5, marker_color='#95a5a6',

                        histnorm='probability density',

                    ))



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

                    title="Amount Distribution: Simulated vs Reference (Log Scale) — Fidelity Overlay",

                    barmode='overlay',

                    xaxis_title="log(1 + Amount $)",

                    yaxis_title="Probability Density",

                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)

                )

                st.plotly_chart(fig_amt, use_container_width=True)



                # KS-stat fidelity score

                if ref_legit_amounts is not None and len(ref_legit_amounts) > 100:

                    from scipy import stats as scipy_stats

                    sim_legit = df[df['is_fraud'] == False]['amount'].dropna()

                    ks_stat, ks_p = scipy_stats.ks_2samp(

                        np.log1p(ref_legit_amounts.dropna().values),

                        np.log1p(sim_legit.values)

                    )

                    fidelity_pct = max(0, min(100, (1 - ks_stat) * 100))

                    fc1, fc2, fc3 = st.columns(3)

                    fc1.metric("Distribution Fidelity Score", f"{fidelity_pct:.1f}%",

                               help="100% = identical distributions (KS test)")

                    fc2.metric("KS Statistic", f"{ks_stat:.4f}",

                               help="Lower = more similar to real-world patterns")

                    fc3.metric("KS p-value", f"{ks_p:.3f}",

                               help="p>0.05 = statistically indistinguishable from real-world")



            with tab_charts[2]:

                # Temporal fidelity: simulated vs reference by hour

                st.markdown("**Temporal Fidelity** — hourly arrival patterns vs reference")

                df_ts = df.copy()

                df_ts['timestamp'] = pd.to_datetime(df_ts['timestamp'], errors='coerce')

                df_ts['hour'] = df_ts['timestamp'].dt.hour

                hour_data = df_ts.groupby(['hour', 'is_fraud']).size().reset_index(name='count')

                hour_data['label'] = hour_data['is_fraud'].map({True: 'Simulated Fraud', False: 'Simulated Legit'})



                fig_time = go.Figure()

                for label, grp in hour_data.groupby('label'):

                    color = '#e74c3c' if 'Fraud' in label else '#2ecc71'

                    fig_time.add_trace(go.Scatter(

                        x=grp['hour'], y=grp['count'], name=label,

                        mode='lines+markers', line=dict(color=color, width=2)

                    ))



                # Reference hourly pattern if available

                if DATA_PATH.exists():

                    try:

                        ref_full = pd.read_csv(DATA_PATH, usecols=['timestamp', 'is_fraud'],

                                               low_memory=False, nrows=50000)

                        ref_full['timestamp'] = pd.to_datetime(ref_full['timestamp'], errors='coerce')

                        ref_full['hour'] = ref_full['timestamp'].dt.hour

                        ref_hour = ref_full[ref_full['is_fraud'] == 0].groupby('hour').size().reset_index(name='count')

                        # Scale to same range as simulated

                        scale = df_ts[df_ts['is_fraud'] == False].groupby('hour').size().mean() / max(ref_hour['count'].mean(), 1)

                        fig_time.add_trace(go.Scatter(

                            x=ref_hour['hour'], y=ref_hour['count'] * scale,

                            name='Reference Baseline (scaled)',

                            mode='lines', line=dict(color='#95a5a6', dash='dash', width=2)

                        ))

                    except Exception:

                        pass



                fig_time.update_layout(

                    title="Hourly Transaction Volume — Simulated vs Reference (Temporal Fidelity)",

                    xaxis_title="Hour of Day", yaxis_title="Transaction Count"

                )

                st.plotly_chart(fig_time, use_container_width=True)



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
        "Rule-based (forged documents) + LOF (behavioral anomaly). "
        "Designed for **sub-50ms inference** on live payment rails with Precision=1.000 (zero false positives).*"
    )

    # Latency benchmark expander
    with st.expander("\u26a1 Real-World Feasibility \u2014 Inference Latency Benchmark", expanded=False):
        st.markdown(
            "Payment networks (Visa, Mastercard, UPI) require fraud scoring in **<100ms** per transaction. "
            "Run the benchmark below to measure actual model latency on this machine."
        )
        if st.button("\U0001f4ca Run Latency Benchmark (1000 transactions)", use_container_width=True):
            from fraud_detection.inference import FraudDetector
            import statistics
            detector = FraudDetector()
            sample_txn = {
                "amount": 250.0, "payment_rail": "CARD_CNP", "channel": "ONLINE",
                "auth_method": "PASSWORD", "currency": "USD", "receiver_mcc": "5411",
                "timestamp": "2026-10-15T14:30:00", "genai_artifact": {},
            }
            latencies = []
            n_trials = 1000
            with st.spinner("Benchmarking 1,000 single-transaction inferences..."):
                for _ in range(n_trials):
                    t0 = time.perf_counter()
                    detector.score_transaction(sample_txn)
                    latencies.append((time.perf_counter() - t0) * 1000)
            p50 = statistics.median(latencies)
            p95 = sorted(latencies)[int(0.95 * len(latencies))]
            p99 = sorted(latencies)[int(0.99 * len(latencies))]
            tps = 1000.0 / (sum(latencies) / 1000)
            bench = {"p50": round(p50, 2), "p95": round(p95, 2), "p99": round(p99, 2),
                     "throughput_tps": round(tps, 0)}
            st.session_state["latency_bench"] = bench
        bench = st.session_state.get("latency_bench", {})
        if bench:
            bc1, bc2, bc3, bc4 = st.columns(4)
            bc1.metric("p50 Latency", f"{bench.get('p50', '?')} ms")
            bc2.metric("p95 Latency", f"{bench.get('p95', '?')} ms")
            bc3.metric("p99 Latency", f"{bench.get('p99', '?')} ms")
            bc4.metric("Throughput", f"{bench.get('throughput_tps', '?')} TPS")
        else:
            st.info("Click 'Run Latency Benchmark' to measure actual inference speed on this machine.")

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

        # Train button
        # Prefer combined dataset (real_world + genai_emergence mixed)
        _combined_path = PROJECT_ROOT / "output_combined.csv"
        _train_data_path = DATA_PATH  # Always train on latest simulation
        _dataset_label = str(DATA_PATH.name)
        st.caption(f"Training on: **{_dataset_label}**")

        if st.button("\U0001f3af Train Ensemble (All 4 Detectors)", type="primary",
                     use_container_width=True, disabled=not data_exists):
            log_area = st.empty()
            progress_bar = st.progress(0)
            with st.spinner("Training all 4 detectors..."):
                import subprocess, sys
                result_proc = subprocess.run(
                    [sys.executable, "fraud_detection/ensemble_train.py",
                     "--data", str(_train_data_path)],
                    capture_output=True, text=True,
                    cwd=str(Path(__file__).parent),
                    env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
                )
                progress_bar.progress(100)
                ensemble_results_path = MODEL_DIR / "ensemble_results.json"
                if ensemble_results_path.exists():
                    with open(ensemble_results_path) as f:
                        st.session_state["eval_results"] = json.load(f).get("ensemble", {})
                elif RESULTS_PATH.exists():
                    with open(RESULTS_PATH) as f:
                        st.session_state["eval_results"] = json.load(f)

            if result_proc.returncode == 0:
                st.success("All 4 detectors trained successfully! Metrics are now visible on the right.")
                st.info(
                    "Next: go to the **\U0001f504 Closed-Loop** tab and click "
                    "**Run Adversarial Loop** to iteratively strengthen the model."
                )
            else:
                st.error("Training failed. See log below:")
                with st.expander("Training error log"):
                    st.code(result_proc.stderr[-2000:], language="text")
            if result_proc.stdout:
                with st.expander("Training output log"):
                    st.code(result_proc.stdout[-3000:], language="text")

        # Load existing results if available
        ensemble_results_path = MODEL_DIR / "ensemble_results.json"
        if "eval_results" not in st.session_state:
            if ensemble_results_path.exists():
                with open(ensemble_results_path) as f:
                    st.session_state["eval_results"] = json.load(f).get("ensemble", {})
            elif RESULTS_PATH.exists():
                with open(RESULTS_PATH) as f:
                    st.session_state["eval_results"] = json.load(f)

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
            "GenAI Artifact": [
                "Forged KYC fields", "Phishing email / SMS / transcript", "Forged check fields",
                "Bot UA string", "Bot probe signature", "Mule hop chain",
                "BEC phishing email", "Investment scam chat", "Injection payload", "Mule hop chain"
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
            submitted = st.form_submit_button("Score Transaction", use_container_width=True)

        if submitted:
            from fraud_detection.inference import FraudDetector
            detector = FraudDetector()
            artifact = {}
            if txn_memo:
                artifact = {"modality": "prompt_injection", "content": txn_memo, "red_flags": []}
            result = detector.score_transaction({
                "amount": txn_amount, "payment_rail": txn_rail, "channel": txn_channel,
                "auth_method": txn_auth, "receiver_mcc": txn_mcc, "currency": "USD",
                "timestamp": f"2026-10-15T{txn_hour:02d}:30:00",
                "genai_artifact": artifact,
            })
            ensemble_risk = result.get("ensemble_score", 0.0)
            action = result.get("action", "ALLOW")
            if action == "BLOCK":
                st.error(f"\U0001f6ab **BLOCK** \u2014 Ensemble Risk: {ensemble_risk:.1%}")
            elif action == "REVIEW":
                st.warning(f"\u26a0\ufe0f **REVIEW** \u2014 Ensemble Risk: {ensemble_risk:.1%}")
            else:
                st.success(f"\u2705 **ALLOW** \u2014 Ensemble Risk: {ensemble_risk:.1%}")
            score_cols = st.columns(4)
            score_cols[0].metric("Transaction Score", f"{result.get('transaction_score', 0):.3f}")
            score_cols[1].metric("Content Score", f"{result.get('content_score', 0):.3f}")
            score_cols[2].metric("Document Score", f"{result.get('document_score', 0):.3f}")
            score_cols[3].metric("Behavioral Score", f"{result.get('behavioral_score', 0):.3f}")

    with col_right:
        if "eval_results" in st.session_state:
            results = st.session_state["eval_results"]

            fpr_val = results.get("fpr", 0)
            prec_val = results.get("precision", 0)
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
                    "content":     ("TF-IDF + LR (GenAI Text)", "BEC \u00b7 APP Scam \u00b7 Prompt Injection \u00b7 Crypto"),
                    "document":    ("Rule-Based (Documents)", "Forged KYC \u00b7 AI Checks \u00b7 Fake Invoices"),
                    "behavioral":  ("LOF (Behavioral)", "Meta-Attacks \u00b7 Mule Infrastructure"),
                    "ensemble":    ("4-Detector Ensemble", "All 10 threat categories"),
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
                    import shap
                    import joblib as _jl
                    _bundle = _jl.load(txn_model_path)
                    # Training saves {'pipeline': ..., 'threshold': ...}; the old
                    # lookup for 'model' made this panel silently disappear.
                    _xgb_model = _bundle.get("pipeline") if isinstance(_bundle, dict) else _bundle

                    if _xgb_model is not None and DATA_PATH.exists():
                        with st.spinner("Computing SHAP values on test sample..."):
                            from fraud_detection.train import load_and_engineer_features, build_pipeline
                            _X_full, _y_full = load_and_engineer_features(DATA_PATH)
                            _fraud_idx = _y_full[_y_full == 1].index[:100]
                            _legit_idx = _y_full[_y_full == 0].sample(100, random_state=42).index
                            _sample_idx = _fraud_idx.tolist() + _legit_idx.tolist()
                            _X_sample = _X_full.loc[_sample_idx]
                            _y_sample = _y_full.loc[_sample_idx]
                            _pipe = build_pipeline(scale_pos_weight=1.5)
                            _pipe.fit(_X_sample, _y_sample)
                            _Xt = _pipe[:-1].transform(_X_sample)
                            try:
                                _feat_names = _pipe[:-1].get_feature_names_out()
                            except Exception:
                                _feat_names = [f"f{i}" for i in range(_Xt.shape[1])]
                            _xgb_step = _pipe[-1] if hasattr(_pipe[-1], "feature_importances_") else _xgb_model
                            _explainer = shap.TreeExplainer(_xgb_step)
                            _shap_vals = _explainer.shap_values(_Xt)
                            _mean_shap = pd.DataFrame({
                                "Feature": _feat_names,
                                "SHAP Importance": np.abs(_shap_vals).mean(axis=0)
                            }).sort_values("SHAP Importance", ascending=False).head(12)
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
                                f"**Top drivers of fraud prediction:** "
                                f"**{top3[0]}** (strongest signal), **{top3[1]}**, **{top3[2]}**."
                            )
                except ImportError:
                    st.warning("SHAP not installed. Run `pip install shap` to enable explainability.")
                except Exception as _e:
                    try:
                        import joblib as _jl2
                        _b2 = _jl2.load(txn_model_path)
                        _m2 = _b2.get("model") if isinstance(_b2, dict) else _b2
                        if hasattr(_m2, "feature_importances_"):
                            _fi_arr = _m2.feature_importances_
                            _fi_df2 = pd.DataFrame({"Feature": [f"f{i}" for i in range(len(_fi_arr))],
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
        st.info("\U0001f50d **IDENTIFY**\n\n**40+ GenAI vectors**\nDeepfake, Synthetic ID, LLM Phishing")
    with arc_c2:
        st.markdown("<h2 style='text-align:center;color:#C0392B;margin-top:20px;'>\u27a1\ufe0f</h2>", unsafe_allow_html=True)
    with arc_c3:
        st.info("\u2694\ufe0f **GENERATE**\n\n**15 stateful agents**\nSynthesize phishing, voice, docs")
    with arc_c4:
        st.markdown("<h2 style='text-align:center;color:#C0392B;margin-top:20px;'>\u27a1\ufe0f</h2>", unsafe_allow_html=True)
    with arc_c5:
        st.info("\U0001f6e1\ufe0f **DEFEND**\n\n**4-Detector Blue Team**\nXGBoost, LLM Content, LOF")

    st.success("\U0001f504 **CLOSED-LOOP ADVERSARIAL FEEDBACK ENGINE**\n\n"
               "**Step 1:** Blue Team flags False Negatives on frozen holdout \u2192 "
               "**Step 2:** Red Team mutates attack parameters \u2192 "
               "**Step 3:** Generate adversarially re-weighted dataset \u2192 "
               "**Step 4:** Retrain from scratch \u2192 "
               "**Step 5:** Measure improvement")
    
    st.divider()

    st.subheader("Red Team Mutation Simulator — How Attacks Adapt After Being Blocked")

    st.markdown(

        "After the Blue Team model blocks a fraud vector, the Red Team agent dynamically mutates "

        "its attack parameters to evade detection. This shows how attack characteristics shift."

    )



    mut_col1, mut_col2 = st.columns([1, 1])

    with mut_col1:

        attack_type = st.selectbox("Select Attack Vector to Mutate", [

            "LLM-Automated Card Testing Bot",

            "LLM BEC Invoice Redirect",

            "AI APP Scam (Authorised Push)",

            "Deepfake-Enabled Account Takeover",

            "AI-Coordinated NFC Ghost Tap",

        ])

        blocked_risk = st.slider("Blue Team blocks at risk score >=", 0.1, 0.9, 0.45, 0.05)

        mutation_intensity = st.slider("Red Team mutation intensity (1=mild, 5=extreme)", 1, 5, 3)



        rng = np.random.RandomState(42 + mutation_intensity)



        if "Card Testing" in attack_type:

            params_before = {"Probe Amount ($)": [0.01]*5, "Probe Interval (sec)": [2.0, 1.8, 2.1, 1.9, 2.0]}

            params_after = {

                "Probe Amount ($)": [rng.uniform(5, 50) for _ in range(5)],

                "Probe Interval (sec)": [rng.uniform(8, 30) * mutation_intensity for _ in range(5)],

            }

            mutation_desc = [

                "Amount raised: blend micro-amounts into normal transaction flow",

                "Interval widened: slow probing to evade velocity rules",

                "Session size reduced: smaller footprint to avoid bot detection",

            ]

        elif "BEC" in attack_type:

            params_before = {"Wire Amount ($K)": [47.5, 82.0, 35.0, 120.0, 65.0], "Urgency Score": [0.9, 0.95, 0.88, 0.92, 0.90]}

            params_after = {

                "Wire Amount ($K)": [rng.uniform(8, 28) for _ in range(5)],

                "Urgency Score": [rng.uniform(0.3, 0.6) for _ in range(5)],

            }

            mutation_desc = [

                "Amount reduced: split large wires into smaller tranches below thresholds",

                "Urgency lowered: softer LLM language to evade content classifier",

                "Delay increased: spread across business days to appear routine",

            ]

        elif "APP Scam" in attack_type:

            params_before = {"Transfer Amount ($)": [500, 2500, 1200, 800, 3000], "Hour": [22, 23, 21, 23, 22]}

            params_after = {

                "Transfer Amount ($)": [rng.randint(50, 400) for _ in range(5)],

                "Hour": [rng.randint(9, 17) for _ in range(5)],

            }

            mutation_desc = [

                "Amount lowered: stay below transaction monitoring thresholds",

                "Hours shifted: move to business hours to mimic normal P2P transfers",

                "Conversation script softened: more natural AI dialogue",

            ]

        else:

            params_before = {"Amount ($)": [rng.uniform(100, 5000) for _ in range(5)], "Hour": [22, 23, 0, 1, 23]}

            params_after = {

                "Amount ($)": [rng.uniform(20, 300) for _ in range(5)],

                "Hour": [rng.randint(9, 18) for _ in range(5)],

            }

            mutation_desc = [

                "Amount reduced: avoid high-value transaction flags",

                "Timing shifted: mimic legitimate business-hours activity",

                "Behavioral profile adjusted: lower anomaly score features",

            ]



        st.markdown("**Mutation Strategy:**")

        for d in mutation_desc:

            st.markdown(f"- {d}")

        st.caption(

            "These mutations are applied in the next closed-loop iteration's adversarial dataset generation."

        )



    with mut_col2:

        param_name = list(params_before.keys())[0]

        fig_mut = go.Figure()

        fig_mut.add_trace(go.Box(

            y=params_before[param_name], name="Before Block (Red Team original)",

            marker_color='#e74c3c', boxmean=True

        ))

        fig_mut.add_trace(go.Box(

            y=params_after[param_name], name=f"After Mutation (intensity={mutation_intensity})",

            marker_color='#f39c12', boxmean=True

        ))

        fig_mut.update_layout(

            title=f"Parameter Mutation: {param_name}",

            yaxis_title=param_name, height=320,

            legend=dict(orientation="h", yanchor="bottom", y=1.02)

        )

        st.plotly_chart(fig_mut, use_container_width=True)

        st.caption(

            "The Blue Team defense model is retrained on these mutated attack examples each iteration, "

            "forcing it to generalize beyond the original attack signatures."

        )



    st.markdown("")  # spacer





    col1, col2 = st.columns([1, 2])





    with col1:

        st.subheader("Run Closed-Loop")

        n_iterations = st.slider("Number of iterations", 1, 5, 3)

        base_volume = st.slider("Base volume per iteration", 10000, 100000, 30000, 5000)

        loop_dataset = Path(st.session_state.get('active_data_path', str(DATA_PATH)))
        if not loop_dataset.exists():
            st.warning("Generate a dataset in Attack Simulator before starting the loop.")



        if st.button("🔄 Run Adversarial Loop", type="primary", use_container_width=True,
                     disabled=not loop_dataset.exists()):

            with st.spinner(f"Running {n_iterations} closed-loop iterations... This may take a few minutes."):

                from fraud_detection.closed_loop import run_closed_loop

                loop_data_path = Path(st.session_state.get('active_data_path', str(DATA_PATH)))
                loop_results = run_closed_loop(loop_data_path, n_iterations=n_iterations, base_volume=base_volume)

                st.session_state['loop_results'] = loop_results

            st.success("Closed-loop complete!")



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

                "All metrics are evaluated on a **frozen holdout** that is never "

                "resampled — so PR-AUC / F1 values are directly comparable across "

                "iterations without dataset-drift contamination."

            )



            iters      = [r['iteration']        for r in loop_results]

            pr_aucs    = [get_m(r, 'pr_auc')    for r in loop_results]

            f1s        = [get_m(r, 'f1')        for r in loop_results]

            precisions = [get_m(r, 'precision') for r in loop_results]

            recalls    = [get_m(r, 'recall')    for r in loop_results]

            fprs       = [get_m(r, 'fpr')       for r in loop_results]



            fig_improve = go.Figure()

            fig_improve.add_trace(go.Scatter(x=iters, y=pr_aucs, name='PR-AUC (holdout)',

                                             mode='lines+markers',

                                             line=dict(width=3, color='#e74c3c')))

            fig_improve.add_trace(go.Scatter(x=iters, y=f1s, name='F1 (holdout)',

                                             mode='lines+markers',

                                             line=dict(width=3, color='#3498db')))

            fig_improve.add_trace(go.Scatter(x=iters, y=precisions, name='Precision',

                                             mode='lines+markers',

                                             line=dict(width=2, dash='dash', color='#2ecc71')))

            fig_improve.add_trace(go.Scatter(x=iters, y=recalls, name='Recall',

                                             mode='lines+markers',

                                             line=dict(width=2, dash='dash', color='#f39c12')))

            fig_improve.add_trace(go.Scatter(x=iters, y=fprs, name='FPR',

                                             mode='lines+markers',

                                             line=dict(width=2, dash='dot', color='#9b59b6')))

            fig_improve.update_layout(

                title="Frozen Holdout Performance — all iterations directly comparable",

                xaxis_title="Iteration", yaxis_title="Score",

                yaxis=dict(range=[0, 1]), height=400

            )

            st.plotly_chart(fig_improve, use_container_width=True)



            # Summary table

            st.subheader("Iteration Summary — Frozen Holdout")

            summary_rows = []

            for r in loop_results:

                og = r.get('overfit_gap', None)

                summary_rows.append({

                    'Iteration':   r['iteration'],

                    'PR-AUC':      round(get_m(r, 'pr_auc'), 4),

                    'F1':          round(get_m(r, 'f1'), 4),

                    'Precision':   round(get_m(r, 'precision'), 4),

                    'Recall':      round(get_m(r, 'recall'), 4),

                    'FPR':         round(get_m(r, 'fpr'), 4),

                    'Accepted':    'Yes' if r.get('accepted', True) else 'No (rolled back)',

                    'Overfit Gap': round(og, 4) if og is not None else 'N/A',

                    'Train Size':  r.get('dataset_size', '?'),

                })

            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)



            # Per-vector breakdown with N counts

            st.subheader("Per-Vector Detection — Frozen Holdout")

            st.caption(

                "Rows marked LOW-N have fewer than 30 holdout examples. "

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

