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

DATA_PATH = PROJECT_ROOT / "output_real_world.csv"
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
    .stApp, .stApp p, .stApp span, .stApp div, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"] {
        color: #1A202C !important; /* Deep Slate (Near Black) for high readability */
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
    st.caption("Red Team / Blue Team Payment Security")
    st.divider()
    st.markdown("### Navigation")
    tab_choice = st.radio(
        "Select Module",
        ["🔍 Threat Intelligence", "⚔️ Attack Simulator", "🛡️ Defense Engine", "🔄 Closed-Loop"],
        label_visibility="collapsed"
    )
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
    st.header("⚔️ Attack Simulator (Red Team)")
    st.markdown("*Generate and simulate GenAI-powered fraud attacks at scale with high fidelity.*")

    # Controls
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Scenario Configuration")

        scenario_name = st.selectbox("Preset Scenario", ["real_world", "rtp_stress_test", "genai_emergence", "custom"])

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

        seed = st.number_input("Random Seed", value=42, min_value=0)
        run_sim = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

    with col2:
        if run_sim:
            with st.spinner("Generating synthetic attack dataset..."):
                import fraud_sim.config as config
                from fraud_sim.scenarios.presets import get_scenario, PRESETS
                from fraud_sim.scenarios.runner import ScenarioRunner
                from fraud_sim.output.formatter import export_to_csv

                config.set_seed(seed)

                if scenario_name == "custom":
                    # Use real_world mix as default for custom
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

            st.success(f"Generated {len(dataset):,} transactions!")

            # Convert to DataFrame for display
            df = pd.DataFrame([t.to_dict() for t in dataset])
            st.session_state['sim_df'] = df

            # Save
            out_path = PROJECT_ROOT / f"output_{scenario_name}.csv"
            export_to_csv(dataset, str(out_path))

        # Display results
        if 'sim_df' in st.session_state:
            df = st.session_state['sim_df']

            # Stats row
            fraud_df = df[df['is_fraud'] == True]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Transactions", f"{len(df):,}")
            c2.metric("Fraudulent", f"{len(fraud_df):,}")
            c3.metric("Fraud Rate", f"{len(fraud_df)/len(df)*100:.2f}%")
            c4.metric("Total Fraud Value", f"${fraud_df['amount'].sum():,.0f}")

            # Charts
            tab_charts = st.tabs(["📊 Fraud by Type", "💰 Amount Distribution", "🕐 Temporal", "🛤️ Payment Rails"])

            with tab_charts[0]:
                if not fraud_df.empty and 'fraud_type' in fraud_df.columns:
                    type_counts = fraud_df['fraud_type'].value_counts().reset_index()
                    type_counts.columns = ['Fraud Type', 'Count']
                    fig = px.bar(type_counts, x='Count', y='Fraud Type', orientation='h',
                                 color='Count', color_continuous_scale='Reds',
                                 title="Fraud Distribution by Attack Type")
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

            with tab_charts[1]:
                fig_amt = go.Figure()
                fig_amt.add_trace(go.Histogram(x=np.log1p(df[df['is_fraud']==False]['amount']),
                                                name='Legitimate', opacity=0.7, marker_color='#2ecc71'))
                fig_amt.add_trace(go.Histogram(x=np.log1p(fraud_df['amount']),
                                                name='Fraud', opacity=0.7, marker_color='#e74c3c'))
                fig_amt.update_layout(title="Log-Amount Distribution", barmode='overlay',
                                       xaxis_title="log(1 + amount)", yaxis_title="Count")
                st.plotly_chart(fig_amt, use_container_width=True)

            with tab_charts[2]:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                df['hour'] = df['timestamp'].dt.hour
                hour_data = df.groupby(['hour', 'is_fraud']).size().reset_index(name='count')
                hour_data['label'] = hour_data['is_fraud'].map({True: 'Fraud', False: 'Legit'})
                fig_time = px.line(hour_data, x='hour', y='count', color='label',
                                   title="Transaction Volume by Hour of Day",
                                   color_discrete_map={'Legit': '#2ecc71', 'Fraud': '#e74c3c'})
                st.plotly_chart(fig_time, use_container_width=True)

            with tab_charts[3]:
                rail_data = df.groupby(['payment_rail', 'is_fraud']).size().reset_index(name='count')
                rail_data['label'] = rail_data['is_fraud'].map({True: 'Fraud', False: 'Legit'})
                fig_rail = px.bar(rail_data, x='payment_rail', y='count', color='label',
                                   barmode='group', title="Transactions by Payment Rail",
                                   color_discrete_map={'Legit': '#2ecc71', 'Fraud': '#e74c3c'})
                st.plotly_chart(fig_rail, use_container_width=True)

            # Sample transactions
            with st.expander("📋 Sample Transactions"):
                st.dataframe(df.head(100), use_container_width=True)

        else:
            st.info("👆 Configure and run a scenario to see results here.")


# ══════════════════════════════════════════════════════════════════
#  TAB 3: DEFENSE ENGINE
# ══════════════════════════════════════════════════════════════════
elif tab_choice == "🛡️ Defense Engine":
    st.header("🛡️ Defense Engine (Blue Team)")
    st.markdown("*XGBoost-based fraud classifier with threshold tuning and real-time scoring.*")

    # Train / Evaluate section
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Model Controls")

        # Train button
        if st.button("🎯 Train Ensemble (All 4 Detectors)", type="primary", use_container_width=True):
            with st.spinner("Training Transaction + Content + Document + Behavioral detectors..."):
                import subprocess, sys
                result_proc = subprocess.run(
                    [sys.executable, "fraud_detection/ensemble_train.py",
                     "--data", str(DATA_PATH)],
                    capture_output=True, text=True, cwd=str(Path(__file__).parent)
                )
                # Also load updated results
                ensemble_results_path = MODEL_DIR / "ensemble_results.json"
                if ensemble_results_path.exists():
                    with open(ensemble_results_path) as f:
                        st.session_state['eval_results'] = json.load(f).get('ensemble', {})
                elif RESULTS_PATH.exists():
                    with open(RESULTS_PATH) as f:
                        st.session_state['eval_results'] = json.load(f)
            if result_proc.returncode == 0:
                st.success("All 4 detectors trained successfully!")
            else:
                st.error(f"Training error: {result_proc.stderr[-500:]}")

        # Load existing results if available
        ensemble_results_path = MODEL_DIR / "ensemble_results.json"
        if 'eval_results' not in st.session_state:
            if ensemble_results_path.exists():
                with open(ensemble_results_path) as f:
                    st.session_state['eval_results'] = json.load(f).get('ensemble', {})
            elif RESULTS_PATH.exists():
                with open(RESULTS_PATH) as f:
                    st.session_state['eval_results'] = json.load(f)

        # Coverage map
        st.divider()
        st.subheader("🗺️ Threat Coverage Map")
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
        st.subheader("🔎 Real-Time Ensemble Scoring")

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
                "amount": txn_amount,
                "payment_rail": txn_rail,
                "channel": txn_channel,
                "auth_method": txn_auth,
                "receiver_mcc": txn_mcc,
                "currency": "USD",
                "timestamp": f"2026-10-15T{txn_hour:02d}:30:00",
                "genai_artifact": artifact,
            })
            ensemble_risk = result.get('ensemble_score', 0.0)
            action = result.get('action', 'ALLOW')
            if action == 'BLOCK':
                st.error(f"🚫 **BLOCK** — Ensemble Risk: {ensemble_risk:.1%}")
            elif action == 'REVIEW':
                st.warning(f"⚠️ **REVIEW** — Ensemble Risk: {ensemble_risk:.1%}")
            else:
                st.success(f"✅ **ALLOW** — Ensemble Risk: {ensemble_risk:.1%}")

            # Breakdown
            score_cols = st.columns(4)
            score_cols[0].metric("Transaction Score", f"{result.get('transaction_score', 0):.3f}")
            score_cols[1].metric("Content Score", f"{result.get('content_score', 0):.3f}")
            score_cols[2].metric("Document Score", f"{result.get('document_score', 0):.3f}")
            score_cols[3].metric("Behavioral Score", f"{result.get('behavioral_score', 0):.3f}")

    with col_right:
        if 'eval_results' in st.session_state:
            results = st.session_state['eval_results']

            # Metrics row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("PR-AUC", f"{results['pr_auc']:.4f}")
            m2.metric("F1-Score", f"{results['f1']:.4f}")
            m3.metric("Precision", f"{results['precision']:.4f}")
            m4.metric("Recall", f"{results['recall']:.4f}")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("ROC-AUC", f"{results.get('roc_auc', 0):.4f}")
            threshold_val = results.get('threshold', results.get('best_threshold', 0))
            m6.metric("Threshold", f"{threshold_val:.4f}")
            m7.metric("False Positive Rate", f"{results.get('fpr', 0):.4f}")
            m8.metric("Fraud Caught", f"{results.get('true_positives', 0)}")

            st.divider()

            # Confusion Matrix
            st.subheader("Confusion Matrix")
            cm_data = pd.DataFrame(
                [[results.get('true_negatives', 0), results.get('false_positives', 0)],
                 [results.get('false_negatives', 0), results.get('true_positives', 0)]],
                index=['Actual Legit', 'Actual Fraud'],
                columns=['Predicted Legit', 'Predicted Fraud']
            )
            fig_cm = px.imshow(
                cm_data.values,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Legit', 'Fraud'], y=['Legit', 'Fraud'],
                text_auto=True, color_continuous_scale='Blues',
                title="Confusion Matrix"
            )
            fig_cm.update_layout(height=350)
            st.plotly_chart(fig_cm, use_container_width=True)

            # Anti-overfitting metrics
            col_ov1, col_ov2 = st.columns(2)
            with col_ov1:
                st.subheader("Model Insights")
                if 'overfit_gap' in results:

                    gap = results['overfit_gap']
                    status = "PASS" if gap < 0.05 else "WARNING"
                    color = "green" if gap < 0.05 else "red"
                    st.markdown(f"- Train F1: **{results.get('train_f1', 'N/A')}**")
                    st.markdown(f"- Test F1: **{results['f1']:.4f}**")
                    st.markdown(f"- Gap: **{gap:.4f}** (:{color}[{status}])")
                if 'cv_f1_mean' in results:
                    st.markdown(f"- 5-Fold CV F1: **{results['cv_f1_mean']:.4f}** +/- {results.get('cv_f1_std', 0):.4f}")
                if 'best_n_estimators' in results:
                    st.markdown(f"- Early stopping: **{results['best_n_estimators']}** trees (max 500)")

            with col_ov2:
                st.subheader("Feature Importance")
                if 'feature_importance' in results and results['feature_importance']:
                    fi = results['feature_importance']
                    fi_df = pd.DataFrame(list(fi.items()), columns=['Feature', 'Importance'])
                    fi_df = fi_df.sort_values('Importance', ascending=True).tail(10)
                    fig_fi = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                                    color='Importance', color_continuous_scale='Blues',
                                    title="Top 10 Features")
                    fig_fi.update_layout(height=300, showlegend=False)
                    st.plotly_chart(fig_fi, use_container_width=True)

        else:
            st.info("Train a model or load existing results to see evaluation metrics.")


# ══════════════════════════════════════════════════════════════════
#  TAB 4: CLOSED-LOOP
# ══════════════════════════════════════════════════════════════════
elif tab_choice == "🔄 Closed-Loop":
    st.header("🔄 Closed-Loop Adversarial Feedback")
    st.markdown("""
    *The core differentiator: defense gaps feed back into attack generation, creating a harder 
    dataset, which retrains and strengthens the model — a continuous improvement loop.*
    """)

    # Architecture diagram — styled HTML cards
    st.subheader("System Architecture")

    # Top row: 3 pillar cards with arrows
    arch_cols = st.columns([3, 1, 3, 1, 3])
    with arch_cols[0]:
        st.markdown("""
        <div class="arch-card">
            <div style="font-size:2.5rem;">🔍</div>
            <h4>IDENTIFY</h4>
            <p><b>40+ attack vectors</b></p>
            <p>Research & map emerging<br>GenAI fraud landscape</p>
        </div>
        """, unsafe_allow_html=True)
    with arch_cols[1]:
        st.markdown('<div class="arch-arrow">&#10132;</div>', unsafe_allow_html=True)
    with arch_cols[2]:
        st.markdown("""
        <div class="arch-card">
            <div style="font-size:2.5rem;">⚔️</div>
            <h4>GENERATE</h4>
            <p><b>15 fraud agents</b></p>
            <p>Simulate multi-step attack<br>campaigns at scale</p>
        </div>
        """, unsafe_allow_html=True)
    with arch_cols[3]:
        st.markdown('<div class="arch-arrow">&#10132;</div>', unsafe_allow_html=True)
    with arch_cols[4]:
        st.markdown("""
        <div class="arch-card">
            <div style="font-size:2.5rem;">🛡️</div>
            <h4>DEFEND</h4>
            <p><b>XGBoost classifier</b></p>
            <p>Detect, flag & mitigate<br>with anti-overfit safeguards</p>
        </div>
        """, unsafe_allow_html=True)

    # Feedback loop banner
    st.markdown("""
    <div class="arch-feedback">
        <div style="font-size:1.5rem;">🔄</div>
        <h4>CLOSED-LOOP ADVERSARIAL FEEDBACK</h4>
        <p>Analyse False Negatives &rarr; Re-weight attack mix &rarr; Generate harder dataset &rarr; Retrain &rarr; Measure improvement</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")  # spacer

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Run Closed-Loop")
        n_iterations = st.slider("Number of iterations", 1, 5, 3)
        base_volume = st.slider("Base volume per iteration", 10000, 100000, 30000, 5000)

        if st.button("🔄 Run Adversarial Loop", type="primary", use_container_width=True):
            with st.spinner(f"Running {n_iterations} closed-loop iterations... This may take a few minutes."):
                from fraud_detection.closed_loop import run_closed_loop
                loop_results = run_closed_loop(DATA_PATH, n_iterations=n_iterations, base_volume=base_volume)
                st.session_state['loop_results'] = loop_results
            st.success("Closed-loop complete!")

        # Load existing results
        if 'loop_results' not in st.session_state and CLOSED_LOOP_RESULTS.exists():
            with open(CLOSED_LOOP_RESULTS) as f:
                st.session_state['loop_results'] = json.load(f)

    with col2:
        if 'loop_results' in st.session_state:
            loop_results = st.session_state['loop_results']

            # Improvement chart
            iters = [r['iteration'] for r in loop_results]
            pr_aucs = [r['pr_auc'] for r in loop_results]
            f1s = [r['f1'] for r in loop_results]
            precisions = [r['precision'] for r in loop_results]
            recalls = [r['recall'] for r in loop_results]

            fig_improve = go.Figure()
            fig_improve.add_trace(go.Scatter(x=iters, y=pr_aucs, name='PR-AUC', mode='lines+markers',
                                             line=dict(width=3, color='#e74c3c')))
            fig_improve.add_trace(go.Scatter(x=iters, y=f1s, name='F1-Score', mode='lines+markers',
                                             line=dict(width=3, color='#3498db')))
            fig_improve.add_trace(go.Scatter(x=iters, y=precisions, name='Precision', mode='lines+markers',
                                             line=dict(width=2, dash='dash', color='#2ecc71')))
            fig_improve.add_trace(go.Scatter(x=iters, y=recalls, name='Recall', mode='lines+markers',
                                             line=dict(width=2, dash='dash', color='#f39c12')))
            fig_improve.update_layout(
                title="Model Performance Across Closed-Loop Iterations",
                xaxis_title="Iteration", yaxis_title="Score",
                yaxis=dict(range=[0, 1]),
                height=400
            )
            st.plotly_chart(fig_improve, use_container_width=True)

            # Results table
            st.subheader("Iteration Details")
            results_df = pd.DataFrame(loop_results)[['iteration', 'pr_auc', 'f1', 'precision', 'recall', 'fpr', 'dataset_size']]
            results_df.columns = ['Iteration', 'PR-AUC', 'F1', 'Precision', 'Recall', 'FPR', 'Dataset Size']
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            # Show the re-weighted fraud mix for each iteration
            with st.expander("🔬 Adversarial Re-weighting Details"):
                for r in loop_results:
                    st.markdown(f"**Iteration {r['iteration']}** — Attack mix re-weighted to emphasise defense gaps:")
                    if 'fraud_mix' in r:
                        mix_df = pd.DataFrame(list(r['fraud_mix'].items()), columns=['Agent', 'Weight'])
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
