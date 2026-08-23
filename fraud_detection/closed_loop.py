"""
Closed-Loop Adversarial Feedback Engine
Analyses defense gaps (False Negatives) and feeds them back into the attack
simulator to create a harder dataset, then retrains the model and measures improvement.

This is the core differentiator the competition asks for:
  "The gaps your defense reveals feed back into new attack ideas."
"""
import sys
import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from collections import Counter

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fraud_detection.train import (
    load_and_engineer_features, build_pipeline,
    find_best_threshold, evaluate_at_threshold, print_results,
    MODEL_DIR, MODEL_PATH, RESULTS_PATH
)


def analyse_defense_gaps(data_path: Path) -> dict:
    """
    Load the trained model, score the FULL dataset, and identify which
    fraud types the model misses (False Negatives) or catches easily.
    Returns a gap analysis dict.
    """
    # Load model
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact['pipeline']
    threshold = artifact.get('threshold', 0.5)

    # Load raw data (with fraud_type labels for gap analysis)
    df = pd.read_csv(data_path, low_memory=False)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['hour_of_day'] = df['timestamp'].dt.hour.fillna(12).astype(int)
    df['day_of_week'] = df['timestamp'].dt.dayofweek.fillna(3).astype(int)
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)
    df['log_amount'] = np.log1p(df['amount'])

    # Columns the model needs
    cheat_cols = ['fraud_type', 'fraud_family', 'fraud_stage', 'fraud_campaign_id', 'metadata']
    id_cols = ['txn_id', 'sender_id', 'sender_name', 'sender_account',
               'sender_device_fingerprint', 'sender_ip', 'sender_geo',
               'receiver_id', 'receiver_name', 'receiver_account']

    feature_cols = [c for c in df.columns
                    if c not in cheat_cols + id_cols + ['timestamp', 'status', 'is_fraud']]

    X = df[feature_cols]
    y = df['is_fraud'].astype(int)

    # Score
    y_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    # Identify False Negatives (fraud that the model MISSED)
    fn_mask = (y == 1) & (y_pred == 0)
    tp_mask = (y == 1) & (y_pred == 1)

    fn_types = Counter(df.loc[fn_mask, 'fraud_type'].dropna())
    tp_types = Counter(df.loc[tp_mask, 'fraud_type'].dropna())

    # All fraud types and their detection rates
    all_fraud = df[df['is_fraud'] == 1]
    gap_analysis = {}
    for ftype in all_fraud['fraud_type'].dropna().unique():
        type_mask = all_fraud['fraud_type'] == ftype
        total = int(type_mask.sum())
        caught = int(tp_types.get(ftype, 0))
        missed = int(fn_types.get(ftype, 0))
        detection_rate = caught / total if total > 0 else 0.0

        gap_analysis[ftype] = {
            'total': total,
            'caught': caught,
            'missed': missed,
            'detection_rate': round(detection_rate, 4),
        }

    # Sort by detection rate (lowest = biggest gap)
    gap_analysis = dict(sorted(gap_analysis.items(), key=lambda x: x[1]['detection_rate']))

    return gap_analysis


def compute_reweight_mix(gap_analysis: dict) -> dict:
    """
    Convert gap analysis into a reweighted fraud mix for the next iteration.
    Fraud types the model MISSES get higher weight; types it catches easily get lower weight.
    """
    # Map fraud_type -> agent name
    type_to_agent = {
        'SYNTHETIC_ID_NURTURE': 'synthetic_identity',
        'SYNTHETIC_ID_BUSTOUT': 'synthetic_identity',
        'ACCOUNT_TAKEOVER': 'account_takeover',
        'CARD_TESTING': 'card_testing',
        'CARDING_CASHOUT': 'card_testing',
        'FRIENDLY_FRAUD_PURCHASE': 'friendly_fraud',
        'FRIENDLY_FRAUD_CHARGEBACK': 'friendly_fraud',
        'MULE_LAYERING_L1': 'mule_network',
        'MULE_LAYERING_L2': 'mule_network',
        'BEC_INVOICE_REDIRECT': 'bec_invoice',
        'APP_SCAM': 'app_scam',
        'FAKE_MERCHANT_TRIANGULATION': 'fake_merchant',
        'PAYROLL_DIVERSION': 'payroll_diversion',
        'AI_FORGED_CHECK': 'check_fraud',
        'CHECK_CASHOUT': 'check_fraud',
        'PIG_BUTCHERING': 'pig_butchering',
        'DEEPFAKE_CEO_WIRE': 'deepfake_ceo',
        'NFC_RELAY_GHOST_TAP': 'nfc_relay',
        'PROMPT_INJECTION_DELIVERY': 'prompt_injection',
    }

    # Aggregate by agent
    agent_gaps = {}
    for ftype, stats in gap_analysis.items():
        agent = type_to_agent.get(ftype)
        if agent:
            if agent not in agent_gaps:
                agent_gaps[agent] = {'total': 0, 'missed': 0}
            agent_gaps[agent]['total'] += stats['total']
            agent_gaps[agent]['missed'] += stats['missed']

    # Compute inverse detection rate as weight (miss more → higher weight)
    weights = {}
    for agent, stats in agent_gaps.items():
        miss_rate = stats['missed'] / stats['total'] if stats['total'] > 0 else 0.5
        # Weight = miss_rate^2 to amplify hard-to-detect attacks
        weights[agent] = max(miss_rate ** 2, 0.02)  # floor at 2%

    # Normalise to sum to 1.0
    total_weight = sum(weights.values())
    if total_weight > 0:
        weights = {k: round(v / total_weight, 4) for k, v in weights.items()}

    return weights


def run_closed_loop(data_path: Path, n_iterations: int = 3, base_volume: int = 50000) -> list[dict]:
    """
    Execute the full closed-loop:
      1. Analyse defense gaps on current dataset
      2. Re-weight attack mix to emphasise gaps
      3. Generate a new harder dataset
      4. Retrain the model on the combined data
      5. Measure improvement
      6. Repeat
    """
    from fraud_sim.scenarios.runner import ScenarioRunner
    from fraud_sim.output.formatter import export_to_csv
    import fraud_sim.config as config

    config.set_seed(42)

    iteration_results = []

    current_data_path = data_path

    for iteration in range(1, n_iterations + 1):
        print(f"\n{'='*60}")
        print(f"  CLOSED-LOOP ITERATION {iteration}/{n_iterations}")
        print(f"{'='*60}")

        # Step 1: Analyse gaps
        print("\n[Step 1] Analysing defense gaps...")
        gap_analysis = analyse_defense_gaps(current_data_path)

        print("\n  Detection rates by fraud type:")
        for ftype, stats in gap_analysis.items():
            bar = "#" * int(stats['detection_rate'] * 20)
            print(f"    {ftype:<30} {stats['detection_rate']*100:5.1f}% {bar}")

        # Step 2: Compute reweighted mix
        print("\n[Step 2] Computing adversarial re-weighting...")
        new_mix = compute_reweight_mix(gap_analysis)
        print(f"  New attack mix: {json.dumps(new_mix, indent=4)}")

        # Step 3: Generate adversarial dataset
        print(f"\n[Step 3] Generating adversarial dataset (iteration {iteration})...")
        config.set_seed(42 + iteration * 100)

        scenario = ScenarioRunner(
            name=f"adversarial_iter_{iteration}",
            duration_days=30,
            base_txn_volume=base_volume,
            fraud_mix=new_mix,
            fraud_rate=0.03,  # Slightly higher fraud rate for stress-testing
        )
        new_dataset = scenario.run()

        new_data_file = PROJECT_ROOT / f"output_adversarial_iter_{iteration}.csv"
        export_to_csv(new_dataset, str(new_data_file))

        # Step 4: Combine original + adversarial data and retrain
        print(f"\n[Step 4] Combining datasets and retraining...")
        df_original = pd.read_csv(data_path, low_memory=False)
        df_new = pd.read_csv(new_data_file, low_memory=False)
        df_combined = pd.concat([df_original, df_new], ignore_index=True)

        combined_path = PROJECT_ROOT / f"output_combined_iter_{iteration}.csv"
        df_combined.to_csv(combined_path, index=False)

        # Retrain
        from fraud_detection.train import train as train_model
        results = train_model(data_path=combined_path, save_model=True)

        results['iteration'] = iteration
        results['dataset_size'] = len(df_combined)
        results['fraud_mix'] = new_mix
        iteration_results.append(results)

        current_data_path = combined_path

    # Print improvement summary
    print(f"\n{'='*60}")
    print("  CLOSED-LOOP IMPROVEMENT SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Iter':<6} {'PR-AUC':<10} {'F1':<10} {'Precision':<12} {'Recall':<10} {'FPR':<8}")
    print(f"  {'-'*54}")
    for r in iteration_results:
        print(f"  {r['iteration']:<6} {r['pr_auc']:<10.4f} {r['f1']:<10.4f} "
              f"{r['precision']:<12.4f} {r['recall']:<10.4f} {r['fpr']:<8.4f}")
    print(f"{'='*60}\n")

    # Save iteration results
    results_file = MODEL_DIR / "closed_loop_results.json"
    with open(results_file, 'w') as f:
        json.dump(iteration_results, f, indent=2)
    print(f"Results saved to: {results_file}")

    return iteration_results


if __name__ == "__main__":
    data_path = PROJECT_ROOT / "output_real_world.csv"
    run_closed_loop(data_path, n_iterations=3, base_volume=30000)
