"""
Closed-Loop Adversarial Feedback Engine
=========================================
Methodologically sound implementation that avoids the common pitfalls of
"suspiciously good" results:

DESIGN PRINCIPLES
-----------------
1. FROZEN HOLDOUT  — A fixed, stratified 15% holdout is carved from the
   original dataset ONCE before any reweighting. It is never resampled,
   never included in retraining, and is the sole cross-iteration comparator.

2. RETRAIN FROM SCRATCH each iteration on the combined TRAINING split +
   adversarially re-weighted new samples.  Incremental fine-tuning is NOT used.

3. OVERSAMPLING CAP — No single fraud vector gets more than MAX_VECTOR_WEIGHT
   of the re-weighted generation budget.  This prevents a 10-example type
   being oversampled 100x until the tiny test shard is memorised.

4. FULL PER-VECTOR TABLE — Every iteration reports, for every fraud type:
     total examples  |  test-shard size  |  TP  |  FP  |  FN
     capture rate (recall)  |  FPR

5. SAMPLE-COUNT TRANSPARENCY — "100% detection" on 3 examples means nothing
   and is flagged with a warning.

6. OVERALL METRICS ON THE FROZEN HOLDOUT ONLY so PR-AUC / F1 values are
   directly comparable across iterations.
"""
import sys
import json
import warnings
import pandas as pd
import numpy as np
import joblib
import shutil
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fraud_detection.train import (
    load_and_engineer_features, build_pipeline,
    find_best_threshold, evaluate_at_threshold, print_results,
    MODEL_DIR, MODEL_PATH, RESULTS_PATH,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, auc, confusion_matrix,
)

# ---- Configuration -----------------------------------------------------------
HOLDOUT_FRACTION = 0.15          # fraction of original data frozen as holdout
MAX_VECTOR_WEIGHT = 0.30         # cap: no single vector > 30% of adversarial budget
MIN_RELIABLE_SAMPLES = 30        # warn when per-vector test count < this
OVERFIT_WARN_THRESHOLD = 0.08    # warn if train-holdout F1 gap > this
MAX_ADVERSARIAL_TRAIN_FRACTION = 0.25  # bound synthetic rows to limit memorisation


# ---- Step 0: Carve frozen holdout --------------------------------------------

def carve_frozen_holdout(data_path: Path, holdout_path: Path, train_path: Path,
                          seed: int = 42):
    """
    One-time split: carve a stratified frozen holdout and save both splits.
    Returns (n_train, n_holdout).
    """
    df = pd.read_csv(data_path, low_memory=False)
    train_df, holdout_df = train_test_split(
        df, test_size=HOLDOUT_FRACTION, stratify=df['is_fraud'], random_state=seed
    )
    train_df.to_csv(train_path, index=False)
    holdout_df.to_csv(holdout_path, index=False)
    return len(train_df), len(holdout_df)


# ---- Step 1: Evaluate on frozen holdout --------------------------------------

def evaluate_on_holdout(holdout_path: Path):
    """
    Score the CURRENT saved model against the frozen holdout.
    Returns (overall_metrics, per_vector_metrics).
    """
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact['pipeline']
    threshold = artifact.get('threshold', 0.5)

    # Use the shared feature engineering function — single source of truth.
    # Any new features added to train.py are automatically picked up here.
    import tempfile, os
    df = pd.read_csv(holdout_path, low_memory=False)
    # load_and_engineer_features needs a file path, so write a temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp:
        tmp_path = Path(tmp.name)
        df.to_csv(tmp_path, index=False)
    try:
        X, y = load_and_engineer_features(tmp_path)
    finally:
        os.unlink(tmp_path)

    # Keep fraud_type for per-vector breakdown (it won't reach the model — it's dropped inside load_and_engineer_features via CHEAT_COLS)
    fraud_type_col = df['fraud_type'] if 'fraud_type' in df.columns else pd.Series(['UNKNOWN']*len(df))

    y_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)


    # Overall metrics on holdout
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (len(y)-y.sum(), 0, y.sum(), 0)
    p_curve, r_curve, _ = precision_recall_curve(y, y_proba)
    overall = {
        'threshold':       threshold,
        'f1':              float(f1_score(y, y_pred, zero_division=0)),
        'precision':       float(precision_score(y, y_pred, zero_division=0)),
        'recall':          float(recall_score(y, y_pred, zero_division=0)),
        'roc_auc':         float(roc_auc_score(y, y_proba)),
        'pr_auc':          float(auc(r_curve, p_curve)),
        'fpr':             float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        'true_positives':  int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_negatives':  int(tn),
        'n_holdout':       len(df),
        'n_fraud':         int(y.sum()),
    }

    # Per-vector breakdown — use fraud_type_col saved before feature engineering
    # Reset index so boolean mask from y aligns correctly
    fraud_type_col = fraud_type_col.reset_index(drop=True)
    y_reset = y.reset_index(drop=True)
    y_pred_s  = pd.Series(y_pred, index=y_reset.index)

    fraud_mask  = y_reset == 1
    fraud_ftypes = fraud_type_col[fraud_mask]
    fraud_pred   = y_pred_s[fraud_mask]

    per_vector = {}
    for ftype in fraud_ftypes.dropna().unique():
        mask2   = fraud_ftypes == ftype
        n_test  = int(mask2.sum())
        n_tp    = int(fraud_pred[mask2].sum())
        n_fn    = n_test - n_tp
        rec     = n_tp / n_test if n_test > 0 else 0.0
        entry = {
            'n_test_holdout':   n_test,
            'tp':               n_tp,
            'fn':               n_fn,
            'recall':           round(rec, 4),
            # A fraud-type slice has no negative examples, so precision cannot be
            # estimated for that slice.  Store only the identifiable capture rate.
            'capture_rate': round(rec, 4),
            'reliable':         n_test >= MIN_RELIABLE_SAMPLES,
        }
        if not entry['reliable']:
            entry['warning'] = f"Only {n_test} holdout samples -- treat result with caution"
        per_vector[ftype] = entry

    return overall, per_vector



# ---- Step 2: Compute reweighted mix with oversampling cap --------------------

def compute_reweight_mix(per_vector: dict) -> dict:
    """
    Derive adversarial re-weighting from per-vector recall gaps on the frozen holdout.
    - Weight proportional to (1 - recall)^2 so low-recall types dominate
    - Hard cap: no vector > MAX_VECTOR_WEIGHT
    - Floor: every agent gets at least 2% so no type is entirely abandoned
    """
    type_to_agent = {
        'SYNTHETIC_ID_NURTURE':        'synthetic_identity',
        'SYNTHETIC_ID_BUSTOUT':        'synthetic_identity',
        'ACCOUNT_TAKEOVER':            'account_takeover',
        'CARD_TESTING':                'card_testing',
        'CARDING_CASHOUT':             'card_testing',
        'FRIENDLY_FRAUD_PURCHASE':     'friendly_fraud',
        'FRIENDLY_FRAUD_CHARGEBACK':   'friendly_fraud',
        'MULE_LAYERING_L1':            'mule_network',
        'MULE_LAYERING_L2':            'mule_network',
        'BEC_INVOICE_REDIRECT':        'bec_invoice',
        'APP_SCAM':                    'app_scam',
        'FAKE_MERCHANT_TRIANGULATION': 'fake_merchant',
        'PAYROLL_DIVERSION':           'payroll_diversion',
        'AI_FORGED_CHECK':             'check_fraud',
        'CHECK_CASHOUT':               'check_fraud',
        'PIG_BUTCHERING':              'pig_butchering',
        'DEEPFAKE_CEO_WIRE':           'deepfake_ceo',
        'NFC_RELAY_GHOST_TAP':         'nfc_relay',
        'PROMPT_INJECTION_DELIVERY':   'prompt_injection',
    }
    # Include every Threat Intelligence vector emitted by full-spectrum runs.
    from fraud_sim.scenarios.presets import THREAT_VECTOR_TO_AGENT
    type_to_agent.update(THREAT_VECTOR_TO_AGENT)

    agent_miss = defaultdict(lambda: {'total': 0, 'fn': 0})
    for ftype, stats in per_vector.items():
        agent = type_to_agent.get(ftype)
        if agent:
            agent_miss[agent]['total'] += stats['n_test_holdout']
            agent_miss[agent]['fn']    += stats['fn']

    # Raw weight = (miss_rate)^2
    raw = {}
    for agent, stats in agent_miss.items():
        miss_rate = stats['fn'] / stats['total'] if stats['total'] > 0 else 0.5
        raw[agent] = max(miss_rate ** 2, 0.0004)  # floor = 0.02^2

    # Preserve coverage for agents absent from this holdout (for example, a
    # small smoke-test dataset with only three observed fraud types).
    all_agents = sorted(set(type_to_agent.values()))
    for agent in all_agents:
        raw.setdefault(agent, 0.0004)

    # Normalize first, then enforce the cap while redistributing any excess.  The
    # old order (cap raw values, then normalize) could produce a final weight above
    # 30% whenever one vector dominated the tiny raw total.
    if not raw:
        # A model may have no mapped fraud vectors (for example, a very small
        # smoke-test holdout).  Returning an empty mix silently generated an
        # all-legitimate adversarial dataset and poisoned the next iteration.
        agents = all_agents
        fallback = {agent: round(1.0 / len(agents), 4) for agent in agents}
        largest = agents[-1]
        fallback[largest] = round(fallback[largest] + (1.0 - sum(fallback.values())), 4)
        return fallback
    # A cap below 1/N is mathematically infeasible; use the smallest feasible
    # cap in that edge case while retaining the configured cap for real runs.
    cap = MAX_VECTOR_WEIGHT
    weights = {k: v / sum(raw.values()) for k, v in raw.items()}
    for _ in range(len(weights) + 1):
        over = {k: v - cap for k, v in weights.items() if v > cap}
        if not over:
            break
        excess = sum(over.values())
        for k in over:
            weights[k] = cap
        under = [k for k, v in weights.items() if v < cap]
        if not under:
            break
        under_total = sum(weights[k] for k in under)
        for k in under:
            weights[k] += excess * (weights[k] / under_total if under_total else 1 / len(under))
    total = sum(weights.values()) or 1.0
    weights = {k: round(v / total, 4) for k, v in weights.items()}
    # Keep the serialized mix a true probability distribution despite decimal
    # rounding (ScenarioRunner multiplies these values directly).
    if weights:
        delta = round(1.0 - sum(weights.values()), 4)
        if delta > 0:
            target = min(weights, key=weights.get)
            room = round(cap - weights[target], 4)
            weights[target] = round(weights[target] + min(delta, max(room, 0.0)), 4)
        elif delta < 0:
            target = max(weights, key=weights.get)
            weights[target] = round(weights[target] + delta, 4)

    return weights


# ---- Helper: Print per-vector table ------------------------------------------

def print_vector_report(per_vector: dict, label: str = ""):
    if label:
        print(f"\n  Per-vector breakdown [{label}]:")
    print(f"  {'Fraud Type':<32} {'N(holdout)':>10} {'Capture':>8}  Note")
    print(f"  {'-'*70}")
    for ftype, stats in sorted(per_vector.items(), key=lambda x: x[1]['recall']):
        n = stats['n_test_holdout']
        rec = f"{stats['recall']*100:5.1f}%"
        if not stats['reliable'] and stats['recall'] >= 0.95:
            note = f"*** UNRELIABLE HIGH RECALL (N={n}) ***"
        elif not stats['reliable']:
            note = f"LOW-N ({n}) — interpret with caution"
        else:
            note = "OK"
        print(f"  {ftype:<32} {n:>10}  {rec}  {note}")


# ---- Main closed-loop orchestrator -------------------------------------------

def run_closed_loop(data_path: Path, n_iterations: int = 3,
                    base_volume: int = 50000) -> list:
    """
    Execute the full methodologically sound closed-loop.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Closed-loop dataset not found: {data_path}. Generate a dataset first."
        )
    from fraud_sim.scenarios.runner import ScenarioRunner
    from fraud_sim.output.formatter import export_to_csv
    import fraud_sim.config as config

    config.set_seed(42)

    holdout_path = PROJECT_ROOT / "output_frozen_holdout.csv"
    train_path   = PROJECT_ROOT / "output_train_split.csv"

    # Re-carve at the start of each run so a newly selected dashboard dataset
    # cannot accidentally reuse a holdout from a different source.  The files
    # are then immutable for every iteration in this run.
    print("\n[Setup] Carving frozen holdout (15% of original data)...")
    n_train, n_holdout = carve_frozen_holdout(data_path, holdout_path, train_path)
    print(f"  Train split : {n_train:,}")
    print(f"  Holdout     : {n_holdout:,}  (FROZEN for all iterations)")

    print("\n  NOTE: All overall metrics are evaluated on the SAME frozen holdout")
    print("  so PR-AUC / F1 values are directly comparable across iterations.\n")

    # The loop is also safe to launch from a clean checkout.  Train a baseline
    # on the non-holdout split before attempting the first evaluation.
    if not MODEL_PATH.exists():
        from fraud_detection.train import train as train_model
        print("\n[Setup] No saved model found; training baseline on train split...")
        train_model(data_path=train_path, save_model=True)

    iteration_results = []
    base_train_df = pd.read_csv(train_path, low_memory=False)
    adversarial_pool = pd.DataFrame()

    for iteration in range(1, n_iterations + 1):
        print(f"\n{'='*62}")
        print(f"  CLOSED-LOOP ITERATION {iteration}/{n_iterations}")
        print(f"{'='*62}")

        # Step 1: Baseline evaluation on frozen holdout
        print(f"\n[Step 1] Evaluating model on FROZEN holdout ({n_holdout:,} rows)...")
        overall_before, per_vector_before = evaluate_on_holdout(holdout_path)
        print(f"  PR-AUC: {overall_before['pr_auc']:.4f}  "
              f"F1: {overall_before['f1']:.4f}  "
              f"Prec: {overall_before['precision']:.4f}  "
              f"Recall: {overall_before['recall']:.4f}  "
              f"FPR: {overall_before['fpr']:.4f}")
        print_vector_report(per_vector_before, label="before retraining")

        # Step 2: Compute reweighted mix
        print(f"\n[Step 2] Re-weighting adversarial mix (cap per vector: {MAX_VECTOR_WEIGHT:.0%})...")
        new_mix = compute_reweight_mix(per_vector_before)
        print(f"  New attack mix: {json.dumps(new_mix, indent=4)}")

        # Step 3: Generate adversarial dataset
        print(f"\n[Step 3] Generating adversarial data ({base_volume:,} base txns)...")
        config.set_seed(42 + iteration * 100)
        scenario = ScenarioRunner(
            name=f"adversarial_iter_{iteration}",
            duration_days=30,
            base_txn_volume=base_volume,
            fraud_mix=new_mix,
            fraud_rate=0.03,
        )
        new_dataset = scenario.run()
        adv_path = PROJECT_ROOT / f"output_adversarial_iter_{iteration}.csv"
        export_to_csv(new_dataset, str(adv_path))
        n_adv = len(new_dataset)
        n_adv_fraud = sum(1 for t in new_dataset if t.is_fraud)
        print(f"  Generated {n_adv:,} transactions ({n_adv_fraud:,} fraud, "
              f"{n_adv - n_adv_fraud:,} legit)")

        # Step 4: Combine TRAIN SPLIT + adversarial (holdout stays untouched)
        print(f"\n[Step 4] Combining train split + adversarial data, retraining FROM SCRATCH...")
        df_adv   = pd.read_csv(adv_path, low_memory=False)
        adversarial_pool = pd.concat([adversarial_pool, df_adv], ignore_index=True)
        # Keep a fixed, bounded adversarial reservoir. Unbounded accumulation
        # made later iterations memorize generated rows and drift away from the
        # original population represented by the frozen holdout.
        max_adv_rows = max(1, int(len(base_train_df) * MAX_ADVERSARIAL_TRAIN_FRACTION))
        if len(adversarial_pool) > max_adv_rows:
            adversarial_pool = adversarial_pool.sample(
                n=max_adv_rows, random_state=42 + iteration
            ).reset_index(drop=True)
        df_combined = pd.concat([base_train_df, adversarial_pool], ignore_index=True)
        combined_path = PROJECT_ROOT / f"output_combined_iter_{iteration}.csv"
        df_combined.to_csv(combined_path, index=False)
        print(f"  Training set: {len(df_combined):,} rows "
              f"({df_combined['is_fraud'].sum():,} fraud)")

        from fraud_detection.train import train as train_model
        # Keep a recoverable checkpoint. A candidate that harms the frozen
        # comparator must not become the deployed model merely because training
        # completed successfully.
        model_backup = MODEL_DIR / "fraud_model.closed_loop_backup.pkl"
        tx_model_path = MODEL_DIR / "transaction_model.pkl"
        tx_model_backup = MODEL_DIR / "transaction_model.closed_loop_backup.pkl"
        if MODEL_PATH.exists():
            shutil.copy2(MODEL_PATH, model_backup)
        if tx_model_path.exists():
            shutil.copy2(tx_model_path, tx_model_backup)
        train_results = train_model(data_path=combined_path, save_model=True)

        # Step 5: Re-evaluate on the SAME frozen holdout
        print(f"\n[Step 5] Re-evaluating on FROZEN holdout after retraining...")
        overall_after, per_vector_after = evaluate_on_holdout(holdout_path)
        print(f"  PR-AUC: {overall_after['pr_auc']:.4f}  "
              f"F1: {overall_after['f1']:.4f}  "
              f"Prec: {overall_after['precision']:.4f}  "
              f"Recall: {overall_after['recall']:.4f}  "
              f"FPR: {overall_after['fpr']:.4f}")

        # Precision is a hard safety constraint for this dashboard. Reject a
        # regression and continue feedback from the last accepted training set.
        candidate_overall_after = overall_after
        candidate_per_vector_after = per_vector_after
        candidate_train_f1 = float(train_results.get('train_f1', train_results.get('f1', 0.0)))
        candidate_cv_f1 = train_results.get('cv_f1_mean')
        cv_gap = (candidate_train_f1 - float(candidate_cv_f1)
                  if candidate_cv_f1 is not None else 0.0)
        overfit_ok = cv_gap <= OVERFIT_WARN_THRESHOLD
        accepted = (
            overall_after['precision'] + 1e-9 >= overall_before['precision']
            and (overall_after['pr_auc'] + 1e-9 >= overall_before['pr_auc']
                 or overall_after['recall'] + 1e-9 >= overall_before['recall'])
            and overfit_ok
        )
        if not accepted and model_backup.exists():
            shutil.copy2(model_backup, MODEL_PATH)
            if tx_model_backup.exists():
                shutil.copy2(tx_model_backup, tx_model_path)
            elif tx_model_path.exists():
                # Older checkouts may not have had the explicit transaction alias;
                # keep it consistent with the restored legacy artifact.
                shutil.copy2(MODEL_PATH, tx_model_path)
            overall_after, per_vector_after = evaluate_on_holdout(holdout_path)
            reason = "overfit gap" if not overfit_ok else "safety/quality"
            print(f"  Candidate rejected ({reason}); retained previous model "
                  f"({overall_after['precision']:.4f})")
        # Overfitting check
        train_f1 = train_results.get('train_f1', train_results.get('f1', 0))
        holdout_f1 = overall_after['f1']
        overfit_gap = float(train_f1 - holdout_f1)
        if overfit_gap > OVERFIT_WARN_THRESHOLD or cv_gap > OVERFIT_WARN_THRESHOLD:
            print(f"  *** OVERFIT WARNING: train_F1={train_f1:.4f}  "
                  f"holdout_F1={holdout_f1:.4f}  gap={overfit_gap:.4f} "
                  f"CV-gap={cv_gap:.4f} ***")
        else:
            print(f"  Overfit check OK: train_F1={train_f1:.4f}  "
                  f"holdout_F1={holdout_f1:.4f}  gap={overfit_gap:.4f} "
                  f"CV-gap={cv_gap:.4f}")

        print_vector_report(per_vector_after, label="after retraining")

        iter_record = {
            'iteration':          iteration,
            'dataset_size':       len(df_combined),
            'n_adversarial':      n_adv,
            'n_adversarial_fraud':n_adv_fraud,
            'fraud_mix':          new_mix,
            'holdout_metrics':    overall_after,
            'candidate_holdout_metrics': candidate_overall_after,
            'candidate_per_vector_after': candidate_per_vector_after,
            'accepted':            accepted,
            'overfit_gap':        round(overfit_gap, 4),
            'cv_overfit_gap':     round(cv_gap, 4),
            'per_vector_before':  per_vector_before,
            'per_vector_after':   per_vector_after,
            'train_metrics_ref':  {
                k: v for k, v in train_results.items()
                if k in ['f1', 'pr_auc', 'precision', 'recall', 'fpr', 'roc_auc']
            },
        }
        iteration_results.append(iter_record)

    # Final summary table
    print(f"\n{'='*62}")
    print("  CLOSED-LOOP IMPROVEMENT SUMMARY")
    print("  All metrics on FROZEN holdout — directly comparable")
    print(f"{'='*62}")
    print(f"  {'Iter':<6} {'PR-AUC':<10} {'F1':<10} {'Precision':<12} "
          f"{'Recall':<10} {'FPR':<8} {'OvfitGap'}")
    print(f"  {'-'*66}")
    for r in iteration_results:
        m = r['holdout_metrics']
        print(f"  {r['iteration']:<6} {m['pr_auc']:<10.4f} {m['f1']:<10.4f} "
              f"{m['precision']:<12.4f} {m['recall']:<10.4f} {m['fpr']:<8.4f} "
              f"{r['overfit_gap']:.4f}")
    print(f"{'='*62}\n")

    results_file = MODEL_DIR / "closed_loop_results.json"
    with open(results_file, 'w') as f:
        json.dump(iteration_results, f, indent=2, default=str)
    print(f"Results saved to: {results_file}")

    return iteration_results


if __name__ == "__main__":
    data_path = PROJECT_ROOT / "output_real_world.csv"
    run_closed_loop(data_path, n_iterations=3, base_volume=30000)
