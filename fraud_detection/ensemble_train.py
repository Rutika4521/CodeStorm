"""
Ensemble Training Pipeline
===========================
Trains all four specialist detectors sequentially and saves their models.
Prints a unified evaluation report showing coverage across all 10 threat categories.

Usage:
    python fraud_detection/ensemble_train.py
    python fraud_detection/ensemble_train.py --data output_real_world.csv
"""
import sys
import json
import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fraud_detection.detectors.content_detector import ContentDetector
from fraud_detection.detectors.document_detector import DocumentDetector
from fraud_detection.detectors.behavioral_detector import BehavioralDetector
from fraud_detection.detectors.ensemble import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_FLAG_THRESHOLD,
    DEFAULT_WEIGHTS,
    EnsembleDetector,
)
from fraud_detection.splitting import (
    build_evaluation_groups,
    group_train_calibration_test_indices,
)
from fraud_detection.evaluation import (
    base_rate_operating_report,
    bootstrap_metric_confidence_intervals,
    per_vector_recall_report,
)
from fraud_detection.train import evaluate_at_threshold, find_best_threshold
from fraud_sim.content.specialist_corpus import (
    build_manual_content_calibration, build_manual_specialist_audit,
    build_specialist_corpus, modality_counts,
)
from fraud_detection.run_registry import active_model_dir, atomic_write_bytes, atomic_write_json
from fraud_detection.independent_context import (
    AUDIT_SCENARIOS, augment_selection, augment_training, build_context_cohort,
    ensure_context_columns,
)

MODEL_DIR = active_model_dir()
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DATA = PROJECT_ROOT / "output_real_world.csv"
# Two false reviews per thousand legitimate payments is the calibration ceiling.
# The previous 0.1% ceiling was mathematically incompatible with 50% minimum
# recall on every vector (primarily friendly fraud) even though the production
# promotion ceiling remains a conservative 0.5%.
MAX_CALIBRATION_FPR = 0.002
MIN_CALIBRATION_PRECISION = 0.80
MIN_CALIBRATION_VECTOR_RECALL = 0.50
OFFICIAL_VECTOR_COUNT = 40
OFFICIAL_MIN_TEST_ROWS_PER_VECTOR = 50
OFFICIAL_MIN_CAMPAIGNS_PER_VECTOR = (20, 10, 10)


class EnsembleCalibrationInfeasible(RuntimeError):
    """No tested ensemble operating point satisfies every declared gate."""


def select_constrained_threshold(labels, scores, max_fpr=MAX_CALIBRATION_FPR,
                                 min_precision=MIN_CALIBRATION_PRECISION,
                                 fraud_types=None,
                                 min_vector_recall=0.0):
    """Choose the highest-F1 calibration operating point meeting payment safety constraints."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    ordered_y = labels[order]; ordered_scores = scores[order]
    tp = np.cumsum(ordered_y); fp = np.cumsum(1 - ordered_y)
    positives = max(1, int(labels.sum())); negatives = max(1, int((1 - labels).sum()))
    distinct = np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    precision = tp / np.maximum(1, tp + fp); recall = tp / positives; fpr = fp / negatives
    f1 = 2 * precision * recall / np.maximum(1e-12, precision + recall)
    eligible = distinct & (fpr <= max_fpr) & (precision >= min_precision)
    if fraud_types is not None and min_vector_recall > 0:
        fraud_types = np.asarray(fraud_types, dtype=object)
        vector_threshold_caps = []
        for vector in sorted(set(fraud_types[labels == 1].astype(str))):
            vector_scores = np.sort(scores[(labels == 1) & (fraud_types.astype(str) == vector)])[::-1]
            if not len(vector_scores):
                continue
            required = max(1, int(np.ceil(min_vector_recall * len(vector_scores))))
            vector_threshold_caps.append(float(vector_scores[required - 1]))
        if vector_threshold_caps:
            eligible &= ordered_scores <= min(vector_threshold_caps)
    if not eligible.any():
        raise ValueError("No calibration threshold satisfies precision/FPR safety constraints")
    eligible_indices = np.flatnonzero(eligible)
    best = eligible_indices[np.argmax(f1[eligible_indices])]
    return float(ordered_scores[best]), {
        "f1": float(f1[best]), "precision": float(precision[best]),
        "recall": float(recall[best]), "fpr": float(fpr[best]),
    }


def train_transaction_detector(df_raw: pd.DataFrame) -> dict:
    """Train XGBoost transaction detector (Pillar 3 core model)."""
    print("\n" + "="*60)
    print("DETECTOR 1 — Transaction Detector (XGBoost)")
    print("Covers: Card-Present, Card-Not-Present, Real-Time Rails")
    print("="*60)

    import tempfile, os
    from fraud_detection.train import train as _train

    # Write to temp file so train() can use its standard load path
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        df_raw.to_csv(f.name, index=False)
        tmp_path = Path(f.name)

    try:
        metrics = _train(data_path=tmp_path, save_model=True)
    finally:
        os.unlink(tmp_path)

    # Rename the saved model to transaction_model.pkl as well
    legacy_model = MODEL_DIR / "fraud_model.pkl"
    tx_path = MODEL_DIR / "transaction_model.pkl"
    if legacy_model.exists():
        atomic_write_bytes(tx_path, legacy_model.read_bytes())
        print(f"Copied to {tx_path}")
    return metrics


def train_content_detector(train_df: pd.DataFrame, calibration_df: pd.DataFrame,
                           test_df: pd.DataFrame,
                           transaction_train_df: pd.DataFrame | None = None) -> dict:
    """Train TF-IDF + LR content detector on genai_artifact text."""
    print("\n" + "="*60)
    print("DETECTOR 2 — Content Detector (TF-IDF + Logistic Regression)")
    print("Covers: Social Engineering, BEC, Crypto scams, Prompt Injection")
    print("="*60)
    detector = ContentDetector()
    # Combine independent hard-negative/positive artifacts with only the
    # campaign-separated transaction TRAIN partition. This teaches the raw-text
    # model the executable vector vocabulary without touching calibration/test.
    production_rows = pd.DataFrame()
    if transaction_train_df is not None:
        from fraud_detection.detectors.content_detector import content_mask
        production_rows = transaction_train_df.loc[
            content_mask(transaction_train_df)
        ].copy()
    fit_rows = pd.concat([train_df, production_rows], ignore_index=True)
    metrics = detector.fit(fit_rows, calibration_df, test_df)
    metrics['n_transaction_train_content_samples'] = int(len(production_rows))
    metrics['training_corpus'] = (
        'independent hard-negative artifact benchmark plus campaign-separated '
        'executable-vector training artifacts'
    )
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  Content samples: train={metrics['n_train_content_samples']:,} | "
          f"calibration={metrics['n_calibration_content_samples']:,} | "
          f"test={metrics['n_test_content_samples']:,}")
    print(f"  Confusion matrix [[TN,FP],[FN,TP]]: {metrics['confusion_matrix']}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    return metrics


def train_document_detector(train_df: pd.DataFrame, calibration_df: pd.DataFrame,
                            test_df: pd.DataFrame) -> dict:
    """Train/calibrate document anomaly scorer."""
    print("\n" + "="*60)
    print("DETECTOR 3 — Document Detector (Derived Features + Logistic Regression)")
    print("Covers: Identity Layer (Synthetic ID, Forged KYC), Document Forgery")
    print("="*60)
    detector = DocumentDetector()
    metrics = detector.fit(train_df, calibration_df, test_df)
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Document samples: train={metrics['n_train_document_samples']:,} | "
          f"calibration={metrics['n_calibration_document_samples']:,} | "
          f"test={metrics['n_test_document_samples']:,}")
    print(f"  Confusion matrix [[TN,FP],[FN,TP]]: {metrics['confusion_matrix']}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    return metrics


def train_behavioral_detector(train_df: pd.DataFrame, calibration_df: pd.DataFrame,
                              test_df: pd.DataFrame) -> dict:
    """Train the supervised history/graph behavioral detector."""
    print("\n" + "="*60)
    print("DETECTOR 4 — Behavioral Detector (History Gradient Boosting)")
    print("Covers: All vectors through history and entity-graph signals")
    print("="*60)
    detector = BehavioralDetector()
    metrics = detector.fit(train_df, calibration_df, test_df)
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  Evaluation cohort: {metrics['n_test_scope_samples']:,}")
    print(f"  Confusion matrix [[TN,FP],[FN,TP]]: {metrics['confusion_matrix']}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    return metrics


def calibrate_ensemble(ensemble: EnsembleDetector, calibration_df: pd.DataFrame) -> dict:
    """Select synchronous live-payment weights/threshold on calibration only.

    Content and document inspection remain independently evaluated asynchronous
    review evidence. The integrated synthetic dataset has fraud artifacts on
    nearly every attack but no comparable legitimate artifact prevalence, so
    using their presence in the primary payment metric would inflate efficacy.
    """
    labels = calibration_df['is_fraud'].astype(int).values
    breakdown = ensemble.score_stream(calibration_df)
    batch_breakdown = ensemble.score_breakdown(calibration_df)
    calibration_stream_delta = float(np.max(np.abs(
        breakdown['behavioral_score'].to_numpy()
        - batch_breakdown['behavioral_score'].to_numpy()
    ))) if len(calibration_df) else 0.0
    if calibration_stream_delta > 1e-12:
        raise AssertionError(
            f"calibration batch/stream behavioral score mismatch: {calibration_stream_delta}"
        )
    detector_scores = {
        'transaction': breakdown['transaction_score'].to_numpy(),
        'content': breakdown['content_score'].to_numpy(),
        'document': breakdown['document_score'].to_numpy(),
        'behavioral': breakdown['behavioral_score'].to_numpy(),
    }

    candidates = [{
        'transaction': float(transaction_weight),
        'content': 0.0,
        'document': 0.0,
        'behavioral': float(1.0 - transaction_weight),
    } for transaction_weight in np.linspace(.10, .90, 17)]

    best = None
    seen = set()
    for weights in candidates:
        total = sum(weights.values()) or 1.0
        normalized = {key: value / total for key, value in weights.items()}
        signature = tuple(round(normalized[key], 6) for key in sorted(normalized))
        if signature in seen:
            continue
        seen.add(signature)
        scores = sum(
            detector_scores[key] * normalized[key] for key in detector_scores
        )
        try:
            threshold, constrained = select_constrained_threshold(
                labels,
                scores,
                fraud_types=calibration_df["fraud_type"].fillna("").astype(str).to_numpy(),
                min_vector_recall=MIN_CALIBRATION_VECTOR_RECALL,
            )
        except ValueError:
            continue
        metrics = evaluate_at_threshold(labels, scores, threshold)
        metrics['operating_constraints'] = {
            'max_fpr': MAX_CALIBRATION_FPR,
            'min_precision': MIN_CALIBRATION_PRECISION,
            'constraints_satisfied': True,
        }
        objective = (metrics['f1'], metrics['recall'], metrics['pr_auc'])
        if best is None or objective > best[0]:
            best = (objective, normalized, threshold, metrics)

    if best is None:
        raise EnsembleCalibrationInfeasible(
            "No ensemble weight set met calibration operating constraints"
        )
    _, weights, threshold, metrics = best
    ensemble.weights = weights
    ensemble.flag_threshold = float(threshold)
    ensemble.save_config()
    metrics['selected_weights'] = weights
    metrics['threshold_source'] = 'campaign-disjoint calibration set'
    metrics['candidate_weight_sets'] = len(seen)
    metrics['decision_policy'] = 'synchronous transaction + behavioral scoring'
    metrics['asynchronous_review_detectors'] = ['content', 'document']
    metrics['artifact_prevalence_guardrail'] = (
        'content/document excluded from integrated payment metric until matched '
        'legitimate artifact prevalence is available'
    )
    metrics['minimum_calibration_vector_recall_constraint'] = (
        MIN_CALIBRATION_VECTOR_RECALL
    )
    metrics['streaming_parity_audit'] = {
        'passed': True, 'maximum_absolute_behavioral_score_delta': calibration_stream_delta,
    }
    return metrics


def evaluate_ensemble(calibration_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Calibrate the ensemble, then evaluate once on untouched final test.

    Specialist detectors were fitted before this function on the training set.
    Calibration selects weights/threshold. Final test participates in neither.
    """
    print("\n" + "="*60)
    print("LIVE-PAYMENT ENSEMBLE (Transaction + Behavioral; Deep Review Async)")
    print(f"  Calibration: {len(calibration_df):,} rows | Final test: {len(test_df):,} rows")
    print("="*60)
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        roc_auc_score, precision_recall_curve, auc
    )

    ensemble = EnsembleDetector()
    # Never seed calibration with a configuration selected by a previous run's
    # final test. Start every experiment from fixed, code-defined defaults.
    ensemble.weights = DEFAULT_WEIGHTS.copy()
    ensemble.flag_threshold = DEFAULT_FLAG_THRESHOLD
    ensemble.block_threshold = DEFAULT_BLOCK_THRESHOLD
    calibration_metrics = calibrate_ensemble(ensemble, calibration_df)
    print(
        f"  Locked calibration threshold: {ensemble.flag_threshold:.4f} | "
        f"weights={json.dumps(ensemble.weights, sort_keys=True)}"
    )

    # Score final test once with calibration-locked settings.
    scores = ensemble.score_stream(test_df)['ensemble_score'].to_numpy()
    offline_batch_scores = ensemble.score(test_df)
    maximum_stream_delta = float(np.max(np.abs(
        scores - offline_batch_scores
    ))) if len(test_df) else 0.0
    if maximum_stream_delta > 1e-12:
        raise AssertionError(
            f"final-test batch/stream ensemble score mismatch: {maximum_stream_delta}"
        )
    labels = test_df['is_fraud'].astype(int).values

    if len(np.unique(labels)) < 2:
        print("  WARNING: test set has only one class — cannot compute AUC")
        return {"detector": "EnsembleDetector", "f1": 0.0, "precision": 0.0,
                "recall": 0.0, "roc_auc": 0.0, "pr_auc": 0.0,
                "best_threshold": 0.45, "threshold": 0.45,
                "n_test": len(test_df), "n_fraud_test": int(labels.sum()),
                "true_negatives": 0, "false_positives": 0,
                "false_negatives": 0, "true_positives": 0, "fpr": 0.0}

    from sklearn.metrics import confusion_matrix
    locked_threshold = ensemble.flag_threshold
    preds = (scores >= locked_threshold).astype(int)
    p, r, _ = precision_recall_curve(labels, scores)
    pr_auc = float(auc(r, p))

    cm = confusion_matrix(labels, preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = int(len(labels) - labels.sum()), 0, int(labels.sum()), 0

    metrics = {
        "detector": "EnsembleDetector",
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(pr_auc),
        "best_threshold": float(locked_threshold),
        "threshold": float(locked_threshold),
        "n_test": len(test_df),
        "n_fraud_test": int(labels.sum()),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "selected_weights": ensemble.weights,
        "calibration_metrics": calibration_metrics,
        "threshold_source": "campaign-disjoint calibration set",
        "final_test_touched_during_selection": False,
        "decision_policy": "synchronous transaction + behavioral scoring",
        "evaluation_mode": "chronological one-event streaming replay",
        "live_state_contract": "BehavioralStateStore",
        "streaming_parity_audit": {
            "passed": True,
            "maximum_absolute_ensemble_score_delta": maximum_stream_delta,
            "rows_replayed": int(len(test_df)),
        },
        "asynchronous_review_detectors": ["content", "document"],
    }
    metrics['confidence_intervals_95'] = bootstrap_metric_confidence_intervals(
        labels,
        scores,
        locked_threshold,
        groups=build_evaluation_groups(test_df.reset_index(drop=True)),
        n_bootstrap=500,
        confidence=0.95,
        seed=42,
    )
    from fraud_sim.vector_specs import VECTOR_SPECS
    metrics['vector_evaluation'] = per_vector_recall_report(
        labels,
        scores,
        locked_threshold,
        fraud_types=test_df["fraud_type"].fillna("").astype(str).to_numpy(),
        groups=build_evaluation_groups(test_df.reset_index(drop=True)),
        expected_vectors=VECTOR_SPECS,
        n_bootstrap=500,
        confidence=0.95,
        seed=42,
    )
    metrics['base_rate_operating_analysis'] = base_rate_operating_report(
        labels, scores, locked_threshold,
        prevalences=(0.001, 0.005, 0.01, 492 / 284_807),
        payments=1_000_000,
    )

    print(f"  F1:        {metrics['f1']:.4f}  (on {len(test_df):,} held-out rows)")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  FPR:       {metrics['fpr']:.4f}")
    print(f"  Locked threshold: {metrics['best_threshold']:.4f}")
    print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")
    print("  Final-test 95% group-bootstrap confidence intervals:")
    for metric in ('f1', 'precision', 'recall', 'pr_auc', 'roc_auc', 'fpr'):
        ci = metrics['confidence_intervals_95'][metric]
        print(f"    {metric:<10} [{ci['lower']:.4f}, {ci['upper']:.4f}]")

    return metrics


def evaluate_independent_context_audit(seed: int = 81_001) -> dict:
    """Score the locked ensemble on a second, never-selected manual cohort."""
    audit = build_context_cohort(
        partition="audit", seed=seed, campaigns_per_scenario=12,
        rows_per_campaign=8, legitimate_rows=6000,
    )
    ensemble = EnsembleDetector()
    scores = ensemble.score_stream(audit, include_deep=False)["ensemble_score"].to_numpy()
    labels = audit["is_fraud"].astype(int).to_numpy()
    metrics = evaluate_at_threshold(labels, scores, ensemble.flag_threshold)
    predictions = scores >= ensemble.flag_threshold
    per_scenario = {}
    recalls = []
    for scenario in AUDIT_SCENARIOS:
        selected = audit["fraud_type"].eq(f"INDEPENDENT_AUDIT_{scenario}").to_numpy()
        recall = float(predictions[selected].mean()) if selected.any() else 0.0
        recalls.append(recall)
        per_scenario[scenario] = {
            "rows": int(selected.sum()),
            "campaigns": int(audit.loc[selected, "fraud_campaign_id"].nunique()),
            "recall": recall,
        }
    metrics.update({
        "source": "second hand-coded cohort; no VectorSpec, ScenarioRunner or fraud agents",
        "selection_use": "none", "threshold_locked_before_audit": True,
        "seed": seed, "scenario_count": len(AUDIT_SCENARIOS),
        "macro_unseen_scenario_recall": float(np.mean(recalls)),
        "worst_unseen_scenario_recall": float(min(recalls)),
        "per_scenario": per_scenario,
        "minimum_required_macro_recall": .80,
    })
    metrics["winner_gate_passed"] = metrics["macro_unseen_scenario_recall"] >= .80
    return metrics


def print_coverage_map():
    print("\n" + "="*60)
    print("THREAT COVERAGE MAP — 10 Categories x 4 Detectors")
    print("="*60)
    coverage = EnsembleDetector.coverage_map()
    for category, detector in coverage.items():
        print(f"  {category:<30} -> {detector}")


def main():
    parser = argparse.ArgumentParser(description="Train all 4 fraud detectors")
    parser.add_argument('--data', type=str, default=str(DEFAULT_DATA))
    parser.add_argument('--skip-transaction', action='store_true')
    parser.add_argument('--required-vector-count', type=int, default=None)
    parser.add_argument('--minimum-test-rows-per-vector', type=int, default=0)
    parser.add_argument('--minimum-train-campaigns-per-vector', type=int, default=1)
    parser.add_argument('--minimum-calibration-campaigns-per-vector', type=int, default=1)
    parser.add_argument('--minimum-test-campaigns-per-vector', type=int, default=1)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        print("Run fraud simulation first: python -m fraud_sim.main --scenario real_world")
        sys.exit(1)

    print(f"\nLoading dataset: {data_path}")
    df_raw = pd.read_csv(data_path, low_memory=False)
    print(f"  Rows: {len(df_raw):,} | Fraud: {df_raw['is_fraud'].sum():,} ({df_raw['is_fraud'].mean()*100:.1f}%)")

    # ── ONE group-disjoint train/calibration/final-test protocol ──────────
    train_idx, calibration_idx, test_idx, outer_split_audit = (
        group_train_calibration_test_indices(
            df_raw.reset_index(drop=True),
            train_size=0.65,
            calibration_size=0.15,
            test_size=0.20,
            seed=42,
            minimum_test_rows_per_vector=args.minimum_test_rows_per_vector,
            minimum_campaigns_per_vector=(
                args.minimum_train_campaigns_per_vector,
                args.minimum_calibration_campaigns_per_vector,
                args.minimum_test_campaigns_per_vector,
            ),
            required_vector_count=args.required_vector_count,
        )
    )
    train_df = df_raw.iloc[train_idx].reset_index(drop=True)
    calibration_df = df_raw.iloc[calibration_idx].reset_index(drop=True)
    test_df = df_raw.iloc[test_idx].reset_index(drop=True)
    # Context hardening is appended only after the official outer split. The
    # final benchmark rows remain untouched and a second independent audit is
    # constructed only after every model/threshold choice is locked.
    model_train_df, context_training_audit = augment_training(train_df)
    model_calibration_df, context_selection_audit = augment_selection(calibration_df)
    test_df = ensure_context_columns(test_df)
    print(
        f"  Train: {len(train_df):,} | Calibration: {len(calibration_df):,} | "
        f"Final test: {len(test_df):,}"
    )
    print(
        f"  Fraud — train: {train_df['is_fraud'].sum():,} | "
        f"calibration: {calibration_df['is_fraud'].sum():,} | "
        f"test: {test_df['is_fraud'].sum():,}"
    )
    print(
        "  Leakage audit: "
        f"groups={outer_split_audit['group_overlap_count']} overlap | "
        f"campaigns={outer_split_audit['fraud_campaign_overlap_count']} overlap"
    )

    all_metrics = {
        'split_audit': outer_split_audit,
        'independent_context_protocol': {
            'training': context_training_audit,
            'selection': context_selection_audit,
            'audit_consumed_during_selection': False,
        },
    }

    # Independent raw-artifact benchmark. Each modality has 1,000 positive
    # and 1,000 hard-negative examples before the fixed 65/15/20 partition.
    specialist = build_specialist_corpus(samples_per_class_per_modality=1000)
    content_modalities = {"email", "sms", "voice_transcript", "prompt_injection", "investment_chat"}
    document_modalities = {"invoice", "check", "identity"}
    content_sets = {
        split: frame[frame['artifact_modality'].isin(content_modalities)].reset_index(drop=True)
        for split, frame in specialist.items()
    }
    manual_content_calibration = build_manual_content_calibration()
    content_sets['calibration'] = pd.concat([
        content_sets['calibration'], manual_content_calibration,
    ], ignore_index=True)
    document_sets = {
        split: frame[frame['artifact_modality'].isin(document_modalities)].reset_index(drop=True)
        for split, frame in specialist.items()
    }
    all_metrics['artifact_benchmark'] = {
        'generator': 'deterministic raw-artifact benchmark v1',
        'samples_per_class_per_modality': 1000,
        'hard_negatives_included': True,
        'train_counts': modality_counts(specialist['train']),
        'calibration_counts': modality_counts(specialist['calibration']),
        'test_counts': modality_counts(specialist['test']),
        'partitions_independent': True,
        'manual_content_calibration_rows': len(manual_content_calibration),
        'manual_audit_disjoint_from_calibration': True,
    }

    # 1. Transaction detector (has its own internal split inside train.py)
    if not args.skip_transaction:
        all_metrics['transaction'] = train_transaction_detector(model_train_df)

    # 2. Content detector — train on train_df only
    all_metrics['content'] = train_content_detector(
        content_sets['train'], content_sets['calibration'], content_sets['test'],
        transaction_train_df=train_df)

    # 3. Document detector — train on train_df only
    all_metrics['document'] = train_document_detector(
        document_sets['train'], document_sets['calibration'], document_sets['test'])

    # A locked-threshold audit on hand-authored artifacts that never calls the
    # benchmark templates. This is independent internal evidence, not presented
    # as an externally sourced corpus.
    manual_audit = build_manual_specialist_audit()
    all_metrics['specialist_manual_audit'] = {
        'source': 'manually authored, template-independent internal audit',
        'external_evidence': False,
        'thresholds_locked_before_audit': True,
        'content': ContentDetector().evaluate_artifact_audit(manual_audit),
        'document': DocumentDetector().evaluate_artifact_audit(manual_audit),
        'counts': modality_counts(manual_audit),
    }

    # 4. Behavioral detector — train on train_df only
    all_metrics['behavioral'] = train_behavioral_detector(
        model_train_df, model_calibration_df, test_df
    )

    # 5. Ensemble evaluation on held-out test_df (never seen by any detector)
    all_metrics['ensemble'] = evaluate_ensemble(model_calibration_df, test_df)
    all_metrics['independent_context_audit'] = evaluate_independent_context_audit()

    # 6. Print coverage map
    print_coverage_map()

    # Save combined results
    results_path = MODEL_DIR / "ensemble_results.json"
    atomic_write_json(results_path, all_metrics)
    print(f"\nAll metrics saved to {results_path}")
    print("\nTraining complete! All 4 detectors trained and saved.")


if __name__ == "__main__":
    main()
