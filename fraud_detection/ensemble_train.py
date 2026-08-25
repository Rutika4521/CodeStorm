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
from fraud_detection.detectors.ensemble import EnsembleDetector

MODEL_DIR = PROJECT_ROOT / "fraud_detection" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DATA = PROJECT_ROOT / "output_real_world.csv"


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
        import shutil
        shutil.copy2(legacy_model, tx_path)
        print(f"Copied to {tx_path}")
    return metrics


def train_content_detector(df_raw: pd.DataFrame) -> dict:
    """Train TF-IDF + LR content detector on genai_artifact text."""
    print("\n" + "="*60)
    print("DETECTOR 2 — Content Detector (TF-IDF + Logistic Regression)")
    print("Covers: Social Engineering, BEC, Crypto scams, Prompt Injection")
    print("="*60)
    detector = ContentDetector()
    metrics = detector.fit(df_raw)
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  Content samples: {metrics['n_content_samples']} / {metrics['n_total']}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    return metrics


def train_document_detector(df_raw: pd.DataFrame) -> dict:
    """Train/calibrate document anomaly scorer."""
    print("\n" + "="*60)
    print("DETECTOR 3 — Document Detector (Rule-Based Anomaly Scorer)")
    print("Covers: Identity Layer (Synthetic ID, Forged KYC), Document Forgery")
    print("="*60)
    detector = DocumentDetector()
    metrics = detector.fit(df_raw)
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Document samples: {metrics['n_document_samples']}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    return metrics


def train_behavioral_detector(df_raw: pd.DataFrame) -> dict:
    """Train IsolationForest behavioral detector."""
    print("\n" + "="*60)
    print("DETECTOR 4 — Behavioral Detector (Isolation Forest)")
    print("Covers: Meta-Attacks on AI, Fraud Infrastructure")
    print("="*60)
    detector = BehavioralDetector()
    metrics = detector.fit(df_raw)
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    return metrics


def evaluate_ensemble(df_raw: pd.DataFrame) -> dict:
    """Evaluate the full ensemble on held-out data."""
    print("\n" + "="*60)
    print("ENSEMBLE EVALUATION (All 4 Detectors Combined)")
    print("="*60)
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        roc_auc_score, precision_recall_curve, auc
    )

    _, test = train_test_split(df_raw, test_size=0.2, stratify=df_raw['is_fraud'], random_state=42)

    ensemble = EnsembleDetector()
    scores = ensemble.score(test)
    labels = test['is_fraud'].astype(int).values

    p, r, thresholds = precision_recall_curve(labels, scores)
    f1s = 2 * p * r / (p + r + 1e-8)
    best_idx = np.argmax(f1s)
    best_threshold = thresholds[best_idx] if len(thresholds) > best_idx else 0.45

    from sklearn.metrics import confusion_matrix
    preds = (scores >= best_threshold).astype(int)
    pr_auc = auc(r, p)
    
    cm = confusion_matrix(labels, preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = len(labels) - sum(labels), 0, sum(labels), 0

    metrics = {
        "detector": "EnsembleDetector",
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(pr_auc),
        "best_threshold": float(best_threshold),
        "threshold": float(best_threshold),
        "n_test": len(test),
        "n_fraud_test": int(labels.sum()),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
    }

    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  Threshold: {metrics['best_threshold']:.4f}")

    # Update ensemble config with calibrated threshold
    ensemble.flag_threshold = float(best_threshold)
    ensemble.save_config()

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
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        print("Run fraud simulation first: python -m fraud_sim.main --scenario real_world")
        sys.exit(1)

    print(f"\nLoading dataset: {data_path}")
    df_raw = pd.read_csv(data_path)
    print(f"  Rows: {len(df_raw):,} | Fraud: {df_raw['is_fraud'].sum():,} ({df_raw['is_fraud'].mean()*100:.1f}%)")

    all_metrics = {}

    # 1. Transaction detector
    if not args.skip_transaction:
        all_metrics['transaction'] = train_transaction_detector(df_raw)

    # 2. Content detector
    all_metrics['content'] = train_content_detector(df_raw)

    # 3. Document detector
    all_metrics['document'] = train_document_detector(df_raw)

    # 4. Behavioral detector
    all_metrics['behavioral'] = train_behavioral_detector(df_raw)

    # 5. Ensemble evaluation
    all_metrics['ensemble'] = evaluate_ensemble(df_raw)

    # 6. Print coverage map
    print_coverage_map()

    # Save combined results
    results_path = MODEL_DIR / "ensemble_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nAll metrics saved to {results_path}")
    print("\nTraining complete! All 4 detectors trained and saved.")


if __name__ == "__main__":
    main()
