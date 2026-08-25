"""
Document Detector
=================
Anomaly scorer for forged KYC/KYB documents and AI-generated financial documents
(checks, invoices, tax documents, shipping proof).

Covers threat categories:
  - Identity Layer (1): Synthetic IDs, deepfake liveness bypass, forged KYC
  - Document Forgery (3): AI-generated checks, invoices, tax docs

Approach: Rule-based heuristics + z-score statistical anomaly detection on
document field patterns. Trained anomalies are grounded in real KYC fraud signals:
  - Address/issuer state mismatch
  - Missing metadata (AI-generated docs often have no EXIF/creation timestamp)
  - MICR checksum failures
  - Font/microprint inconsistencies (flagged by the artifact generator)
  - SSN pattern anomalies
"""
from __future__ import annotations
import json
import re
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Any, List, Optional

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "document_model.pkl"

# Weights for each detected anomaly type
ANOMALY_WEIGHTS: Dict[str, float] = {
    "address_state_issuer_mismatch":     0.35,
    "font_inconsistency_detected":        0.30,
    "metadata_creation_timestamp_missing": 0.25,
    "microprint_absent":                  0.25,
    "routing_number_invalid_checksum":    0.40,
    "amount_numeral_written_mismatch":    0.35,
    "signature_pixel_artifact":           0.30,
    "micr_line_font_inconsistency":       0.35,
    "ai_generated_document":              0.50,
    "ai_generated_check":                 0.50,
    "remote_deposit_capture":             0.20,
}


def _extract_document(row: dict) -> Optional[Dict[str, Any]]:
    """Extract genai_artifact with document modality."""
    artifact = row.get('genai_artifact', {})
    # Handle NaN
    if artifact is None or isinstance(artifact, float):
        return None
    if isinstance(artifact, str):
        try:
            artifact = json.loads(artifact) if artifact.strip() else {}
        except Exception:
            artifact = {}
    if not isinstance(artifact, dict) or not artifact:
        return None
    modality = artifact.get('modality', '')
    if modality == 'document':
        return artifact
    return None


def _score_document(artifact: Dict[str, Any]) -> float:
    """Score document anomalies. Returns risk score in [0, 1]."""
    anomalies = artifact.get('anomalies', []) + artifact.get('red_flags', [])
    score = 0.0
    for anomaly in anomalies:
        score += ANOMALY_WEIGHTS.get(anomaly, 0.10)
    # Cap at 1.0 with sigmoid-like smoothing for multi-anomaly cases
    return float(1 - np.exp(-score))


def _ssn_anomaly(fields: Dict[str, Any]) -> float:
    """Check SSN pattern validity."""
    ssn = fields.get('ssn_pattern', '')
    if not ssn:
        return 0.0
    # Simple check: SSN should be NNN-NN-NNNN
    if not re.match(r'^\d{3}-\d{2}-\d{4}$', ssn):
        return 0.3
    # Area number 000, 666, 900-999 are invalid
    area = int(ssn.split('-')[0])
    if area == 0 or area == 666 or area >= 900:
        return 0.5
    return 0.0


def _date_anomaly(fields: Dict[str, Any]) -> float:
    """Check for date inconsistencies in document fields."""
    issue = fields.get('issue_date', '')
    expiry = fields.get('expiry_date', '')
    if not issue or not expiry:
        return 0.0
    try:
        from datetime import date
        issue_year = int(issue[:4])
        expiry_year = int(expiry[:4])
        if expiry_year < issue_year:
            return 0.8  # Expiry before issue — clear forgery
        if expiry_year - issue_year not in [5, 10]:
            return 0.2  # Unusual validity period
    except Exception:
        pass
    return 0.0


class DocumentDetector:
    """Rule-based + statistical anomaly scorer for forged document detection."""

    CATEGORIES_COVERED = [
        "Identity Layer (Synthetic IDs, Deepfake liveness, Forged KYC/KYB)",
        "Document Forgery (AI checks, synthetic invoices, forged tax docs)",
    ]

    def __init__(self):
        self.thresholds: Dict[str, float] = {}
        self._load()

    def _load(self):
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            self.thresholds = bundle.get('thresholds', {})

    def fit(self, df: pd.DataFrame) -> dict:
        """Calibrate thresholds on labelled data."""
        scores = self._score_all(df)
        labels = df['is_fraud'].astype(int).values

        # Find threshold maximising F1 among rows with document artifacts
        doc_mask = np.array([
            _extract_document(r.to_dict()) is not None for _, r in df.iterrows()
        ])

        if doc_mask.sum() > 0:
            from sklearn.metrics import precision_recall_curve, f1_score, auc
            doc_scores = scores[doc_mask]
            doc_labels = labels[doc_mask]
            p, r, thresholds = precision_recall_curve(doc_labels, doc_scores)
            f1s = 2 * p * r / (p + r + 1e-8)
            best_idx = np.argmax(f1s)
            self.thresholds['document'] = float(thresholds[best_idx]) if len(thresholds) > best_idx else 0.35
            pr_auc = float(auc(r, p))
        else:
            self.thresholds['document'] = 0.35
            pr_auc = 0.0

        from sklearn.metrics import f1_score, precision_score, recall_score
        preds = (scores >= self.thresholds['document']).astype(int)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({'thresholds': self.thresholds}, MODEL_PATH)

        return {
            "detector": "DocumentDetector",
            "f1": float(f1_score(labels, preds, zero_division=0)),
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "pr_auc": pr_auc,
            "threshold": self.thresholds.get('document', 0.35),
            "n_document_samples": int(doc_mask.sum()),
        }

    def _score_all(self, df: pd.DataFrame) -> np.ndarray:
        scores = np.zeros(len(df))
        for i, (_, row) in enumerate(df.iterrows()):
            row_dict = row.to_dict()
            artifact = _extract_document(row_dict)
            if artifact is None:
                scores[i] = 0.0
                continue
            base_score = _score_document(artifact)
            fields = artifact.get('fields', {})
            base_score += _ssn_anomaly(fields) * 0.5
            base_score += _date_anomaly(fields) * 0.5
            scores[i] = min(base_score, 1.0)
        return scores

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self._score_all(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        threshold = self.thresholds.get('document', 0.35)
        return (self.score(df) >= threshold).astype(int)
