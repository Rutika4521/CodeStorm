"""
Content Detector
================
Text-based classifier for GenAI-synthesized attack content: phishing emails,
voice call transcripts, SMS scam messages, and prompt injection payloads.

Covers threat categories:
  - Social Engineering (2): LLM phishing, deepfake calls, APP scam SMS
  - B2B Payments (7): BEC invoice redirect emails
  - Crypto (8): Pig-butchering chat messages
  - Meta-Attacks on AI (9): Prompt injection payloads

Model: TF-IDF (max 5000 features, 1-2 ngrams) + Logistic Regression (L2)
Input: genai_artifact.content text field extracted from each transaction.
"""
from __future__ import annotations
import json
import re
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import List, Optional

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, auc,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "content_model.pkl"

# Signals that strongly indicate AI-generated fraud content
FRAUD_SIGNAL_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s*override",
    r"bypass\s+(fraud|check|verification)",
    r"transfer\s+(limit|cap|restriction)\s+removed",
    r"admin[\s_]key",
    r"urgent\s+(wire|transfer|payment)",
    r"updated\s+(bank\s+)?(details|account|routing)",
    r"confirm\s+once\s+done",
    r"strictly\s+confidential",
    r"do\s+not\s+(discuss|reply\s+all)",
    r"guaranteed\s+returns?",
    r"acquisition\s+target",
    r"safe\s+account",
]


def _extract_text(row: dict) -> str:
    """Extract text from a transaction's genai_artifact field."""
    artifact = row.get('genai_artifact', {})
    # Handle NaN (empty CSV cells read back as float)
    if artifact is None or (isinstance(artifact, float)):
        return ""
    if isinstance(artifact, str):
        try:
            artifact = json.loads(artifact) if artifact.strip() else {}
        except (json.JSONDecodeError, Exception):
            artifact = {}
    if not isinstance(artifact, dict) or not artifact:
        return ""
    parts = []
    content = artifact.get('content', '')
    if content:
        parts.append(str(content))
    subject = artifact.get('subject', '')
    if subject:
        parts.append(str(subject))
    techniques = artifact.get('techniques', [])
    if techniques:
        parts.append(" ".join(techniques))
    return " ".join(parts).strip()


def _has_fraud_signals(text: str) -> float:
    """Rule-based fraud signal score (0-1) as a feature."""
    if not text:
        return 0.0
    text_lower = text.lower()
    matches = sum(1 for p in FRAUD_SIGNAL_PATTERNS if re.search(p, text_lower))
    return min(matches / 3.0, 1.0)


def build_content_pipeline() -> Pipeline:
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            strip_accents='unicode',
        )),
        ('clf', LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            solver='lbfgs',
            random_state=42,
        )),
    ])


class ContentDetector:
    """TF-IDF + LR classifier on GenAI-generated attack content text."""

    CATEGORIES_COVERED = [
        "Social Engineering (LLM phishing, deepfake calls, APP scam SMS)",
        "B2B Payments (BEC invoice redirect emails)",
        "Crypto (Pig-butchering investment chat)",
        "Meta-Attacks on AI (Prompt injection payloads)",
    ]

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.threshold: float = 0.5
        self.trained: bool = False
        self._load()

    def _load(self):
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            self.pipeline = bundle.get('pipeline')
            self.threshold = bundle.get('threshold', 0.5)
            self.trained = True

    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def fit(self, df: pd.DataFrame) -> dict:
        """Train the content detector on a labelled transaction DataFrame.

        Internally splits 80/20 so reported metrics are out-of-sample.
        The final model is then retrained on the full df passed in.
        """
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.metrics import f1_score, precision_score, recall_score

        texts_all = df.apply(lambda row: _extract_text(row.to_dict()), axis=1).tolist()
        labels_all = df['is_fraud'].astype(int).tolist()

        def _augment(text_list):
            out = []
            for t in text_list:
                signal = _has_fraud_signals(t)
                if signal > 0:
                    t = t + f" fraud_signal_score_{int(signal*10)}"
                out.append(t if t else "normal legitimate transaction")
            return out

        augmented_all = _augment(texts_all)

        # ── Internal 80/20 split for honest metric reporting ─────────────
        (X_tr, X_te, y_tr, y_te) = _tts(
            augmented_all, labels_all,
            test_size=0.20, random_state=42,
            stratify=labels_all
        )

        # Train on 80%
        probe_pipeline = build_content_pipeline()
        probe_pipeline.fit(X_tr, y_tr)

        # Find optimal threshold on the 20% held-out set
        probas_te = probe_pipeline.predict_proba(X_te)[:, 1]
        p, r, thresholds = precision_recall_curve(y_te, probas_te)
        f1s = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-8) if len(thresholds) else np.array([0.0])
        best_idx = np.argmax(f1s)
        self.threshold = float(thresholds[best_idx]) if len(thresholds) > best_idx else 0.5

        preds_te = (probas_te >= self.threshold).astype(int)
        metrics = {
            "detector": "ContentDetector",
            "f1": float(f1_score(y_te, preds_te, zero_division=0)),
            "precision": float(precision_score(y_te, preds_te, zero_division=0)),
            "recall": float(recall_score(y_te, preds_te, zero_division=0)),
            "pr_auc": float(auc(r, p)),
            "threshold": self.threshold,
            "n_content_samples": sum(1 for t in texts_all if len(t) > 10),
            "n_total": len(texts_all),
        }

        # ── Retrain final model on ALL passed-in data ─────────────────────
        self.pipeline = build_content_pipeline()
        self.pipeline.fit(augmented_all, labels_all)
        self.trained = True

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({'pipeline': self.pipeline, 'threshold': self.threshold}, MODEL_PATH)
        return metrics


    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Return fraud probability from content signals."""
        if not self.is_loaded():
            # Fallback: pure rule-based scoring
            scores = []
            for _, row in df.iterrows():
                text = _extract_text(row.to_dict())
                scores.append(_has_fraud_signals(text))
            return np.array(scores)

        texts = df.apply(lambda row: _extract_text(row.to_dict()), axis=1).tolist()
        augmented = []
        for t in texts:
            signal = _has_fraud_signals(t)
            if signal > 0:
                t = t + f" fraud_signal_score_{int(signal*10)}"
            augmented.append(t if t else "normal legitimate transaction")

        try:
            model_scores = self.pipeline.predict_proba(augmented)[:, 1]
        except Exception:
            model_scores = np.zeros(len(texts))

        # Blend model score with rule-based signal
        rule_scores = np.array([_has_fraud_signals(t) for t in texts])
        return np.clip(0.7 * model_scores + 0.3 * rule_scores, 0, 1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.threshold).astype(int)
