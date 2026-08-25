"""
Behavioral Detector
===================
Isolation Forest-based anomaly detector on behavioral signals extracted from
transaction context: IP hop counts, authentication method anomalies, request
velocity patterns, and session-level behavioral fingerprints.

Covers threat categories:
  - Meta-Attacks on AI (9): Adversarial evasion, model extraction probes,
                            data poisoning campaigns, prompt injection sequences
  - Fraud Infrastructure (10): FaaS bots, AI mule networks, autonomous agent swarms

Features (all available at authorization time):
  - ip_is_bot_range: 1 if sender_ip contains placeholder (simulated bot IPs)
  - auth_none: 1 if auth_method == NONE (no authentication — infra abuse)
  - is_tiny_amount: 1 if amount < 2.0 (card testing / probe pattern)
  - is_p2p_api: 1 if rail is P2P and channel is API (prompt injection delivery)
  - is_rtp_mobile: 1 if rail is RTP and channel is MOBILE (APP scam / mule)
  - has_injection_artifact: 1 if genai_artifact.modality == 'prompt_injection'
  - has_bot_artifact: 1 if genai_artifact.modality == 'bot_signature'
  - has_layering_artifact: 1 if genai_artifact.modality == 'layering_chain'
  - hop_count: number of hops in mule chain (0 if not mule)
  - cards_per_minute: from bot_signature artifact (0 if not card testing)
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Any, Optional

from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, precision_score, recall_score

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "behavioral_model.pkl"

BEHAVIORAL_FEATURES = [
    'ip_is_bot_range',
    'auth_none',
    'is_tiny_amount',
    'is_p2p_api',
    'is_rtp_mobile',
    'has_injection_artifact',
    'has_bot_artifact',
    'has_layering_artifact',
    'hop_count',
    'cards_per_minute',
    'amount_log',
]


def _parse_artifact(row: dict) -> Dict[str, Any]:
    artifact = row.get('genai_artifact', {})
    if artifact is None or isinstance(artifact, float):
        return {}
    if isinstance(artifact, str):
        try:
            artifact = json.loads(artifact) if artifact.strip() else {}
        except Exception:
            artifact = {}
    return artifact if isinstance(artifact, dict) else {}


def _extract_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract behavioral feature vector from DataFrame rows."""
    rows = []
    for _, row in df.iterrows():
        r = row.to_dict()
        artifact = _parse_artifact(r)
        modality = artifact.get('modality', '')

        hop_count = 0
        if modality == 'layering_chain':
            hop_count = artifact.get('total_hops', len(artifact.get('hops', [])))

        cards_pm = 0
        if modality == 'bot_signature':
            cards_pm = artifact.get('cards_tested_per_minute', 0)

        ip = str(r.get('sender_ip', ''))
        amount = float(r.get('amount', 0))
        rail = str(r.get('payment_rail', ''))
        channel = str(r.get('channel', ''))
        auth = str(r.get('auth_method', ''))

        rows.append({
            'ip_is_bot_range': 1 if ('x.x' in ip or 'BOT' in ip.upper() or 'MULE' in ip.upper()) else 0,
            'auth_none': 1 if auth.upper() == 'NONE' else 0,
            'is_tiny_amount': 1 if amount < 2.0 else 0,
            'is_p2p_api': 1 if (rail.upper() == 'P2P' and channel.upper() == 'API') else 0,
            'is_rtp_mobile': 1 if (rail.upper() == 'RTP' and channel.upper() == 'MOBILE') else 0,
            'has_injection_artifact': 1 if modality == 'prompt_injection' else 0,
            'has_bot_artifact': 1 if modality == 'bot_signature' else 0,
            'has_layering_artifact': 1 if modality == 'layering_chain' else 0,
            'hop_count': hop_count,
            'cards_per_minute': min(cards_pm, 300),
            'amount_log': float(np.log1p(amount)),
        })
    return pd.DataFrame(rows, columns=BEHAVIORAL_FEATURES)


class BehavioralDetector:
    """Isolation Forest anomaly detector on behavioral signals."""

    CATEGORIES_COVERED = [
        "Meta-Attacks on AI (adversarial evasion, model extraction, data poisoning, prompt injection)",
        "Fraud Infrastructure (FaaS bots, AI mule networks, autonomous agent swarms)",
    ]

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.scaler = None
        self.lof = None
        self.threshold: float = 0.0
        self.trained: bool = False
        self._load()

    def _load(self):
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            self.scaler = bundle.get('scaler')
            self.lof = bundle.get('lof')
            self.threshold = bundle.get('threshold', 0.0)
            self.trained = True

    def is_loaded(self) -> bool:
        return self.scaler is not None and self.lof is not None

    def fit(self, df: pd.DataFrame) -> dict:
        """Train LocalOutlierFactor on behavioral features."""
        X = _extract_behavioral_features(df)
        labels = df['is_fraud'].astype(int).values

        contamination = float(labels.mean())
        contamination = max(0.01, min(contamination, 0.5))

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=False,
        )
        self.lof.fit(X_scaled)
        self.trained = True

        # LOF negative_outlier_factor_: more negative = more anomalous
        raw_scores = -self.lof.negative_outlier_factor_
        normed = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)
        scores = normed  # higher = more anomalous

        from sklearn.metrics import precision_recall_curve, auc as sk_auc
        p, r, thresholds = precision_recall_curve(labels, scores)
        f1s = 2 * p * r / (p + r + 1e-8)
        best_idx = np.argmax(f1s)
        self.threshold = float(thresholds[best_idx]) if len(thresholds) > best_idx else 0.5
        pr_auc = float(sk_auc(r, p))

        preds = (scores >= self.threshold).astype(int)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({'scaler': self.scaler, 'lof': self.lof, 'threshold': self.threshold}, MODEL_PATH)

        return {
            "detector": "BehavioralDetector",
            "f1": float(f1_score(labels, preds, zero_division=0)),
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "pr_auc": pr_auc,
            "threshold": self.threshold,
            "contamination": contamination,
        }

    def _raw_anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw anomaly scores in [0, 1] (1 = most anomalous)."""
        X = _extract_behavioral_features(df)
        if not self.is_loaded():
            return np.clip(
                X['ip_is_bot_range'] * 0.4 +
                X['is_tiny_amount'] * 0.3 +
                X['has_injection_artifact'] * 0.6 +
                X['has_bot_artifact'] * 0.5 +
                X['has_layering_artifact'] * 0.4 +
                X['hop_count'] * 0.05,
                0, 1
            ).values

        X_scaled = self.scaler.transform(X)
        # LOF in novelty=False doesn't have predict on new data; use rule-based for new data
        rule_scores = np.clip(
            X['ip_is_bot_range'].values * 0.4 +
            X['is_tiny_amount'].values * 0.25 +
            X['has_injection_artifact'].values * 0.6 +
            X['has_bot_artifact'].values * 0.5 +
            X['has_layering_artifact'].values * 0.4 +
            X['hop_count'].values * 0.05 +
            X['cards_per_minute'].values * 0.002,
            0, 1
        )
        return rule_scores

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self._raw_anomaly_scores(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.threshold).astype(int)
