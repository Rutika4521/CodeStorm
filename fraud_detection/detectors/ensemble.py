"""
Ensemble Detector
=================
Routes each transaction to the appropriate specialist detector(s) and aggregates
their scores into a single ensemble_risk score using configurable weighted averaging.

Coverage map (all 10 threat categories):
  TransactionDetector: Categories 4, 5, 6
  ContentDetector:     Categories 2, 7, 8, 9 (text-bearing attacks)
  DocumentDetector:    Categories 1, 3
  BehavioralDetector:  Categories 9, 10

Aggregation: weighted average of per-detector scores.
  Default weights: {transaction: 0.40, content: 0.35, document: 0.15, behavioral: 0.10}
  Weights can be adjusted at inference time to tune precision/recall tradeoff.

Three-tier action:
  >= block_threshold  -> BLOCK
  >= flag_threshold   -> REVIEW
  < flag_threshold    -> ALLOW
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Optional, List, Tuple

from .transaction_detector import TransactionDetector
from .content_detector import ContentDetector
from .document_detector import DocumentDetector
from .behavioral_detector import BehavioralDetector

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ensemble_config.pkl"

COVERAGE_MAP = {
    "Identity Layer (1)": "DocumentDetector",
    "Social Engineering (2)": "ContentDetector",
    "Document Forgery (3)": "DocumentDetector",
    "Card-Present (4)": "TransactionDetector",
    "Card-Not-Present (5)": "TransactionDetector",
    "Real-Time Rails (6)": "TransactionDetector",
    "B2B Payments (7)": "ContentDetector + TransactionDetector",
    "Crypto (8)": "ContentDetector",
    "Meta-Attacks on AI (9)": "ContentDetector + BehavioralDetector",
    "Fraud Infrastructure (10)": "BehavioralDetector",
}

DEFAULT_WEIGHTS = {
    'transaction': 0.40,
    'content': 0.35,
    'document': 0.15,
    'behavioral': 0.10,
}

DEFAULT_FLAG_THRESHOLD = 0.45
DEFAULT_BLOCK_THRESHOLD = 0.75


class EnsembleDetector:
    """Multi-detector router and score aggregator covering all 10 threat categories."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        flag_threshold: float = DEFAULT_FLAG_THRESHOLD,
        block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
    ):
        self.transaction = TransactionDetector()
        self.content = ContentDetector()
        self.document = DocumentDetector()
        self.behavioral = BehavioralDetector()

        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.flag_threshold = flag_threshold
        self.block_threshold = block_threshold

        self._load_config()

    def _load_config(self):
        if MODEL_PATH.exists():
            config = joblib.load(MODEL_PATH)
            self.weights = config.get('weights', self.weights)
            self.flag_threshold = config.get('flag_threshold', self.flag_threshold)
            self.block_threshold = config.get('block_threshold', self.block_threshold)

    def save_config(self):
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'weights': self.weights,
            'flag_threshold': self.flag_threshold,
            'block_threshold': self.block_threshold,
        }, MODEL_PATH)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute ensemble fraud score for each row.
        Returns array of scores in [0, 1].
        """
        w = self.weights
        total_w = sum(w.values())

        scores_tx = self.transaction.score(df) * w.get('transaction', 0.40)
        scores_ct = self.content.score(df)     * w.get('content', 0.35)
        scores_dc = self.document.score(df)    * w.get('document', 0.15)
        scores_bh = self.behavioral.score(df)  * w.get('behavioral', 0.10)

        ensemble = (scores_tx + scores_ct + scores_dc + scores_bh) / total_w
        return np.clip(ensemble, 0, 1)

    def score_breakdown(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return per-detector scores and the ensemble score in a DataFrame."""
        return pd.DataFrame({
            'transaction_score': self.transaction.score(df),
            'content_score': self.content.score(df),
            'document_score': self.document.score(df),
            'behavioral_score': self.behavioral.score(df),
            'ensemble_score': self.score(df),
        })

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.flag_threshold).astype(int)

    def action(self, score: float) -> str:
        """Return tiered action for a single score."""
        if score >= self.block_threshold:
            return "BLOCK"
        elif score >= self.flag_threshold:
            return "REVIEW"
        return "ALLOW"

    def score_single(self, txn_dict: dict) -> dict:
        """Score a single transaction dict. Returns full breakdown + action."""
        df = pd.DataFrame([txn_dict])
        breakdown = self.score_breakdown(df).iloc[0].to_dict()
        ensemble = breakdown['ensemble_score']
        breakdown['action'] = self.action(ensemble)
        breakdown['is_fraud_predicted'] = int(ensemble >= self.flag_threshold)
        return breakdown

    @staticmethod
    def coverage_map() -> Dict[str, str]:
        return COVERAGE_MAP
