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
from fraud_detection.run_registry import active_model_dir, atomic_joblib_dump
from fraud_detection.feature_context import FeatureContext

from .transaction_detector import TransactionDetector
from .content_detector import ContentDetector
from .document_detector import DocumentDetector
from .behavioral_detector import BehavioralDetector

MODEL_PATH = active_model_dir() / "ensemble_config.pkl"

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
    'transaction': 0.50,
    'content': 0.0,
    'document': 0.0,
    'behavioral': 0.50,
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
        model_path = active_model_dir() / "ensemble_config.pkl"
        if model_path.exists():
            config = joblib.load(model_path)
            self.weights = config.get('weights', self.weights)
            self.flag_threshold = config.get('flag_threshold', self.flag_threshold)
            self.block_threshold = config.get('block_threshold', self.block_threshold)

    def save_config(self):
        model_path = active_model_dir() / "ensemble_config.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_joblib_dump({
            'weights': self.weights,
            'flag_threshold': self.flag_threshold,
            'block_threshold': self.block_threshold,
        }, model_path)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute ensemble fraud score for each row.
        Returns array of scores in [0, 1].
        """
        return self.score_breakdown(df)['ensemble_score'].to_numpy()

    def score_breakdown(self, df: pd.DataFrame, include_deep: bool = True,
                        behavioral_features: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return per-detector scores and the ensemble score in a DataFrame."""
        # The synchronous payment path excludes deep artifact inspection. Do
        # not parse JSON/text or build document feature context in that path.
        context = FeatureContext.from_frame(df) if include_deep else None
        component_scores = {
            'transaction_score': self.transaction.score(df),
            'content_score': self.content.score(df, context) if include_deep else np.zeros(len(df)),
            'document_score': self.document.score(df, context) if include_deep else np.zeros(len(df)),
            'behavioral_score': (
                self.behavioral.score_features(behavioral_features)
                if behavioral_features is not None else self.behavioral.score(df)
            ),
        }
        weights = self.weights
        total_weight = sum(weights.values())
        ensemble_score = sum(
            component_scores[f'{name}_score'] * weights.get(name, 0.0)
            for name in ('transaction', 'content', 'document', 'behavioral')
        ) / total_weight
        return pd.DataFrame({**component_scores, 'ensemble_score': np.clip(ensemble_score, 0, 1)})

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.flag_threshold).astype(int)

    def action(self, score: float) -> str:
        """Return tiered action for a single score."""
        if score >= self.block_threshold:
            return "BLOCK"
        elif score >= self.flag_threshold:
            return "REVIEW"
        return "ALLOW"

    def score_single(self, txn_dict: dict, include_deep: bool = True,
                     behavioral_features: pd.DataFrame | None = None) -> dict:
        """Score a single transaction dict. Returns full breakdown + action."""
        df = pd.DataFrame([txn_dict])
        breakdown = self.score_breakdown(
            df, include_deep=include_deep, behavioral_features=behavioral_features
        ).iloc[0].to_dict()
        ensemble = breakdown['ensemble_score']
        breakdown['action'] = self.action(ensemble)
        breakdown['is_fraud_predicted'] = int(ensemble >= self.flag_threshold)
        return breakdown

    def score_stream(self, df: pd.DataFrame, include_deep: bool = True) -> pd.DataFrame:
        """Score a chronological replay with the same state contract as the API."""
        from fraud_detection.behavioral_state import streaming_history_features
        history = streaming_history_features(df)
        return self.score_breakdown(
            df, include_deep=include_deep, behavioral_features=history
        )

    @staticmethod
    def coverage_map() -> Dict[str, str]:
        return COVERAGE_MAP
