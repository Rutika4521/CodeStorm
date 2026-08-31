"""
Transaction Detector
====================
Wraps the existing XGBoost pipeline trained on structured transaction features.
Covers threat categories: Card-Present (4), Card-Not-Present (5), Real-Time Rails (6).

This is the primary detector for volume-based, rail-based, and velocity-based fraud.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Any, Optional
from fraud_detection.run_registry import active_model_dir

MODEL_PATH = active_model_dir() / "transaction_model.pkl"
# Fallback to legacy name if new model doesn't exist yet
LEGACY_PATH = active_model_dir() / "fraud_model.pkl"

NUMERIC_FEATURES = ['amount', 'hour_of_day', 'day_of_week', 'log_amount']
CATEGORICAL_FEATURES = ['payment_rail', 'channel', 'auth_method', 'currency']
TARGET_ENCODED_FEATURES = ['receiver_mcc']

CHEAT_COLS = ['fraud_type', 'fraud_family', 'fraud_stage', 'fraud_campaign_id', 'metadata', 'genai_artifact']
ID_COLS = [
    'txn_id', 'sender_id', 'sender_name', 'sender_account',
    'sender_device_fingerprint', 'sender_ip', 'sender_geo',
    'receiver_id', 'receiver_name', 'receiver_account',
]


class TransactionDetector:
    """XGBoost-based structured transaction fraud detector."""

    CATEGORIES_COVERED = [
        "Card-Present (NFC Ghost Tap, QR Quishing)",
        "Card-Not-Present (Card Testing, Fake Storefronts, Friendly Fraud)",
        "Real-Time Rails (APP Scams, AI Mule Layering, CoP Defeat)",
    ]

    def __init__(self):
        self.pipeline = None
        self.threshold = 0.5
        self._load()

    def _load(self):
        model_dir = active_model_dir()
        model_path = model_dir / "transaction_model.pkl"
        legacy_path = model_dir / "fraud_model.pkl"
        path = model_path if model_path.exists() else legacy_path
        if path.exists():
            bundle = joblib.load(path)
            if isinstance(bundle, dict):
                self.pipeline = bundle.get("pipeline")
                self.threshold = bundle.get("threshold", 0.5)
            else:
                self.pipeline = bundle
        else:
            self.pipeline = None

    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        # Keep inference exactly aligned with fraud_detection.train.  The previous
        # local implementation omitted engineered columns such as is_night_txn and
        # amount_bucket, causing the pipeline to throw and score every row as zero.
        from fraud_detection.train import engineer_features
        return engineer_features(df)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Return fraud probability scores for each row."""
        if not self.is_loaded():
            return np.zeros(len(df))
        X = self._engineer(df)
        try:
            return self.pipeline.predict_proba(X)[:, 1]
        except Exception as exc:
            # Do not hide schema/model errors: a zero score makes the whole ensemble
            # look healthy while disabling its primary detector.  Preserve the API
            # shape but expose the reason to callers through a warning.
            import warnings
            warnings.warn(f"Transaction detector scoring failed: {exc}", RuntimeWarning)
            return np.zeros(len(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.threshold).astype(int)
