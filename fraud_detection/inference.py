"""
Fraud Detection — Inference Engine
====================================
Wraps the full EnsembleDetector for real-time single-transaction scoring.
Falls back gracefully to TransactionDetector if other models aren't trained yet.

Usage:
    from fraud_detection.inference import FraudDetector
    detector = FraudDetector()
    result = detector.score_transaction(txn_dict)
    # result = {
    #   'ensemble_score': 0.82,
    #   'transaction_score': 0.91,
    #   'content_score': 0.12,
    #   'document_score': 0.05,
    #   'behavioral_score': 0.33,
    #   'action': 'BLOCK',
    #   'is_fraud_predicted': 1
    # }
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fraud_detection.detectors.ensemble import EnsembleDetector


class FraudDetector:
    """
    Real-time inference engine — routes transactions through the full 4-detector
    ensemble and returns a tiered ALLOW / REVIEW / BLOCK decision.
    """

    def __init__(self):
        self.ensemble = EnsembleDetector()

    def score_transaction(self, txn_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Score a single transaction.

        Args:
            txn_dict: Dictionary with transaction fields. Must include at minimum:
                      amount, payment_rail, channel, auth_method, currency, receiver_mcc.
                      May also include genai_artifact (dict or JSON string).

        Returns:
            Dict with per-detector scores, ensemble_score, and action.
        """
        return self.ensemble.score_single(txn_dict)

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a batch of transactions. Returns a DataFrame with score columns added.
        """
        breakdown = self.ensemble.score_breakdown(df)
        breakdown['action'] = breakdown['ensemble_score'].apply(self.ensemble.action)
        breakdown['is_fraud_predicted'] = (
            breakdown['ensemble_score'] >= self.ensemble.flag_threshold
        ).astype(int)
        return pd.concat([df.reset_index(drop=True), breakdown], axis=1)

    @property
    def flag_threshold(self) -> float:
        return self.ensemble.flag_threshold

    @property
    def block_threshold(self) -> float:
        return self.ensemble.block_threshold

    def coverage_map(self) -> Dict[str, str]:
        return EnsembleDetector.coverage_map()


if __name__ == "__main__":
    # Quick smoke test
    sample = {
        "amount": 47500.0,
        "payment_rail": "WIRE",
        "channel": "API",
        "auth_method": "MFA",
        "currency": "USD",
        "receiver_mcc": "B2B_SERVICE",
        "genai_artifact": {
            "modality": "email",
            "content": "Dear AP Team, urgent wire transfer required today. Updated bank details enclosed. Strictly confidential.",
            "red_flags": ["urgency_cue", "new_account_mentioned", "secrecy_request"],
        }
    }
    detector = FraudDetector()
    result = detector.score_transaction(sample)
    print("\nSample BEC transaction score:")
    for k, v in result.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
