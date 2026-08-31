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
import json
import os

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fraud_detection.detectors.ensemble import EnsembleDetector
from fraud_detection.behavioral_state import (
    BehavioralStateStore, InMemoryBehavioralStateStore,
)


class FraudDetector:
    """
    Real-time inference engine — routes transactions through the full 4-detector
    ensemble and returns a tiered ALLOW / REVIEW / BLOCK decision.
    """

    def __init__(self, model_version: str | None = None,
                 behavioral_state: BehavioralStateStore | None = None):
        self.ensemble = EnsembleDetector()
        self.behavioral_state = behavioral_state or InMemoryBehavioralStateStore()
        model_dir = Path(os.environ.get("FRAUD_MODEL_DIR", ""))
        self.model_version = model_version or (
            model_dir.parent.name if model_dir.name == "models" else "unversioned"
        )

    def score_transaction(
        self, txn_dict: Dict[str, Any], *, include_deep: bool = True,
        update_behavioral_state: bool = True,
    ) -> Dict[str, Any]:
        """
        Score a single transaction.

        Args:
            txn_dict: Dictionary with transaction fields. Must include at minimum:
                      amount, payment_rail, channel, auth_method, currency, receiver_mcc.
                      May also include genai_artifact (dict or JSON string).

        Returns:
            Dict with per-detector scores, ensemble_score, and action.
        """
        artifact_value = txn_dict.get("genai_artifact")
        has_artifact = bool(artifact_value) and artifact_value not in ("{}", "null")
        effective_include_deep = bool(include_deep and has_artifact)
        state = self.behavioral_state.features_for(
            txn_dict, update=update_behavioral_state
        )
        result = self.ensemble.score_single(
            txn_dict, include_deep=effective_include_deep,
            behavioral_features=state.features,
        )
        result["behavioral_state"] = {
            "transaction_key": state.transaction_key,
            "duplicate": state.duplicate,
            "committed": state.committed,
            "mode": type(self.behavioral_state).__name__,
        }
        result["model_version"] = self.model_version
        result["decision_reasons"] = self._decision_reasons(txn_dict, result)
        return result

    def _decision_reasons(self, txn: Dict[str, Any], scores: Dict[str, Any]) -> list[dict]:
        """Return stable, live-signal explanations without exposing simulation labels."""
        reasons = []
        detector_labels = {
            "transaction": "structured payment pattern",
            "behavioral": "transaction-history anomaly",
            "content": "message-content risk",
            "document": "document-integrity risk",
        }
        for detector in sorted(detector_labels, key=lambda name: scores.get(f"{name}_score", 0), reverse=True):
            value = float(scores.get(f"{detector}_score", 0))
            if value >= 0.5:
                reasons.append({
                    "code": f"HIGH_{detector.upper()}_RISK",
                    "detail": detector_labels[detector],
                    "score": round(value, 6),
                })
        if str(txn.get("auth_method", "")).upper() in {"NONE", "PASSWORD"}:
            reasons.append({"code": "WEAK_AUTHENTICATION", "detail": "weak or missing authentication"})
        try:
            artifact = txn.get("genai_artifact", {})
            if isinstance(artifact, str):
                artifact = json.loads(artifact) if artifact.strip() else {}
            modality = artifact.get("modality") if isinstance(artifact, dict) else None
            if modality:
                reasons.append({"code": "ARTIFACT_PRESENT", "detail": f"{modality} inspection available"})
        except (TypeError, ValueError, json.JSONDecodeError):
            reasons.append({"code": "MALFORMED_ARTIFACT", "detail": "artifact could not be parsed"})
        return reasons[:5] or [{"code": "LOW_RISK", "detail": "no material risk signal exceeded its threshold"}]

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

    def score_stream(self, df: pd.DataFrame) -> pd.DataFrame:
        """Offline replay of the production one-event-at-a-time scoring contract."""
        breakdown = self.ensemble.score_stream(df)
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
        "txn_id": "sample-bec-1", "sender_id": "sample-customer",
        "sender_account": "sample-account", "receiver_id": "sample-vendor",
        "sender_device_fingerprint": "sample-device", "sender_ip": "192.0.2.30",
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
