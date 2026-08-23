"""
Fraud Detection — Real-Time Inference
Loads the trained model pipeline and scores individual transactions.
"""
import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "fraud_model.pkl"


class FraudDetector:
    """Loads a trained pipeline and scores payment transactions in real time."""

    def __init__(self, model_path: Path = MODEL_PATH):
        artifact = joblib.load(model_path)
        self.pipeline = artifact['pipeline']
        self.threshold = artifact.get('threshold', 0.5)

    def preprocess(self, txn: dict) -> pd.DataFrame:
        df = pd.DataFrame([txn])
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df['hour_of_day'] = df['timestamp'].dt.hour.fillna(12).astype(int)
            df['day_of_week'] = df['timestamp'].dt.dayofweek.fillna(3).astype(int)
        else:
            df['hour_of_day'] = 12
            df['day_of_week'] = 3
        df['amount'] = pd.to_numeric(df.get('amount', 0), errors='coerce').fillna(0)
        df['log_amount'] = np.log1p(df['amount'])
        return df

    def predict(self, txn: dict) -> dict:
        df = self.preprocess(txn)
        proba = float(self.pipeline.predict_proba(df)[0][1])
        flagged = proba >= self.threshold

        if proba >= 0.8:
            action = "BLOCK"
        elif proba >= self.threshold:
            action = "REVIEW"
        else:
            action = "ALLOW"

        return {
            "transaction_id": txn.get("txn_id", "unknown"),
            "risk_score": round(proba, 4),
            "threshold": self.threshold,
            "flagged": bool(flagged),
            "action": action,
        }


if __name__ == "__main__":
    detector = FraudDetector()

    legit_txn = {
        "txn_id": "T-LEGIT-001",
        "timestamp": "2026-10-15T14:30:00",
        "receiver_mcc": "5411",
        "amount": 45.50,
        "payment_rail": "CARD_CP",
        "channel": "MOBILE",
        "auth_method": "BIOMETRIC",
        "currency": "USD",
    }

    suspicious_txn = {
        "txn_id": "T-SUS-001",
        "timestamp": "2026-10-16T03:15:00",
        "receiver_mcc": "B2B",
        "amount": 250000.00,
        "payment_rail": "WIRE",
        "channel": "API",
        "auth_method": "PASSWORD",
        "currency": "USD",
    }

    print("─── Legitimate Transaction ───")
    print(json.dumps(detector.predict(legit_txn), indent=2))

    print("\n─── Suspicious Transaction ───")
    print(json.dumps(detector.predict(suspicious_txn), indent=2))
