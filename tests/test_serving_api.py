import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import pandas as pd

from fraud_detection.api import app, lifespan
from fraud_detection.detectors.behavioral_detector import _history_features
from fraud_detection.detectors.content_detector import content_mask
from fraud_detection.detectors.document_detector import document_mask
from fraud_detection.feature_context import FeatureContext


SAMPLE = {
    "txn_id": "TX-1", "sender_id": "C-1", "sender_account": "A-1",
    "receiver_id": "M-1", "sender_device_fingerprint": "D-1",
    "sender_ip": "192.0.2.1",
    "amount": 250.0, "payment_rail": "CARD_CNP", "channel": "ONLINE",
    "auth_method": "PASSWORD", "currency": "USD", "receiver_mcc": "5411",
    "timestamp": "2026-10-15T14:30:00", "genai_artifact": {},
}


class ServingFeatureTests(unittest.TestCase):
    def test_artifact_and_behavioral_features_do_not_use_iterrows(self):
        frame = pd.DataFrame([
            {**SAMPLE, "sender_id": "a", "sender_account": "x",
             "receiver_id": "r", "sender_device_fingerprint": "d", "sender_ip": "i"},
            {**SAMPLE, "timestamp": "2026-10-15T14:30:30", "sender_id": "a",
             "sender_account": "x", "receiver_id": "r2",
             "sender_device_fingerprint": "d", "sender_ip": "i",
             "genai_artifact": {"modality": "email", "content": "urgent invoice"}},
        ])
        with patch.object(pd.DataFrame, "iterrows", side_effect=AssertionError("iterrows used")):
            context = FeatureContext.from_frame(frame)
            self.assertEqual(content_mask(frame, context).tolist(), [False, True])
            self.assertEqual(document_mask(frame, context).tolist(), [False, False])
            features = _history_features(frame)
        self.assertEqual(features.loc[1, "sender_velocity_1m"], 1)
        self.assertEqual(features.loc[1, "sender_receiver_diversity"], 1.0)


class ServingApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_authenticated_scoring_monitoring_feedback_and_async_review(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {
            "FRAUD_API_KEY": "test-key", "FRAUD_ADMIN_KEY": "admin-key",
            "FRAUD_AUDIT_LOG": str(Path(temporary) / "audit.jsonl"),
        }):
            async with lifespan(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    self.assertEqual((await client.get("/health")).status_code, 200)
                    self.assertEqual((await client.post("/v1/score", json=SAMPLE)).status_code, 401)
                    scored = await client.post(
                        "/v1/score", headers={"X-API-Key": "test-key"}, json=SAMPLE,
                    )
                    self.assertEqual(scored.status_code, 200)
                    decision = scored.json()
                    self.assertIn("model_version", decision)
                    self.assertIn("decision_reasons", decision)
                    self.assertEqual(decision["deep_inspection_status"], "NOT_REQUIRED")
                    self.assertTrue(decision["behavioral_state"]["committed"])

                    duplicate = await client.post(
                        "/v1/score", headers={"X-API-Key": "test-key"}, json=SAMPLE,
                    )
                    self.assertEqual(duplicate.status_code, 200)
                    self.assertTrue(duplicate.json()["behavioral_state"]["duplicate"])

                    artifact_request = {
                        **SAMPLE,
                        "txn_id": "TX-2",
                        "timestamp": "2026-10-15T14:31:00",
                        "genai_artifact": {"modality": "email", "content": "urgent wire"},
                    }
                    reviewed = await client.post(
                        "/v1/score", headers={"X-API-Key": "test-key"}, json=artifact_request,
                    )
                    self.assertEqual(reviewed.json()["action"], "REVIEW")
                    self.assertEqual(reviewed.json()["deep_inspection_status"], "PENDING")

                    feedback = await client.post(
                        "/v1/feedback", headers={"X-API-Key": "test-key"},
                        json={"decision_id": decision["decision_id"], "analyst_label": "LEGITIMATE"},
                    )
                    self.assertEqual(feedback.status_code, 200)
                    metrics = (await client.get(
                        "/v1/metrics", headers={"X-API-Key": "test-key"}
                    )).json()
                    self.assertEqual(metrics["requests"], 3)
                    self.assertIn("p95", metrics["latency_ms"])
                    self.assertIn("absolute_mean_shift", metrics["score_drift"])
                    self.assertEqual(metrics["analyst_feedback"]["total"], 1)

            audit_lines = (Path(temporary) / "audit.jsonl").read_text().splitlines()
            events = [json.loads(line) for line in audit_lines]
            self.assertTrue(any(event["event"] == "PAYMENT_DECISION" for event in events))
            self.assertTrue(all("input_sha256" in event for event in events
                                if event["event"] == "PAYMENT_DECISION"))

    async def test_out_of_order_entity_event_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {
            "FRAUD_API_KEY": "test-key", "FRAUD_ADMIN_KEY": "admin-key",
            "FRAUD_AUDIT_LOG": str(Path(temporary) / "audit.jsonl"),
        }):
            async with lifespan(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    first = await client.post(
                        "/v1/score", headers={"X-API-Key": "test-key"}, json=SAMPLE,
                    )
                    self.assertEqual(first.status_code, 200)
                    older = {**SAMPLE, "txn_id": "TX-older", "timestamp": "2026-10-15T14:29:00"}
                    rejected = await client.post(
                        "/v1/score", headers={"X-API-Key": "test-key"}, json=older,
                    )
                    self.assertEqual(rejected.status_code, 409)


if __name__ == "__main__":
    unittest.main()
