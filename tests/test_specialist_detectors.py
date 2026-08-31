import datetime as dt
import inspect
import unittest

import pandas as pd
import numpy as np

from fraud_detection.detectors.behavioral_detector import (
    BEHAVIORAL_FEATURES, BehavioralDetector, _history_features,
)
from fraud_detection.detectors.content_detector import ContentDetector
from fraud_detection.detectors.document_detector import DocumentDetector, FEATURES
from fraud_sim.content.specialist_corpus import (
    build_manual_specialist_audit, build_specialist_corpus, modality_counts,
)
from fraud_detection.ensemble_train import select_constrained_threshold
from fraud_detection.behavioral_state import (
    InMemoryBehavioralStateStore, OutOfOrderTransactionError,
    streaming_history_features,
)


CONTENT = {"email", "sms", "voice_transcript", "prompt_injection", "investment_chat"}
DOCUMENT = {"invoice", "check", "identity"}


class SpecialistDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = build_specialist_corpus(60)

    def _sets(self, modalities):
        return {name: frame[frame.artifact_modality.isin(modalities)].reset_index(drop=True)
                for name, frame in self.corpus.items()}

    def test_corpus_has_balanced_disjoint_modality_partitions_and_hard_negatives(self):
        corpus = build_specialist_corpus(1000)
        expected = {"train": 650, "calibration": 150, "test": 200}
        for split, per_class in expected.items():
            counts = modality_counts(corpus[split])
            self.assertEqual(set(counts), CONTENT | DOCUMENT)
            for values in counts.values():
                self.assertEqual(values, {"positive": per_class, "negative": per_class})
        self.assertTrue(set(corpus["train"].sender_id).isdisjoint(corpus["test"].sender_id))

    def test_content_metrics_are_content_only_and_have_confusion_matrices(self):
        data = self._sets(CONTENT)
        metrics = ContentDetector().fit(data["train"], data["calibration"], data["test"])
        self.assertEqual(metrics["evaluation_scope"], "content-bearing artifacts only")
        self.assertEqual(metrics["n_samples"], len(data["test"]))
        self.assertEqual(set(metrics["per_modality"]), CONTENT)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["n_samples"])
        self.assertLessEqual(metrics["fpr"], .05)

    def test_document_features_are_raw_measurements_not_generator_flags(self):
        source = inspect.getsource(DocumentDetector)
        for forbidden in ("ai_generated_document", "ai_generated_check", "red_flags", "anomalies"):
            self.assertNotIn(forbidden, source)
        self.assertIn("routing_checksum_invalid", FEATURES)
        data = self._sets(DOCUMENT)
        metrics = DocumentDetector().fit(data["train"], data["calibration"], data["test"])
        self.assertEqual(metrics["evaluation_scope"], "document-bearing artifacts only")
        self.assertEqual(set(metrics["per_modality"]), DOCUMENT)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["n_samples"])
        self.assertLess(metrics["f1"], 1.0)

    def test_locked_specialists_report_manual_audit_workload_by_modality(self):
        audit = build_manual_specialist_audit()
        content_data = self._sets(CONTENT)
        document_data = self._sets(DOCUMENT)
        content = ContentDetector()
        content.fit(content_data["train"], content_data["calibration"], content_data["test"])
        content_audit = content.evaluate_artifact_audit(audit)
        document = DocumentDetector()
        document.fit(document_data["train"], document_data["calibration"], document_data["test"])
        document_audit = document.evaluate_artifact_audit(audit)
        self.assertTrue(content_audit["threshold_locked_before_audit"])
        self.assertTrue(document_audit["threshold_locked_before_audit"])
        self.assertEqual(set(content_audit["per_modality"]), CONTENT)
        self.assertEqual(set(document_audit["per_modality"]), DOCUMENT)
        self.assertIn("expected_total_reviews_per_10k",
                      content_audit["review_workload_per_10000"])

    @staticmethod
    def _behavior_frame(n_legit, n_fraud=0, start=0):
        rows = []
        base = dt.datetime(2026, 1, 1)
        for i in range(n_legit):
            rows.append({
                "timestamp": base + dt.timedelta(minutes=start + i * 5),
                "sender_id": f"C{i % 20}", "sender_account": f"A{i % 20}",
                "sender_device_fingerprint": f"D{i % 20}", "sender_ip": f"10.0.0.{i % 20}",
                "receiver_id": f"M{i % 30}", "amount": 40 + i % 50,
                "auth_method": "MFA", "is_fraud": 0, "fraud_type": "",
            })
        burst_start = base + dt.timedelta(minutes=start + n_legit * 5 + 1)
        for i in range(n_fraud):
            rows.append({
                "timestamp": burst_start + dt.timedelta(seconds=i * 2),
                "sender_id": "BOT_ACCOUNT", "sender_account": "BOT_ACCOUNT",
                "sender_device_fingerprint": "SHARED_DEVICE", "sender_ip": "198.51.100.9",
                "receiver_id": f"CASHOUT_{i % 3}", "amount": .5,
                "auth_method": "NONE", "is_fraud": 1, "fraud_type": "AI_CARD_TESTING_BINS",
            })
        return pd.DataFrame(rows)

    def test_behavioral_detector_uses_deployable_supervised_history_features(self):
        train = self._behavior_frame(300, 60)
        calibration = self._behavior_frame(120, 20, 1000)
        test = self._behavior_frame(120, 20, 2000)
        metrics = BehavioralDetector().fit(train, calibration, test)
        self.assertIsNotNone(BehavioralDetector().model)
        self.assertEqual(
            metrics["estimator"],
            "HistGradientBoostingClassifier(history-derived behavioral scoring)",
        )
        self.assertGreater(metrics["n_train_positive_samples"], 0)
        self.assertEqual(set(_history_features(test).columns), set(BEHAVIORAL_FEATURES))
        source = inspect.getsource(_history_features)
        for forbidden in ("genai_artifact", "bot_signature", "layering_chain", "x.x", "MULE"):
            self.assertNotIn(forbidden, source)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["n_samples"])

    def test_streaming_history_has_exact_batch_feature_parity(self):
        frame = self._behavior_frame(180, 35)
        frame["txn_id"] = [f"TX-{index}" for index in range(len(frame))]
        batch = _history_features(frame)
        streaming = streaming_history_features(frame)
        pd.testing.assert_frame_equal(
            streaming[list(BEHAVIORAL_FEATURES)],
            batch[list(BEHAVIORAL_FEATURES)],
            check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12,
        )

    def test_online_state_is_idempotent_and_rejects_out_of_order_events(self):
        store = InMemoryBehavioralStateStore()
        first = {
            "txn_id": "TX-1", "timestamp": "2026-01-01T00:01:00",
            "sender_id": "C1", "sender_account": "A1", "receiver_id": "M1",
            "sender_device_fingerprint": "D1", "sender_ip": "192.0.2.1",
            "amount": 20, "payment_rail": "CARD_CP", "channel": "POS",
            "auth_method": "MFA",
        }
        committed = store.features_for(first)
        duplicate = store.features_for(first)
        self.assertTrue(committed.committed)
        self.assertTrue(duplicate.duplicate)
        pd.testing.assert_frame_equal(committed.features, duplicate.features)
        with self.assertRaises(OutOfOrderTransactionError):
            store.features_for({**first, "txn_id": "TX-0",
                                "timestamp": "2026-01-01T00:00:00"})

    def test_ensemble_threshold_respects_calibration_payment_constraints(self):
        labels = np.array([0] * 1000 + [1] * 50)
        scores = np.r_[np.linspace(0, .7, 1000), np.linspace(.65, 1, 50)]
        threshold, metrics = select_constrained_threshold(
            labels, scores, max_fpr=.001, min_precision=.8)
        self.assertLessEqual(metrics["fpr"], .001)
        self.assertGreaterEqual(metrics["precision"], .8)
        self.assertGreater(threshold, .7)


if __name__ == "__main__":
    unittest.main()
