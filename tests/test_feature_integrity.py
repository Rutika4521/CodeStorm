import unittest
import pandas as pd

from fraud_detection.train import engineer_features


class FeatureIntegrityTests(unittest.TestCase):
    def test_training_pipeline_pins_every_stochastic_component(self):
        from fraud_detection.train import build_pipeline

        pipeline = build_pipeline()
        target_encoder = (
            pipeline.named_steps["preprocessor"]
            .transformers[2][1]
            .named_steps["target_enc"]
        )
        classifier = pipeline.named_steps["classifier"]
        self.assertEqual(target_encoder.random_state, 42)
        self.assertEqual(classifier.random_state, 42)
        self.assertEqual(classifier.n_jobs, 1)

    def test_mixed_iso_precision_does_not_create_missing_time_proxy(self):
        raw = pd.DataFrame({
            "timestamp": ["2026-01-01T12:30:00", "2026-01-01T12:30:00.123456"],
            "amount": [10, 10], "auth_method": ["MFA", "MFA"],
            "payment_rail": ["ACH", "ACH"], "channel": ["API", "API"],
            "currency": ["USD", "USD"], "receiver_mcc": ["7399", "7399"],
        })
        features = engineer_features(raw)
        self.assertEqual(features["hour_of_day"].tolist(), [12, 12])
        self.assertEqual(features["hour_cos"].round(8).nunique(), 1)


if __name__ == "__main__":
    unittest.main()
