import inspect
import unittest
import pandas as pd

from fraud_detection import robustness_evaluation


class RobustnessEvaluationTests(unittest.TestCase):
    def test_manual_fraud_generator_has_no_vector_or_agent_dependency(self):
        source = inspect.getsource(robustness_evaluation._manual_fraud)
        for forbidden in (
            "VectorSpec", "execute_vector_campaign", "ScenarioRunner",
            "THREAT_VECTOR_TO_AGENT",
        ):
            self.assertNotIn(forbidden, source)
        rows = robustness_evaluation._manual_fraud(
            9, campaigns_per_scenario=2, rows_per_campaign=3
        )
        self.assertEqual(len(rows), len(robustness_evaluation.MANUAL_SCENARIOS) * 6)
        self.assertEqual(len({row.fraud_type for row in rows}), 5)
        self.assertTrue(all(row.fraud_campaign_id for row in rows))
        self.assertTrue(all(row.metadata["origin"] == "hand_authored_v2_holdout"
                            for row in rows))

    def test_five_seed_holdout_is_predeclared(self):
        defaults = inspect.signature(
            robustness_evaluation.evaluate_manual_holdouts
        ).parameters["seeds"].default
        self.assertEqual(len(defaults), 5)
        self.assertEqual(len(set(defaults)), 5)

    def test_generator_version_shift_changes_mechanics_not_labels(self):
        frame = pd.DataFrame({
            "timestamp": ["2026-01-01", "2026-01-02"],
            "txn_id": ["L1", "F1"], "is_fraud": [0, 1],
            "amount": [50.0, 9000.0], "payment_rail": ["CARD_CNP", "WIRE"],
            "auth_method": ["MFA", "NONE"], "receiver_mcc": ["5411", "6012"],
            "receiver_id": ["M1", "BAD"], "receiver_account": ["M1", "BAD"],
            "fraud_campaign_id": [None, "FC1"], "sender_id": ["S1", "S2"],
            "sender_account": ["A1", "A2"],
            "sender_device_fingerprint": ["D1", "D2"], "sender_ip": ["I1", "I2"],
        })
        shifted = robustness_evaluation._apply_generator_v3_shift(frame, 9)
        fraud = shifted.loc[shifted["is_fraud"].eq(1)].iloc[0]
        self.assertEqual(shifted["is_fraud"].tolist(), [0, 1])
        self.assertNotEqual(fraud["payment_rail"], "WIRE")
        self.assertEqual(fraud["sender_id"], "V3-S-FC1")


if __name__ == "__main__":
    unittest.main()
