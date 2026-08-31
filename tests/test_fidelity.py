import unittest

import numpy as np
import pandas as pd

from fraud_sim.fidelity import (
    CANONICAL_COLUMNS,
    compare_transaction_data,
    dataset_fingerprint,
    distribution_distances,
    standardize_transactions,
)
from fraud_sim.public_reference import (
    BANKSIM_DISTANCE_GATES,
    build_external_fidelity_report,
    load_banksim_profile,
    load_public_reference,
)


def native_frame(offset=0.0, rows=240):
    index = np.arange(rows)
    return pd.DataFrame({
        "timestamp": pd.Timestamp("2026-01-05") + pd.to_timedelta(index * 3600, unit="s"),
        "amount": np.exp(np.linspace(1, 7, rows)) + offset,
        "payment_rail": np.where(index % 2, "ACH", "CARD_CNP"),
        "sender_id": [f"C{i % 30}" for i in index],
        "receiver_id": [f"M{i % 20}" for i in index],
        "sender_account": [f"A{i % 35}" for i in index],
        "receiver_account": [f"R{i % 20}" for i in index],
        "sender_device_fingerprint": [f"D{i % 40}" for i in index],
        "status": np.where(index % 25 == 0, "DECLINED", "APPROVED"),
        "is_fraud": index % 50 == 0,
        "fraud_campaign_id": [f"FC{i // 100}" if i % 50 == 0 else None for i in index],
    })


class FidelityPipelineTests(unittest.TestCase):
    def test_paysim_adapter_maps_only_supported_concepts(self):
        paysim = pd.DataFrame({
            "step": [1, 2, 3],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
            "amount": [10.0, 20.0, 30.0],
            "nameOrig": ["C1", "C1", "C2"],
            "nameDest": ["M1", "C3", "M2"],
            "isFraud": [0, 1, 0],
        })
        standardized = standardize_transactions(paysim, "paysim")
        self.assertEqual(list(standardized.columns), CANONICAL_COLUMNS)
        self.assertEqual(standardized["payment_rail"].tolist(), ["CARD_CNP", "RTP", "ATM"])
        self.assertEqual(standardized["is_fraud"].tolist(), [False, True, False])
        self.assertTrue(standardized["fraud_campaign_id"].isna().all())
        self.assertTrue(standardized["sender_device_fingerprint"].isna().all())

    def test_adapter_rejects_incomplete_schema(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            standardize_transactions(pd.DataFrame({"amount": [10]}), "paysim")

    def test_ulb_public_adapter_maps_only_disclosed_fields(self):
        source = pd.DataFrame({"Time": [0, 3600], "Amount": [12.5, 40.0], "Class": [0, 1]})
        standardized = standardize_transactions(source, "ulb_creditcard")
        self.assertEqual(standardized["timestamp"].dt.hour.tolist(), [0, 1])
        self.assertEqual(standardized["is_fraud"].tolist(), [False, True])
        self.assertTrue(standardized["payment_rail"].isna().all())

    def test_bundled_public_reference_is_complete_and_no_upload_is_required(self):
        reference = load_public_reference()
        self.assertEqual(len(reference), 284_807)
        self.assertEqual(int(pd.to_numeric(reference["Class"]).sum()), 492)
        report = build_external_fidelity_report(native_frame())
        self.assertEqual(report["comparison_type"], "multi_reference_external_fidelity")
        self.assertTrue({"amount_overall", "hour_of_day", "fraud_rate"}.issubset(
            report["available_dimensions"]
        ))
        self.assertNotIn("weekday", report["available_dimensions"])
        self.assertTrue(report["timestamp_parse_audit"]["passed"])
        self.assertEqual(report["comparison_cohort"]["simulated_card_rows"], 120)
        self.assertIn("distance_gates", report)
        self.assertIn("payment rail", " ".join(report["reference"]["limitations"]).lower())

    def test_banksim_is_a_no_upload_aggregate_structural_reference(self):
        profile = load_banksim_profile()
        self.assertEqual(profile["rows"], 594_643)
        self.assertEqual(profile["fraud_rows"], 7_200)
        self.assertEqual(
            profile["reference_type"], "external_synthetic_structural_reference"
        )
        report = build_external_fidelity_report(native_frame(rows=500))
        banksim = report["references"]["banksim"]
        self.assertEqual(
            set(banksim["available_dimensions"]), set(BANKSIM_DISTANCE_GATES)
        )
        for dimension, gate in banksim["distance_gates"].items():
            self.assertEqual(
                set(gate["checks"]),
                {"ks_statistic", "normalized_wasserstein_distance",
                 "jensen_shannon_divergence"},
                dimension,
            )
        self.assertNotIn("raw_rows", profile)

    def test_string_false_is_not_converted_to_true(self):
        frame = native_frame(rows=3)
        frame["is_fraud"] = ["False", "True", "0"]
        result = standardize_transactions(frame)
        self.assertEqual(result["is_fraud"].tolist(), [False, True, False])

    def test_mixed_iso_precision_has_complete_timestamp_coverage(self):
        frame = native_frame(rows=3)
        frame["timestamp"] = [
            "2026-01-01T12:30:00",
            "2026-01-01T12:30:00.123456",
            "2026-01-01 12:30:01+00:00",
        ]
        result = standardize_transactions(frame)
        self.assertEqual(int(result["timestamp"].notna().sum()), 3)
        self.assertEqual(result.attrs["timestamp_parse_audit"]["coverage"], 1.0)

    def test_fingerprint_is_row_order_independent_and_blocks_self_comparison(self):
        standardized = standardize_transactions(native_frame())
        reordered = standardized.sample(frac=1, random_state=12)
        self.assertEqual(dataset_fingerprint(standardized), dataset_fingerprint(reordered))
        with self.assertRaisesRegex(ValueError, "self-comparison"):
            compare_transaction_data(standardized, reordered)

    def test_all_requested_dimensions_and_three_distances_are_reported(self):
        simulated = standardize_transactions(native_frame())
        reference = standardize_transactions(native_frame(offset=15.0, rows=260))
        report = compare_transaction_data(simulated, reference)
        required = {
            "amount_overall", "hour_of_day", "weekday",
            "customer_transaction_frequency", "merchant_concentration", "fraud_rate",
            "campaign_duration_seconds", "customer_interarrival_seconds",
            "decline_or_reversal_rate", "account_reuse_frequency",
            "receiver_account_reuse_frequency", "device_reuse_frequency",
            "amount_by_rail:ACH", "amount_by_rail:CARD_CNP",
        }
        self.assertTrue(required.issubset(set(report["dimension"])))
        available = report[report["available"]]
        self.assertTrue(available["ks_statistic"].notna().all())
        self.assertTrue(available["wasserstein_distance"].notna().all())
        self.assertTrue(available["normalized_wasserstein_distance"].notna().all())
        self.assertTrue(available["jensen_shannon_divergence"].notna().all())

    def test_distribution_distances_detect_shift(self):
        equal = distribution_distances(np.arange(100), np.arange(100))
        shifted = distribution_distances(np.arange(100), np.arange(100) + 50)
        self.assertAlmostEqual(equal["ks_statistic"], 0.0)
        self.assertAlmostEqual(equal["wasserstein_distance"], 0.0)
        self.assertAlmostEqual(equal["normalized_wasserstein_distance"], 0.0)
        self.assertAlmostEqual(equal["jensen_shannon_divergence"], 0.0)
        self.assertGreater(shifted["ks_statistic"], 0.0)
        self.assertGreater(shifted["wasserstein_distance"], 0.0)
        self.assertGreater(shifted["normalized_wasserstein_distance"], 0.0)
        self.assertGreater(shifted["jensen_shannon_divergence"], 0.0)


if __name__ == "__main__":
    unittest.main()
