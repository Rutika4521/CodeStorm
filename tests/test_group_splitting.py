import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fraud_detection.closed_loop import carve_frozen_holdout
from fraud_detection.splitting import (
    build_evaluation_groups,
    group_train_calibration_test_indices,
    group_train_test_indices,
    make_stratified_group_kfold,
    split_overlap_audit,
)
from fraud_detection.evaluation import bootstrap_metric_confidence_intervals
from fraud_detection.evaluation import per_vector_recall_report


def sample_transactions() -> pd.DataFrame:
    rows = []
    for sender in range(100):
        for txn in range(3):
            rows.append({
                "txn_id": f"L-{sender}-{txn}",
                "sender_id": f"CUSTOMER-{sender}",
                "is_fraud": 0,
                "fraud_campaign_id": "",
            })
    for campaign in range(30):
        for txn in range(4):
            rows.append({
                "txn_id": f"F-{campaign}-{txn}",
                "sender_id": f"VICTIM-{campaign}-{txn % 2}",
                "is_fraud": 1,
                "fraud_campaign_id": f"CAMPAIGN-{campaign}",
            })
    return pd.DataFrame(rows)


class GroupSplittingTests(unittest.TestCase):
    def test_group_shuffle_has_zero_campaign_and_customer_overlap(self):
        df = sample_transactions()
        train_idx, test_idx, audit = group_train_test_indices(
            df, test_size=0.20, seed=42
        )
        self.assertTrue(audit["zero_group_leakage"])
        self.assertTrue(audit["zero_campaign_leakage"])
        self.assertEqual(audit["group_overlap_count"], 0)
        self.assertEqual(audit["fraud_campaign_overlap_count"], 0)

        groups = build_evaluation_groups(df)
        self.assertTrue(set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx]))

    def test_stratified_group_kfold_has_zero_overlap_in_every_fold(self):
        df = sample_transactions()
        labels = df["is_fraud"]
        groups = build_evaluation_groups(df)
        splitter = make_stratified_group_kfold(n_splits=5, seed=42)
        for train_idx, test_idx in splitter.split(df, labels, groups):
            audit = split_overlap_audit(df, train_idx, test_idx)
            self.assertTrue(audit["zero_group_leakage"])
            self.assertTrue(audit["zero_campaign_leakage"])
            self.assertGreater(labels.iloc[train_idx].nunique(), 1)
            self.assertGreater(labels.iloc[test_idx].nunique(), 1)

    def test_three_way_split_keeps_final_test_out_of_selection(self):
        df = sample_transactions()
        train_idx, calibration_idx, test_idx, audit = (
            group_train_calibration_test_indices(df, seed=42)
        )
        groups = build_evaluation_groups(df)
        train_groups = set(groups.iloc[train_idx])
        calibration_groups = set(groups.iloc[calibration_idx])
        test_groups = set(groups.iloc[test_idx])
        self.assertTrue(train_groups.isdisjoint(calibration_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(calibration_groups.isdisjoint(test_groups))
        self.assertTrue(audit["zero_group_leakage"])
        self.assertTrue(audit["zero_campaign_leakage"])
        self.assertTrue(audit["final_test_untouched_during_selection"])

    def test_vector_stratified_split_covers_every_vector_with_sample_floor(self):
        rows = []
        for sender in range(300):
            rows.append({
                "sender_id": f"LEGIT-{sender}", "is_fraud": 0,
                "fraud_campaign_id": "", "fraud_type": "",
            })
        vectors = [f"VECTOR-{index}" for index in range(4)]
        for vector in vectors:
            for campaign in range(18):
                for transaction in range(6):
                    rows.append({
                        "sender_id": f"VICTIM-{vector}-{campaign}-{transaction}",
                        "is_fraud": 1,
                        "fraud_campaign_id": f"CAMPAIGN-{vector}-{campaign}",
                        "fraud_type": vector,
                    })
        df = pd.DataFrame(rows)
        train_idx, calibration_idx, test_idx, audit = (
            group_train_calibration_test_indices(
                df,
                seed=91,
                minimum_test_rows_per_vector=18,
                required_vector_count=4,
            )
        )
        coverage = audit["vector_coverage"]
        self.assertTrue(coverage["all_vectors_in_every_split"])
        self.assertTrue(coverage["minimum_test_rows_passed"])
        self.assertEqual(coverage["minimum_test_rows_per_vector_observed"], 24)
        self.assertEqual(set(coverage["counts"]["train"]), set(vectors))
        self.assertEqual(set(coverage["counts"]["calibration"]), set(vectors))
        self.assertEqual(set(coverage["counts"]["test"]), set(vectors))
        self.assertEqual(
            len(train_idx) + len(calibration_idx) + len(test_idx), len(df)
        )

    def test_per_vector_report_includes_macro_worst_and_campaign_intervals(self):
        labels = [0, 0, 1, 1, 1, 1]
        scores = [.1, .2, .9, .8, .7, .1]
        vectors = ["", "", "A", "A", "B", "B"]
        groups = ["L1", "L2", "A1", "A2", "B1", "B2"]
        report = per_vector_recall_report(
            labels, scores, .5, vectors, groups, ["A", "B"],
            n_bootstrap=50, seed=42,
        )
        self.assertEqual(report["observed_vector_count"], 2)
        self.assertAlmostEqual(report["micro_recall"], .75)
        self.assertAlmostEqual(report["macro_recall"], .75)
        self.assertEqual(report["worst_vector"], "B")
        self.assertAlmostEqual(report["worst_vector_recall"], .5)
        self.assertEqual(
            report["per_vector"]["B"]["confidence_interval_95"]["method"],
            "fraud-campaign bootstrap",
        )

    def test_vector_split_enforces_independent_campaign_floors(self):
        rows = [
            {"sender_id": f"L-{index}", "is_fraud": 0,
             "fraud_campaign_id": "", "fraud_type": ""}
            for index in range(500)
        ]
        for vector in ("A", "B"):
            for campaign in range(45):
                for transaction in range(6):
                    rows.append({
                        "sender_id": f"F-{vector}-{campaign}-{transaction}",
                        "is_fraud": 1, "fraud_type": vector,
                        "fraud_campaign_id": f"C-{vector}-{campaign}",
                    })
        _, _, _, audit = group_train_calibration_test_indices(
            pd.DataFrame(rows), seed=17, minimum_test_rows_per_vector=50,
            minimum_campaigns_per_vector=(20, 10, 10), required_vector_count=2,
        )
        coverage = audit["vector_coverage"]
        self.assertTrue(coverage["minimum_campaigns_passed"])
        self.assertGreaterEqual(
            coverage["minimum_campaigns_per_vector_observed"]["train"], 20
        )
        self.assertGreaterEqual(
            coverage["minimum_campaigns_per_vector_observed"]["calibration"], 10
        )
        self.assertGreaterEqual(
            coverage["minimum_campaigns_per_vector_observed"]["test"], 10
        )
        self.assertGreaterEqual(coverage["minimum_test_rows_per_vector_observed"], 50)

    def test_group_bootstrap_returns_valid_95_percent_intervals(self):
        df = sample_transactions()
        labels = df["is_fraud"].to_numpy()
        probabilities = labels * 0.7 + 0.15
        intervals = bootstrap_metric_confidence_intervals(
            labels,
            probabilities,
            threshold=0.5,
            groups=build_evaluation_groups(df),
            n_bootstrap=50,
            seed=42,
        )
        for metric in ("f1", "precision", "recall", "pr_auc", "roc_auc", "fpr"):
            self.assertLessEqual(intervals[metric]["lower"], intervals[metric]["point"])
            self.assertLessEqual(intervals[metric]["point"], intervals[metric]["upper"])
            self.assertEqual(intervals[metric]["confidence"], 0.95)

    def test_closed_loop_holdout_uses_same_leakage_safe_split(self):
        df = sample_transactions()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            train = root / "train.csv"
            holdout = root / "holdout.csv"
            df.to_csv(source, index=False)
            n_train, n_holdout, audit = carve_frozen_holdout(
                source, holdout, train, seed=42
            )

            self.assertEqual(n_train + n_holdout, len(df))
            self.assertTrue(audit["zero_group_leakage"])
            self.assertTrue(audit["zero_campaign_leakage"])
            train_campaigns = set(
                pd.read_csv(train)["fraud_campaign_id"].dropna().astype(str)
            )
            holdout_campaigns = set(
                pd.read_csv(holdout)["fraud_campaign_id"].dropna().astype(str)
            )
            self.assertTrue(train_campaigns.isdisjoint(holdout_campaigns))


if __name__ == "__main__":
    unittest.main()
