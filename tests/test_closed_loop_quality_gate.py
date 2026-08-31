import unittest

import numpy as np

from fraud_detection.closed_loop import (
    FINAL_AUDIT_POLICY, _challenge_noninferiority, classify_final_audit,
    paired_group_bootstrap_metric_deltas,
)


def metrics(**overrides):
    base = {
        "f1": 0.74,
        "precision": 0.95,
        "recall": 0.61,
        "pr_auc": 0.78,
        "roc_auc": 0.94,
        "fpr": 0.0014,
        "true_negatives": 14_250,
        "false_positives": 20,
    }
    base.update(overrides)
    return base


class ClosedLoopChallengeGateTests(unittest.TestCase):
    def test_small_count_noise_is_noninferior_when_detection_improves(self):
        baseline = metrics()
        candidate = metrics(
            f1=0.758,
            precision=0.947,
            recall=0.634,
            pr_auc=0.809,
            roc_auc=0.972,
            fpr=22 / 14_270,
            true_negatives=14_248,
            false_positives=22,
        )
        gate = _challenge_noninferiority(candidate, baseline)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["observed_false_positive_delta"], 2)
        self.assertEqual(gate["maximum_extra_false_positives"], 3)

    def test_material_precision_regression_is_rejected(self):
        gate = _challenge_noninferiority(
            metrics(precision=0.90, f1=0.76, recall=0.64, pr_auc=0.81,
                    roc_auc=0.97),
            metrics(),
        )
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["precision"])

    def test_more_than_three_extra_false_positives_is_rejected(self):
        baseline = metrics()
        candidate = metrics(
            f1=0.76, precision=0.945, recall=0.64, pr_auc=0.81,
            roc_auc=0.97, fpr=24 / 14_270,
            true_negatives=14_246, false_positives=24,
        )
        gate = _challenge_noninferiority(candidate, baseline)
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["fpr"])

    def test_no_detection_improvement_is_rejected(self):
        gate = _challenge_noninferiority(metrics(), metrics())
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["strict_improvement_present"])


class FinalAuditOutcomeTests(unittest.TestCase):
    @staticmethod
    def _interval(before, after, lower=None, upper=None):
        delta = after - before
        return {
            "before": before, "after": after, "delta": delta,
            "lower": delta if lower is None else lower,
            "upper": delta if upper is None else upper,
        }

    def test_success_requires_improved_endpoints_and_no_safety_regression(self):
        deltas = {
            "pr_auc": self._interval(.91, .93, -.001, .04),
            "macro_vector_recall": self._interval(.70, .74, -.005, .08),
            "precision": self._interval(.96, .965),
            "fpr": self._interval(.001, .0008),
        }
        outcome = classify_final_audit(deltas)
        self.assertEqual(outcome["outcome"], "SUCCESS")
        self.assertFalse(outcome["final_audit_used_for_selection"])

    def test_efficacy_improvement_with_safety_regression_is_mixed(self):
        deltas = {
            "pr_auc": self._interval(.91, .93, -.001, .04),
            "macro_vector_recall": self._interval(.70, .74, -.005, .08),
            "precision": self._interval(.98, .97),
            "fpr": self._interval(.001, .0012),
        }
        outcome = classify_final_audit(deltas)
        self.assertEqual(outcome["outcome"], "MIXED")
        self.assertTrue(outcome["primary_endpoints_passed"])
        self.assertFalse(outcome["safety_constraints_passed"])

    def test_primary_endpoint_regression_is_failed(self):
        deltas = {
            "pr_auc": self._interval(.93, .92, -.02, 0),
            "macro_vector_recall": self._interval(.74, .73, -.03, .01),
            "precision": self._interval(.97, .98),
            "fpr": self._interval(.001, .0008),
        }
        self.assertEqual(classify_final_audit(deltas)["outcome"], "FAILED")

    def test_paired_bootstrap_reports_every_predeclared_metric(self):
        labels = np.array([0] * 40 + [1] * 20)
        groups = np.array(
            [f"sender:{i}" for i in range(40)]
            + ["campaign:a"] * 10 + ["campaign:b"] * 10,
            dtype=object,
        )
        fraud_types = np.array([""] * 40 + ["VECTOR_A"] * 10 + ["VECTOR_B"] * 10)
        before = np.r_[np.linspace(.02, .45, 40), np.linspace(.35, .85, 20)]
        after = np.r_[np.linspace(.01, .35, 40), np.linspace(.55, .95, 20)]
        intervals = paired_group_bootstrap_metric_deltas(
            labels, before, after, .5, .5, groups, fraud_types,
            n_bootstrap=40, seed=9,
        )
        self.assertEqual(
            set(intervals),
            {"f1", "precision", "recall", "pr_auc", "roc_auc", "fpr",
             "macro_vector_recall"},
        )
        self.assertTrue(all("lower" in value and "upper" in value
                            for value in intervals.values()))
        self.assertFalse(FINAL_AUDIT_POLICY["selection_use"])


if __name__ == "__main__":
    unittest.main()
