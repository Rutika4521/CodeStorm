import unittest

import numpy as np

from fraud_detection.evaluation import (
    base_rate_operating_report,
    prior_probability_shift,
)


class BaseRateEvaluationTests(unittest.TestCase):
    def test_prior_shift_lowers_probabilities_at_lower_prevalence(self):
        original = np.array([0.1, 0.5, 0.9])
        shifted = prior_probability_shift(original, 0.10, 0.01)
        self.assertTrue(np.all(shifted < original))
        self.assertTrue(np.all((shifted > 0) & (shifted < 1)))

    def test_invalid_prevalence_is_rejected(self):
        with self.assertRaises(ValueError):
            prior_probability_shift([0.5], 0.0, 0.1)
        with self.assertRaises(ValueError):
            prior_probability_shift([0.5], 0.1, 1.0)

    def test_operating_report_uses_measured_tpr_and_fpr(self):
        # TP=2, FN=1, FP=1, TN=6 at threshold .5.
        labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        scores = np.array([.9, .8, .2, .7, .4, .3, .2, .1, .05, .01])
        report = base_rate_operating_report(
            labels, scores, .5, prevalences=(.01,), payments=1_000_000,
            review_cost=2, missed_fraud_cost=100,
        )
        self.assertAlmostEqual(report["measured_tpr"], 2 / 3)
        self.assertAlmostEqual(report["measured_fpr"], 1 / 7)
        scenario = report["scenarios"][0]
        self.assertAlmostEqual(scenario["expected_true_positives_per_million"], 6666.6666667)
        self.assertAlmostEqual(scenario["expected_false_positives_per_million"], 990000 / 7)
        self.assertEqual(len(report["benchmark_reliability_curve"]), 10)
        self.assertGreaterEqual(report["benchmark_brier_score"], 0)
        self.assertTrue(
            report["probability_recalibration"]["institution_specific_recalibration_required"]
        )


if __name__ == "__main__":
    unittest.main()
