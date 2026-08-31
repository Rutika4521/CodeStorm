import datetime
import math
import unittest
from collections import Counter

import numpy as np

import fraud_sim.config as config
from fraud_sim.core.merchant import generate_merchant_pool
from fraud_sim.core.temporal import (
    HOURLY_INTENSITY,
    generate_nonhomogeneous_poisson_arrivals,
    holiday_multiplier,
)
from fraud_sim.generators.legitimate import LegitimateGenerator
from fraud_sim.statistical_validation import validate_statistical_shapes


class SimulationDistributionTests(unittest.TestCase):
    def setUp(self):
        config.set_seed(2026)
        self.start = datetime.datetime(2026, 2, 2)  # Monday
        self.end = self.start + datetime.timedelta(days=28)

    def test_merchant_pool_has_normalized_decreasing_zipf_weights(self):
        merchants = generate_merchant_pool(100)
        weights = [merchant.popularity_weight for merchant in merchants]
        self.assertEqual([merchant.popularity_rank for merchant in merchants], list(range(1, 101)))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertTrue(all(left > right for left, right in zip(weights, weights[1:])))

    def test_zipf_weights_are_used_for_merchant_selection(self):
        merchants = generate_merchant_pool(100)
        generator = LegitimateGenerator(merchants)
        counts = Counter(generator._select_merchant().popularity_rank for _ in range(30_000))
        top_decile = sum(counts[rank] for rank in range(1, 11)) / 30_000
        bottom_half = sum(counts[rank] for rank in range(51, 101)) / 30_000
        self.assertGreater(top_decile, 0.68)
        self.assertLess(bottom_half, 0.09)

    def test_nhpp_realized_count_and_hourly_shapes(self):
        expected = 20_000
        for index, profile in enumerate(HOURLY_INTENSITY):
            config.set_seed(3000 + index)
            arrivals = generate_nonhomogeneous_poisson_arrivals(
                self.start, self.end, expected, profile
            )
            self.assertLessEqual(abs(len(arrivals) - expected), 4 * math.sqrt(expected))
            observed = np.bincount([arrival.hour for arrival in arrivals], minlength=24)
            correlation = np.corrcoef(observed, HOURLY_INTENSITY[profile])[0, 1]
            self.assertGreater(correlation, 0.97, profile)

    def test_weekday_and_holiday_seasonality(self):
        config.set_seed(4010)
        arrivals = generate_nonhomogeneous_poisson_arrivals(
            self.start, self.end, 20_000, "b2b"
        )
        weekday_share = sum(arrival.weekday() < 5 for arrival in arrivals) / len(arrivals)
        self.assertGreater(weekday_share, 0.94)

        black_friday = datetime.datetime(2026, 11, 27, 20)
        christmas = datetime.datetime(2026, 12, 25, 10)
        self.assertGreater(holiday_multiplier(black_friday, "ecommerce"), 1.0)
        self.assertLess(holiday_multiplier(christmas, "b2b"), 0.2)

    def test_end_to_end_statistical_audit_passes(self):
        merchants = generate_merchant_pool(200)
        generator = LegitimateGenerator(merchants)
        generator.add_identities(300)
        transactions = generator.generate_transactions(self.start, self.end, 30_000)
        audit = validate_statistical_shapes(transactions, expected_volume=30_000)
        self.assertTrue(audit["passed"], audit)
        self.assertFalse(audit["external_reference_dataset"])
        self.assertEqual(set(audit["hourly_profile_correlations"]), set(HOURLY_INTENSITY))

    def test_customer_assignment_avoids_artificial_same_day_repeats(self):
        generator = LegitimateGenerator(generate_merchant_pool(50, zipf_exponent=1.8))
        generator.add_identities(300)
        rows = generator.generate_transactions(self.start, self.end, 2_000)
        seen = set()
        for row in rows:
            key = (row.timestamp.date(), row.sender_id)
            self.assertNotIn(key, seen)
            seen.add(key)


if __name__ == "__main__":
    unittest.main()
