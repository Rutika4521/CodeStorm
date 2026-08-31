import datetime
import inspect
import unittest

import numpy as np
from scipy import stats

import fraud_sim.config as config
from fraud_sim.generators.base import Transaction
from fraud_sim.scenarios.presets import (
    PRESETS,
    THREAT_VECTOR_TO_AGENT,
    random_full_spectrum_mix,
)
from fraud_sim.scenarios.runner import ScenarioRunner
from fraud_sim.vector_specs import (
    VECTOR_SPECS,
    execute_vector_campaign,
    validate_vector_registry,
)
from fraud_detection.closed_loop import compute_reweight_mix


class ExecutableVectorTests(unittest.TestCase):
    def setUp(self):
        config.set_seed(4040)
        self.start = datetime.datetime(2026, 1, 1)
        self.end = self.start + datetime.timedelta(days=30)
        self.template = Transaction(
            timestamp=self.start,
            sender_id="seed_sender",
            sender_account="seed_account",
            sender_device_fingerprint="seed_device",
            sender_ip="127.0.0.1",
            receiver_id="seed_receiver",
            receiver_account="seed_receiver_account",
            amount=10,
            is_fraud=True,
            fraud_type="BASE_TEMPLATE",
        )

    def _campaign(self, vector_id):
        return execute_vector_campaign(
            VECTOR_SPECS[vector_id], [self.template], self.start, self.end
        )

    def test_all_40_catalog_vectors_have_complete_unique_executable_specs(self):
        self.assertEqual(len(THREAT_VECTOR_TO_AGENT), 40)
        self.assertEqual(set(VECTOR_SPECS), set(THREAT_VECTOR_TO_AGENT))
        validate_vector_registry(set(THREAT_VECTOR_TO_AGENT))
        self.assertEqual(len({spec.mechanics_signature() for spec in VECTOR_SPECS.values()}), 40)
        self.assertEqual(len({spec.base_agent for spec in VECTOR_SPECS.values()}), 14)

    def test_every_vector_executes_its_declared_mechanics(self):
        for vector_id, spec in VECTOR_SPECS.items():
            config.set_seed(10_000 + list(VECTOR_SPECS).index(vector_id))
            campaign = self._campaign(vector_id)
            self.assertGreaterEqual(len(campaign), spec.campaign_size[0], vector_id)
            self.assertLessEqual(len(campaign), spec.campaign_size[1], vector_id)
            self.assertEqual({txn.fraud_type for txn in campaign}, {vector_id})
            self.assertEqual({txn.payment_rail for txn in campaign}, {spec.rail})
            self.assertEqual({txn.channel for txn in campaign}, {spec.channel})
            self.assertEqual({txn.fraud_stage for txn in campaign}, set(spec.attack_stages))
            self.assertEqual(
                {txn.metadata["entity_graph"] for txn in campaign},
                {spec.entity_graph.topology},
            )
            self.assertTrue(all(txn.metadata["executable_vector"] for txn in campaign))
            self.assertTrue(all(txn.genai_artifact["modality"] == spec.artifact.modality
                                for txn in campaign))
            self.assertTrue(all(txn.fraud_campaign_id for txn in campaign))

    def test_full_spectrum_mix_contains_all_40_vectors(self):
        mix = random_full_spectrum_mix()
        self.assertEqual(set(mix), set(VECTOR_SPECS))
        self.assertEqual(len(mix), 40)
        self.assertTrue(all(weight > 0 for weight in mix.values()))
        self.assertAlmostEqual(sum(mix.values()), 1.0, places=5)
        self.assertEqual(set(PRESETS["full_spectrum"]["fraud_mix"]), set(VECTOR_SPECS))

    def test_full_spectrum_runner_audits_40_of_40_coverage(self):
        config.set_seed(505)
        runner = ScenarioRunner(
            "full_spectrum", duration_days=7, base_txn_volume=2000,
            fraud_mix=PRESETS["full_spectrum"]["fraud_mix"], fraud_rate=.02,
            enforce_evaluation_depth=True,
        )
        dataset = runner.run()
        coverage = runner.statistical_audit["vector_coverage"]
        self.assertTrue(coverage["passed"])
        self.assertEqual(coverage["expected"], 40)
        self.assertEqual(coverage["observed"], 40)
        self.assertEqual(coverage["missing"], [])
        self.assertEqual(coverage["agent_families_observed"], 14)
        self.assertTrue(coverage["sample_depth_passed"])
        self.assertGreaterEqual(coverage["minimum_campaigns_observed"], 15)
        self.assertGreaterEqual(coverage["minimum_rows_observed"], 180)
        self.assertEqual(
            coverage["spec_backed_fraud_rows"], coverage["total_vector_fraud_rows"]
        )
        self.assertEqual(len({txn.fraud_type for txn in dataset if txn.is_fraud}), 40)

    def test_runner_no_longer_contains_label_substitution(self):
        source = inspect.getsource(ScenarioRunner.run)
        self.assertIn("execute_vector_campaign", source)
        self.assertNotIn("txn.fraud_type = vector_or_agent", source)
        self.assertNotIn("generator_vector_type", source)

    def test_closed_loop_preserves_all_40_vector_mechanics(self):
        per_vector = {
            vector_id: {
                "n_test_holdout": 50,
                "fn": 45 if index == 0 else 5,
                "recall": .10 if index == 0 else .90,
            }
            for index, vector_id in enumerate(VECTOR_SPECS)
        }
        weights = compute_reweight_mix(per_vector)
        self.assertEqual(set(weights), set(VECTOR_SPECS))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=4)
        weakest = next(iter(VECTOR_SPECS))
        self.assertGreater(weights[weakest], min(weights.values()))
        self.assertTrue(all(weight >= .02 for weight in weights.values()))

    def test_semantically_different_vectors_are_statistically_distinct(self):
        low_value, high_value = [], []
        burst_gaps, slow_gaps = [], []
        for iteration in range(40):
            config.set_seed(20_000 + iteration)
            card_testing = self._campaign("AI_CARD_TESTING_BINS")
            property_wire = self._campaign("REAL_ESTATE_WIRE_FRAUD")
            romance = self._campaign("AI_PIG_BUTCHERING_ROMANCE")
            low_value.extend(txn.amount for txn in card_testing)
            high_value.extend(txn.amount for txn in property_wire)
            burst_gaps.extend(np.diff([txn.timestamp.timestamp() for txn in card_testing]))
            slow_gaps.extend(np.diff([txn.timestamp.timestamp() for txn in romance]))

        amount_test = stats.ks_2samp(low_value, high_value)
        timing_test = stats.ks_2samp(burst_gaps, slow_gaps)
        self.assertGreater(amount_test.statistic, 0.95)
        self.assertLess(amount_test.pvalue, 1e-20)
        self.assertGreater(timing_test.statistic, 0.90)
        self.assertLess(timing_test.pvalue, 1e-20)

    def test_crypto_and_model_attack_examples_have_distinct_mechanics(self):
        ids = ["AI_SMART_CONTRACT_SCAM", "CRYPTO_WALLET_DRAINER",
               "MODEL_EXTRACTION_PROBE", "TRAINING_DATA_POISONING"]
        signatures = [VECTOR_SPECS[vector_id].mechanics_signature() for vector_id in ids]
        self.assertEqual(len(set(signatures)), len(ids))
        campaigns = [self._campaign(vector_id) for vector_id in ids]
        observed = {
            (campaign[0].payment_rail, campaign[0].metadata["timing_model"],
             campaign[0].metadata["entity_graph"], campaign[0].genai_artifact["modality"])
            for campaign in campaigns
        }
        self.assertEqual(len(observed), len(ids))


if __name__ == "__main__":
    unittest.main()
