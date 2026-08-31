import datetime
import inspect
from pathlib import Path
import unittest

import fraud_sim.config as config
from fraud_detection.closed_loop import run_closed_loop
from fraud_sim.generators.base import Transaction
from fraud_sim.mutation import (
    MutationPolicy,
    mutate_campaign,
    summarize_mutation_distribution,
)
from fraud_sim.scenarios.runner import ScenarioRunner
from fraud_sim.vector_specs import VECTOR_SPECS, execute_vector_campaign


class MutationPolicyTests(unittest.TestCase):
    def setUp(self):
        config.set_seed(606)
        self.start = datetime.datetime(2026, 1, 1)
        self.end = self.start + datetime.timedelta(days=30)
        self.template = Transaction(
            timestamp=self.start,
            sender_id="seed_sender", sender_account="seed_account",
            sender_device_fingerprint="seed_device", sender_ip="127.0.0.1",
            receiver_id="seed_receiver", receiver_account="seed_receiver_account",
            amount=1000, is_fraud=True, fraud_type="REAL_ESTATE_WIRE_FRAUD",
            fraud_campaign_id="CMP_TEST",
            genai_artifact={"modality": "text", "content": "URGENT transfer now immediately"},
        )

    def test_policy_round_trip_and_intensity_changes_parameters(self):
        mild = MutationPolicy.from_intensity(1)
        extreme = MutationPolicy.from_intensity(5)
        self.assertEqual(MutationPolicy.from_dict(extreme.to_dict()), extreme)
        self.assertGreater(extreme.amount_legitimate_blend, mild.amount_legitimate_blend)
        self.assertLess(extreme.amount_variance_scale, mild.amount_variance_scale)
        self.assertGreater(extreme.timing_gap_scale, mild.timing_gap_scale)
        self.assertLess(extreme.text_urgency_scale, mild.text_urgency_scale)
        self.assertGreater(extreme.account_age_shift_days, mild.account_age_shift_days)

    def test_detection_gaps_translate_to_amount_content_velocity_and_graph_mutations(self):
        policy = MutationPolicy.from_intensity(3)
        cases = {
            "REAL_ESTATE_WIRE_FRAUD": "amount_sensitive",
            "LLM_SPEAR_PHISHING": "content_sensitive",
            "AI_CARD_TESTING_BINS": "velocity_sensitive",
            "AI_MULE_NETWORKS": "graph_sensitive",
        }
        for vector_id, expected_driver in cases.items():
            adapted = policy.adapt_to_detection_gaps({
                vector_id: {"n_test_holdout": 100, "fn": 90, "recall": .10}
            })
            self.assertIn(expected_driver, adapted.detection_drivers, vector_id)
            self.assertEqual(adapted.target_vectors, (vector_id,))

    def test_changing_intensity_changes_actual_generated_distributions(self):
        config.set_seed(707)
        base = execute_vector_campaign(
            VECTOR_SPECS["REAL_ESTATE_WIRE_FRAUD"], [self.template],
            self.start, self.end,
        )
        mild_policy = MutationPolicy.from_intensity(1)
        extreme_policy = MutationPolicy.from_intensity(5)
        config.set_seed(808)
        mild = mutate_campaign(base, mild_policy, legitimate_amount_mean=120, end_date=self.end)
        config.set_seed(808)
        extreme = mutate_campaign(base, extreme_policy, legitimate_amount_mean=120, end_date=self.end)
        mild_stats = summarize_mutation_distribution(mild)
        extreme_stats = summarize_mutation_distribution(extreme)

        self.assertLess(extreme_stats["amount_mean"], mild_stats["amount_mean"])
        self.assertGreater(extreme_stats["median_interarrival_seconds"],
                           mild_stats["median_interarrival_seconds"])
        self.assertLess(extreme_stats["text_urgency_mean"], mild_stats["text_urgency_mean"])
        self.assertGreater(extreme_stats["account_age_days_mean"],
                           mild_stats["account_age_days_mean"])
        self.assertGreater(extreme_stats["effective_hop_count_mean"],
                           mild_stats["effective_hop_count_mean"])
        self.assertNotEqual(
            [txn.auth_method for txn in extreme], [txn.auth_method for txn in base]
        )
        self.assertTrue(all(txn.metadata.get("mutation_policy_applied") for txn in extreme))

    def test_scenario_runner_applies_and_audits_policy(self):
        policy = MutationPolicy.from_intensity(4)
        runner = ScenarioRunner(
            "mutation_test", duration_days=7, base_txn_volume=1000,
            fraud_mix={"AI_CARD_TESTING_BINS": 1.0}, fraud_rate=.02,
            mutation_policy=policy,
        )
        dataset = runner.run()
        audit = runner.mutation_audit
        self.assertIsNotNone(audit)
        self.assertGreater(audit["targeted_fraud_rows"], 0)
        self.assertNotEqual(audit["before"]["amount_mean"], audit["after"]["amount_mean"])
        fraud = [txn for txn in dataset if txn.is_fraud]
        self.assertTrue(all(txn.metadata.get("mutation_policy_applied") for txn in fraud))
        self.assertEqual(runner.statistical_audit["mutation"], audit)

    def test_all_fourteen_agent_families_accept_mutation(self):
        probe = ScenarioRunner(
            "family_probe", duration_days=7, base_txn_volume=1000,
            fraud_mix={}, fraud_rate=.03,
        )
        families = tuple(probe.agent_registry)
        self.assertEqual(len(families), 14)
        runner = ScenarioRunner(
            "all_family_mutation", duration_days=7, base_txn_volume=1000,
            fraud_mix={family: 1 / len(families) for family in families},
            fraud_rate=.03, mutation_policy=MutationPolicy.from_intensity(3),
        )
        fraud = [txn for txn in runner.run() if txn.is_fraud]
        self.assertTrue(fraud)
        self.assertTrue(all(
            txn.metadata.get("mutation_policy_applied") for txn in fraud
        ))
        self.assertEqual(runner.mutation_audit["targeted_fraud_rows"], len(fraud))

    def test_targeted_audit_excludes_unmutated_vectors(self):
        target = "AI_CARD_TESTING_BINS"
        runner = ScenarioRunner(
            "targeted_mutation", duration_days=7, base_txn_volume=1000,
            fraud_mix={target: .5, "REAL_ESTATE_WIRE_FRAUD": .5},
            fraud_rate=.03,
            mutation_policy=MutationPolicy.from_intensity(
                3, target_vectors=(target,),
            ),
        )
        fraud = [txn for txn in runner.run() if txn.is_fraud]
        targeted = [txn for txn in fraud if txn.fraud_type == target]
        untargeted = [txn for txn in fraud if txn.fraud_type != target]
        self.assertTrue(targeted and untargeted)
        self.assertTrue(all(
            txn.metadata.get("mutation_policy_applied") for txn in targeted
        ))
        self.assertTrue(all(
            not txn.metadata.get("mutation_policy_applied") for txn in untargeted
        ))
        self.assertEqual(runner.mutation_audit["before"]["count"], len(targeted))
        self.assertEqual(runner.mutation_audit["after"]["count"], len(targeted))

    def test_ui_and_closed_loop_pass_the_same_policy(self):
        signature = inspect.signature(run_closed_loop)
        self.assertIn("mutation_policy", signature.parameters)
        app_source = Path(__file__).resolve().parents[1].joinpath("app.py").read_text()
        loop_source = inspect.getsource(run_closed_loop)
        worker_source = Path(__file__).resolve().parents[1].joinpath(
            "fraud_detection", "job_worker.py"
        ).read_text()
        self.assertIn('"mutation_policy": mutation_policy.to_dict()', app_source)
        self.assertIn('mutation_policy=params.get("mutation_policy")', worker_source)
        self.assertNotIn("np.random.RandomState(42 + mutation_intensity)", app_source)
        self.assertNotIn("Blue Team blocks at risk score", app_source)
        self.assertIn("mutation_policy=iteration_policy", loop_source)
        self.assertIn("'mutation_distribution_before'", loop_source)
        self.assertIn("'mutation_distribution_after'", loop_source)


if __name__ == "__main__":
    unittest.main()
