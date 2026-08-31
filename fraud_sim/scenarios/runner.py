from typing import Dict, List
import datetime
import random
import os
from fraud_sim.scenarios.presets import random_full_spectrum_mix, THREAT_VECTOR_TO_AGENT
from fraud_sim.generators.legitimate import LegitimateGenerator
from fraud_sim.core.merchant import generate_merchant_pool
from fraud_sim.agents.synthetic_identity import SyntheticIdentityAgent
from fraud_sim.agents.account_takeover import AccountTakeoverAgent
from fraud_sim.agents.card_testing import CardTestingAgent
from fraud_sim.agents.friendly_fraud import FriendlyFraudAgent
from fraud_sim.agents.mule_network import MuleNetworkAgent
from fraud_sim.agents.bec_invoice import BECInvoiceAgent
from fraud_sim.agents.app_scam import APPScamAgent
from fraud_sim.agents.fake_merchant import FakeMerchantAgent
from fraud_sim.agents.payroll_diversion import PayrollDiversionAgent
from fraud_sim.agents.check_fraud import CheckFraudAgent
from fraud_sim.agents.pig_butchering import PigButcheringAgent
from fraud_sim.agents.deepfake_ceo import DeepfakeCEOAgent
from fraud_sim.agents.nfc_relay import NFCRelayAgent
from fraud_sim.agents.prompt_injection import PromptInjectionAgent
from fraud_sim.statistical_validation import validate_statistical_shapes
from fraud_sim.vector_specs import VECTOR_SPECS, execute_vector_campaign
from fraud_sim.mutation import (
    MutationPolicy, mutate_campaign, summarize_mutation_distribution,
)

class ScenarioRunner:
    # Supports a campaign-disjoint 20/10/10 minimum across
    # train/calibration/final-test with spare campaigns for row balancing.
    FULL_SPECTRUM_MIN_CAMPAIGNS_PER_VECTOR = 45
    FULL_SPECTRUM_MIN_ROWS_PER_VECTOR = 300

    def __init__(self, name: str, duration_days: int, base_txn_volume: int,
                 fraud_mix: Dict[str, float], fraud_rate: float,
                 mutation_policy: MutationPolicy | dict | None = None,
                 enforce_evaluation_depth: bool | None = None):
        self.name = name
        fixed_end = os.environ.get("FRAUD_SIM_END_DATE")
        self.end_date = (datetime.datetime.fromisoformat(fixed_end)
                         if fixed_end else datetime.datetime.now())
        self.start_date = self.end_date - datetime.timedelta(days=duration_days)
        self.base_txn_volume = base_txn_volume
        self.fraud_mix = fraud_mix
        self.fraud_rate = fraud_rate
        self.statistical_audit = None
        self.mutation_policy = (
            MutationPolicy.from_dict(mutation_policy)
            if isinstance(mutation_policy, dict) else mutation_policy
        )
        self.mutation_audit = None
        self.enforce_evaluation_depth = (
            base_txn_volume >= 100_000
            if enforce_evaluation_depth is None else bool(enforce_evaluation_depth)
        )
        
        # Entity pools scale to transaction intensity, not one entity per fixed
        # percentage of rows. The former 5%/10% rules created thousands of
        # almost-unused merchants and customers with implausibly sparse history.
        # These predeclared rates target roughly 0.9 legitimate payments per
        # active customer-day while retaining a realistic Zipf merchant tail.
        daily_volume = base_txn_volume / max(1, duration_days)
        merchant_count = max(50, min(500, int((base_txn_volume ** .5) * .13)))
        identity_count = max(100, int(daily_volume / .9))
        self.merchants = generate_merchant_pool(merchant_count, zipf_exponent=1.8)
        self.legit_gen = LegitimateGenerator(self.merchants)
        # Create a baseline pool of identities
        self.legit_gen.add_identities(identity_count)
        
        self.agent_registry = {
            "synthetic_identity": SyntheticIdentityAgent,
            "account_takeover": AccountTakeoverAgent,
            "card_testing": CardTestingAgent,
            "friendly_fraud": FriendlyFraudAgent,
            "mule_network": MuleNetworkAgent,
            "bec_invoice": BECInvoiceAgent,
            "app_scam": APPScamAgent,
            "fake_merchant": FakeMerchantAgent,
            "payroll_diversion": PayrollDiversionAgent,
            "check_fraud": CheckFraudAgent,
            "pig_butchering": PigButcheringAgent,
            "deepfake_ceo": DeepfakeCEOAgent,
            "nfc_relay": NFCRelayAgent,
            "prompt_injection": PromptInjectionAgent
        }
        
    def run(self):
        print(f"Running scenario: {self.name}...")
        transactions = []
        
        # 1. Generate legitimate volume
        print(f"Generating Poisson volume with E[N]={self.base_txn_volume} legitimate transactions...")
        transactions.extend(self.legit_gen.generate_transactions(
            self.start_date, self.end_date, self.base_txn_volume
        ))
        self.statistical_audit = validate_statistical_shapes(
            transactions, expected_volume=self.base_txn_volume
        )
        legitimate_amount_mean = (
            sum(txn.amount for txn in transactions) / len(transactions)
            if transactions else 0.0
        )
        mutation_before = []
        mutation_after = []
        audit_status = "PASS" if self.statistical_audit["passed"] else "FAIL"
        print(f"Synthetic statistical profile audit: {audit_status}")
            
        # Full-spectrum assigns seeded weights to all 40 executable vectors at
        # execution time, after the caller has set the global seed.
        fraud_mix = (random_full_spectrum_mix()
                     if self.name == "full_spectrum" else self.fraud_mix)

        # 2. Generate fraud campaigns based on mix
        target_fraud_txns = int(self.base_txn_volume * self.fraud_rate)
        print(f"Targeting ~{target_fraud_txns} fraudulent transactions based on mix...")
        
        for vector_or_agent, mix_pct in fraud_mix.items():
            agent_name = THREAT_VECTOR_TO_AGENT.get(vector_or_agent, vector_or_agent)
            if agent_name not in self.agent_registry:
                continue
                
            agent_class = self.agent_registry[agent_name]
            # Guarantee every selected vector is represented, even in small
            # smoke-test datasets where integer allocation would otherwise round
            # most vector targets down to zero.
            target_agent_txns = max(1, int(target_fraud_txns * mix_pct)) if target_fraud_txns else 0
            minimum_campaigns = 1
            if (
                self.name == "full_spectrum"
                and self.enforce_evaluation_depth
                and vector_or_agent in VECTOR_SPECS
            ):
                # A 40-vector benchmark needs enough independent campaigns for a
                # campaign-disjoint 65/15/20 split and meaningful per-vector
                # final-test estimates. A row-only target allowed rare vectors
                # to be represented by one campaign and disappear from entire
                # evaluation partitions.
                target_agent_txns = max(
                    target_agent_txns, self.FULL_SPECTRUM_MIN_ROWS_PER_VECTOR
                )
                minimum_campaigns = self.FULL_SPECTRUM_MIN_CAMPAIGNS_PER_VECTOR
            
            agent_txns_generated = 0
            campaigns_generated = 0
            while (
                agent_txns_generated < target_agent_txns
                or campaigns_generated < minimum_campaigns
            ):
                agent = agent_class(self.merchants, self.legit_gen.identities)
                base_campaign = agent.generate_campaign(self.start_date, self.end_date)
                if vector_or_agent in VECTOR_SPECS:
                    campaign_txns = execute_vector_campaign(
                        VECTOR_SPECS[vector_or_agent], base_campaign,
                        self.start_date, self.end_date,
                    )
                else:
                    campaign_txns = base_campaign
                mutation_before.extend(campaign_txns)
                if self.mutation_policy is not None:
                    campaign_txns = mutate_campaign(
                        campaign_txns, self.mutation_policy,
                        legitimate_amount_mean, self.end_date,
                    )
                mutation_after.extend(campaign_txns)
                transactions.extend(campaign_txns)
                agent_txns_generated += len(campaign_txns)
                if campaign_txns:
                    campaigns_generated += 1
                
                # Prevent infinite loops for agents that might return 0
                if len(campaign_txns) == 0:
                    break

        expected_vectors = sorted(vector for vector in fraud_mix if vector in VECTOR_SPECS)
        if expected_vectors:
            vector_rows = [txn for txn in transactions if txn.is_fraud
                           and txn.fraud_type in VECTOR_SPECS]
            observed_vectors = sorted({txn.fraud_type for txn in vector_rows})
            missing_vectors = sorted(set(expected_vectors) - set(observed_vectors))
            represented_families = sorted({
                (txn.metadata or {}).get("base_agent_family") for txn in vector_rows
                if (txn.metadata or {}).get("base_agent_family")
            })
            spec_backed_rows = sum(
                bool((txn.metadata or {}).get("executable_vector")) for txn in vector_rows
            )
            coverage_passed = (
                not missing_vectors
                and spec_backed_rows == len(vector_rows)
                and len(observed_vectors) == len(expected_vectors)
            )
            self.statistical_audit["vector_coverage"] = {
                "expected": len(expected_vectors),
                "observed": len(observed_vectors),
                "missing": missing_vectors,
                "spec_backed_fraud_rows": spec_backed_rows,
                "total_vector_fraud_rows": len(vector_rows),
                "agent_families_observed": len(represented_families),
                "agent_families": represented_families,
                "passed": coverage_passed,
            }
            per_vector_campaigns = {}
            per_vector_rows = {}
            for vector_id in expected_vectors:
                selected = [txn for txn in vector_rows if txn.fraud_type == vector_id]
                per_vector_rows[vector_id] = len(selected)
                per_vector_campaigns[vector_id] = len({
                    txn.fraud_campaign_id for txn in selected if txn.fraud_campaign_id
                })
            self.statistical_audit["vector_coverage"].update({
                "per_vector_rows": per_vector_rows,
                "per_vector_campaigns": per_vector_campaigns,
                "minimum_rows_observed": min(per_vector_rows.values(), default=0),
                "minimum_campaigns_observed": min(
                    per_vector_campaigns.values(), default=0
                ),
            })
            if self.name == "full_spectrum" and self.enforce_evaluation_depth:
                sample_depth_passed = (
                    self.statistical_audit["vector_coverage"]["minimum_rows_observed"]
                    >= self.FULL_SPECTRUM_MIN_ROWS_PER_VECTOR
                    and self.statistical_audit["vector_coverage"]["minimum_campaigns_observed"]
                    >= self.FULL_SPECTRUM_MIN_CAMPAIGNS_PER_VECTOR
                )
                self.statistical_audit["vector_coverage"][
                    "sample_depth_passed"
                ] = sample_depth_passed
                self.statistical_audit["vector_coverage"]["passed"] &= sample_depth_passed
                self.statistical_audit["passed"] &= sample_depth_passed
            self.statistical_audit["passed"] = (
                self.statistical_audit["passed"] and coverage_passed
            )
            print(
                f"Executable vector coverage audit: "
                f"{'PASS' if coverage_passed else 'FAIL'} "
                f"({len(observed_vectors)}/{len(expected_vectors)} vectors, "
                f"{len(represented_families)} families)"
            )

        if self.mutation_policy is not None:
            targeted_before = [
                txn for txn in mutation_before
                if txn.is_fraud and self.mutation_policy.applies_to(txn.fraud_type)
            ]
            targeted_after = [
                txn for txn in mutation_after
                if txn.is_fraud
                and bool((txn.metadata or {}).get("mutation_policy_applied"))
            ]
            self.mutation_audit = {
                "policy": self.mutation_policy.to_dict(),
                "before": summarize_mutation_distribution(targeted_before),
                "after": summarize_mutation_distribution(targeted_after),
                "targeted_fraud_rows": len(targeted_after),
            }
            self.statistical_audit["mutation"] = self.mutation_audit
            print(
                f"Mutation policy applied to "
                f"{self.mutation_audit['targeted_fraud_rows']} fraud rows"
            )
                
        # Sort chronologically
        print("Sorting transactions chronologically...")
        transactions.sort(key=lambda x: x.timestamp)
        return transactions
