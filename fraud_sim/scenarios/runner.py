from typing import Dict, List
import datetime
import random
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

class ScenarioRunner:
    def __init__(self, name: str, duration_days: int, base_txn_volume: int, fraud_mix: Dict[str, float], fraud_rate: float):
        self.name = name
        self.start_date = datetime.datetime.now() - datetime.timedelta(days=duration_days)
        self.end_date = datetime.datetime.now()
        self.base_txn_volume = base_txn_volume
        self.fraud_mix = fraud_mix
        self.fraud_rate = fraud_rate
        
        self.merchants = generate_merchant_pool(max(100, int(base_txn_volume * 0.05)))
        self.legit_gen = LegitimateGenerator(self.merchants)
        # Create a baseline pool of identities
        self.legit_gen.add_identities(max(100, int(base_txn_volume * 0.1)))
        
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
        print(f"Generating {self.base_txn_volume} legitimate transactions...")
        for _ in range(self.base_txn_volume):
            transactions.append(self.legit_gen.generate_transaction(self.start_date, self.end_date))
            
        # 2. Generate fraud campaigns based on mix
        target_fraud_txns = int(self.base_txn_volume * self.fraud_rate)
        print(f"Targeting ~{target_fraud_txns} fraudulent transactions based on mix...")
        
        for agent_name, mix_pct in self.fraud_mix.items():
            if agent_name not in self.agent_registry:
                continue
                
            agent_class = self.agent_registry[agent_name]
            target_agent_txns = int(target_fraud_txns * mix_pct)
            
            agent_txns_generated = 0
            while agent_txns_generated < target_agent_txns:
                agent = agent_class(self.merchants, self.legit_gen.identities)
                campaign_txns = agent.generate_campaign(self.start_date, self.end_date)
                transactions.extend(campaign_txns)
                agent_txns_generated += len(campaign_txns)
                
                # Prevent infinite loops for agents that might return 0
                if len(campaign_txns) == 0:
                    break
                    
        # Sort chronologically
        print("Sorting transactions chronologically...")
        transactions.sort(key=lambda x: x.timestamp)
        return transactions
