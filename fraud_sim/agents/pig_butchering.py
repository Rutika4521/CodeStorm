import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
import fraud_sim.config as config

class PigButcheringAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        victim = random.choice(self.identities)
        
        # Grooming phase takes weeks — clamp so window never inverts (short scenarios < 30 days)
        grooming_window_end = end_date - datetime.timedelta(days=30)
        if grooming_window_end <= start_date:
            grooming_window_end = start_date  # collapse to point — victim recruited at campaign start
        start_time = generate_timestamp(start_date, grooming_window_end)

        
        # Series of escalating deposits to a crypto exchange or fake platform
        amounts = [
            random.uniform(100.0, 500.0),      # "Test" investment
            random.uniform(1000.0, 3000.0),    # Building confidence
            random.uniform(5000.0, 15000.0),   # Hooked
            random.uniform(25000.0, 100000.0)  # The butcher (emptying savings/taking loans)
        ]
        
        current_time = start_time
        for amount in amounts:
            txn = Transaction(
                timestamp=current_time,
                sender_id=victim.id,
                sender_name=victim.name,
                sender_account=f"ACCT_{random.randint(10000, 99999)}",
                sender_device_fingerprint=victim.device_fingerprint,
                sender_ip=victim.ip_address,
                sender_geo=(victim.geo_lat, victim.geo_lon),
                receiver_id="CRYPTO_EXCHANGE_OR_FAKE_PLATFORM",
                receiver_name="CoinTrust / SafeInvest", # Often legitimate on-ramps are used first
                receiver_account=f"WALLET_OR_ACCT_{random.randint(1000, 9999)}",
                receiver_mcc="CRYPTO",
                amount=amount,
                currency=config.BASE_CURRENCY,
                payment_rail=random.choice(["ACH", "WIRE", "CRYPTO"]),
                channel="ONLINE",
                status="APPROVED",
                auth_method="MFA",
                is_fraud=True,
                fraud_type="PIG_BUTCHERING",
                fraud_family="SOCIAL_ENG",
                fraud_stage="EXECUTION",
                fraud_campaign_id=self.campaign_id,
                metadata={"ai_chatbot_involved": True, "escalating_pattern": True}
            )
            transactions.append(txn)
            
            # Days to weeks between investments
            current_time = add_time_offset(current_time, 3*86400, 14*86400)
            if current_time > end_date:
                break
                
        return transactions
