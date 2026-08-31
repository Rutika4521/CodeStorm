import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
import fraud_sim.config as config

class AccountTakeoverAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        # Select a victim
        victim = random.choice(self.identities)
        
        # Attack execution time
        current_time = generate_timestamp(start_date, end_date)
        
        # Attacker details (different IP, device)
        attacker_ip = "192.168.x.x" # Simulating proxy/different IP
        attacker_device = "ATO_DEVICE_HASH_123"
        
        # 1. Recon/Balance Check (simulated small transfer or API call, we'll model a $1 test or login event if we had non-financial events, here we just do a rapid drain)
        
        # 2. High-value transfer out
        # Drain the account via WIRE or RTP
        drain_rail = random.choice(["WIRE", "RTP", "ACH"])
        
        txn = Transaction(
            timestamp=current_time,
            sender_id=victim.id,
            sender_name=victim.name,
            sender_account="ACCT_VICTIM_123",
            sender_device_fingerprint=attacker_device,  # ANOMALY: different device
            sender_ip=attacker_ip,                      # ANOMALY: different IP
            sender_geo=(0.0, 0.0),                      # ANOMALY: unknown/different geo
            receiver_id="ATO_DROP_ACCOUNT",
            receiver_name="Unknown Payee",
            receiver_account="ACCT_DROP_456",
            receiver_mcc="N/A",
            amount=random.uniform(2000.0, 15000.0),
            currency=config.BASE_CURRENCY,
            payment_rail=drain_rail,
            channel="ONLINE",
            status="APPROVED",
            is_fraud=True,
            fraud_type="ACCOUNT_TAKEOVER",
            fraud_family="IDENTITY",
            fraud_stage="EXECUTION",
            fraud_campaign_id=self.campaign_id,
            metadata={"anomaly_flags": ["new_device", "new_ip", "velocity"]}
        )
        transactions.append(txn)
        return transactions
