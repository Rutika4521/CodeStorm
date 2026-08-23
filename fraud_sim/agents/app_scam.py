import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from .mule_network import MuleNetworkAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp
import fraud_sim.config as config

class APPScamAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        victim = random.choice(self.identities)
        scam_time = generate_timestamp(start_date, end_date)
        amount = random.uniform(500.0, 5000.0) # Typical APP scam sizes
        
        # The 'All-Green' Transaction: Initiated by victim, correct credentials, normal IP/Device
        txn = Transaction(
            timestamp=scam_time,
            sender_id=victim.id,
            sender_name=victim.name,
            sender_account=f"ACCT_{random.randint(10000, 99999)}",
            sender_device_fingerprint=victim.device_fingerprint, # NORMAL
            sender_ip=victim.ip_address,                         # NORMAL
            sender_geo=(victim.geo_lat, victim.geo_lon),         # NORMAL
            receiver_id="MULE_APP_001",
            receiver_name="Safe Account / Impersonator",
            receiver_account=f"ACCT_APP_DROP_{random.randint(100, 999)}",
            receiver_mcc="N/A",
            amount=amount,
            currency=config.BASE_CURRENCY,
            payment_rail="RTP", # Instant rails favored for APP
            channel="MOBILE",
            status="APPROVED",
            auth_method=random.choice(["BIOMETRIC", "MFA"]), # Strongly authenticated!
            is_fraud=True,
            fraud_type="APP_SCAM",
            fraud_family="SOCIAL_ENG",
            fraud_stage="EXECUTION",
            fraud_campaign_id=self.campaign_id,
            metadata={"scam_lure": random.choice(["bank_impersonation", "family_emergency", "safe_account_transfer"])}
        )
        transactions.append(txn)
        
        # Automatically trigger a mule network to layer the funds
        mule_agent = MuleNetworkAgent([], [])
        mule_agent.campaign_id = self.campaign_id # Link them
        mule_txns = mule_agent.generate_campaign(scam_time, end_date, initial_funds=amount)
        transactions.extend(mule_txns)
        
        return transactions
