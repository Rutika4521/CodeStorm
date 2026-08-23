import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp
import fraud_sim.config as config

class DeepfakeCEOAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        employee = random.choice(self.identities)
        
        # Attack happens quickly after the deepfake call
        call_time = generate_timestamp(start_date, end_date)
        
        # High-value wire transfer
        txn = Transaction(
            timestamp=call_time,
            sender_id=employee.id,
            sender_name="Corporate Treasury",
            sender_account=f"ACCT_TREASURY_{random.randint(10, 99)}",
            sender_device_fingerprint=employee.device_fingerprint,
            sender_ip=employee.ip_address,
            sender_geo=(employee.geo_lat, employee.geo_lon),
            receiver_id="UNKNOWN_FOREIGN_ENTITY",
            receiver_name="Acquisition Target Ltd", # Fake cover story
            receiver_account=f"ACCT_OFFSHORE_{random.randint(1000, 9999)}",
            receiver_mcc="B2B",
            amount=random.uniform(500000.0, 5000000.0), # $500K - $5M
            currency=config.BASE_CURRENCY,
            payment_rail="WIRE",
            channel="API", # or BRANCH/PHONE
            status="APPROVED",
            auth_method="MFA", # The employee authenticates the wire normally
            is_fraud=True,
            fraud_type="DEEPFAKE_CEO_WIRE",
            fraud_family="SOCIAL_ENG",
            fraud_stage="EXECUTION",
            fraud_campaign_id=self.campaign_id,
            metadata={"deepfake_video_used": True, "bypassed_dual_approval": True}
        )
        transactions.append(txn)
            
        return transactions
