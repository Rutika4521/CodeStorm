import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp
from fraud_sim.content.artifact_generator import generate_artifact
import fraud_sim.config as config

class DeepfakeCEOAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        employee = random.choice(self.identities)
        call_time = generate_timestamp(start_date, end_date)
        amount = random.uniform(500000.0, 5000000.0)

        artifact = generate_artifact(
            "DEEPFAKE_CEO_WIRE",
            sender_name="CEO " + employee.name,
            company="Corporate HQ",
            amount=amount,
        )
        
        txn = Transaction(
            timestamp=call_time,
            sender_id=employee.id,
            sender_name="Corporate Treasury",
            sender_account=f"ACCT_TREASURY_{random.randint(10, 99)}",
            sender_device_fingerprint=employee.device_fingerprint,
            sender_ip=employee.ip_address,
            sender_geo=(employee.geo_lat, employee.geo_lon),
            receiver_id="UNKNOWN_FOREIGN_ENTITY",
            receiver_name="Acquisition Target Ltd",
            receiver_account=f"ACCT_OFFSHORE_{random.randint(1000, 9999)}",
            receiver_mcc="B2B",
            amount=amount,
            currency=config.BASE_CURRENCY,
            payment_rail="WIRE",
            channel="API",
            status="APPROVED",
            auth_method="MFA",
            is_fraud=True,
            fraud_type="DEEPFAKE_CEO_WIRE",
            fraud_family="SOCIAL_ENG",
            fraud_stage="EXECUTION",
            fraud_campaign_id=self.campaign_id,
            metadata={"deepfake_video_used": True, "bypassed_dual_approval": True},
            genai_artifact=artifact,
        )
        transactions.append(txn)
            
        return transactions
