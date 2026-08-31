import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.distributions import generate_lognormal_amount
from fraud_sim.core.account import generate_routing_number, generate_account_number
from fraud_sim.content.artifact_generator import generate_artifact
import fraud_sim.config as config

class CheckFraudAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        victim = random.choice(self.identities)
        
        # Generate fake check data (MICR)
        routing_num = generate_routing_number()
        account_num = generate_account_number(10)
        check_num = str(random.randint(100, 9999))
        micr = f"T{routing_num}T {account_num}O {check_num}"
        
        deposit_time = generate_timestamp(start_date, end_date)
        check_amount = generate_lognormal_amount(mean_amount=1500.0, sigma=1.0)
        
        artifact = generate_artifact(
            "AI_FORGED_CHECK",
            receiver_name=victim.name,
            amount=check_amount,
        )

        # Attackers deposit the forged check via mobile app (mRDC)
        txn = Transaction(
            timestamp=deposit_time,
            sender_id="UNKNOWN_ATTACKER",
            sender_name="Attacker / Mule",
            sender_account=f"ACCT_{generate_account_number(8)}",
            sender_device_fingerprint=f"DEVICE_{self.campaign_id}",
            sender_ip="192.168.x.x",
            sender_geo=(0.0, 0.0),
            receiver_id=victim.id,
            receiver_name=victim.name,
            receiver_account=f"ACCT_{account_num}",
            receiver_mcc="N/A",
            amount=check_amount,
            currency=config.BASE_CURRENCY,
            payment_rail="CHECK",
            channel="MOBILE",
            status="APPROVED",
            is_fraud=True,
            fraud_type="AI_FORGED_CHECK",
            fraud_family="DOCUMENT_FORGERY",
            fraud_stage="EXECUTION",
            fraud_campaign_id=self.campaign_id,
            metadata={"micr_line": micr, "is_mrdc": True, "ai_generated_image": True},
            genai_artifact=artifact,
        )
        transactions.append(txn)
        
        # Attacker drains the funds before the check clears and bounces
        drain_time = add_time_offset(deposit_time, 3600, 86400) # 1 to 24 hours later
        if drain_time <= end_date:
            drain_txn = Transaction(
                timestamp=drain_time,
                sender_id="UNKNOWN_ATTACKER",
                sender_name="Attacker / Mule",
                sender_account=txn.sender_account,
                sender_device_fingerprint=txn.sender_device_fingerprint,
                sender_ip=txn.sender_ip,
                sender_geo=(0.0, 0.0),
                receiver_id="EXTERNAL_ACCOUNT",
                receiver_name="Unknown",
                receiver_account="ACCT_EXTERNAL_DROP",
                receiver_mcc="N/A",
                amount=check_amount * 0.95, # Leave a little behind
                currency=config.BASE_CURRENCY,
                payment_rail="ACH", # Or Wire/Zelle
                channel="MOBILE",
                status="APPROVED",
                is_fraud=True,
                fraud_type="CHECK_CASHOUT",
                fraud_family="DOCUMENT_FORGERY",
                fraud_stage="LAYERING",
                fraud_campaign_id=self.campaign_id
            )
            transactions.append(drain_txn)
            
        return transactions
