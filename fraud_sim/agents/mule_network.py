import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.content.artifact_generator import generate_artifact
import fraud_sim.config as config

class MuleNetworkAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime, initial_funds: float = 10000.0) -> List[Transaction]:
        """
        Takes an initial injected amount (e.g. from an APP Scam or BEC) and simulates
        rapid dispersion across a mule network.
        """
        transactions = []
        current_time = generate_timestamp(start_date, end_date)
        
        entry_mule = "ACCT_MULE_ENTRY_" + str(random.randint(1000, 9999))
        layer1_mules = [f"ACCT_MULE_L1_{i}" for i in range(random.randint(3, 5))]
        remaining_funds = initial_funds

        # Generate hop chain artifact describing this layering campaign
        hop_artifact = generate_artifact("MULE_LAYERING", n_hops=len(layer1_mules))
        
        for idx_l1, l1_mule in enumerate(layer1_mules):
            if remaining_funds <= 0:
                break
                
            # Random split, not perfectly even to avoid basic rules
            split_amount = round(random.uniform(0.1, 0.4) * initial_funds, 2)
            if split_amount > remaining_funds or l1_mule == layer1_mules[-1]:
                split_amount = remaining_funds
                
            remaining_funds -= split_amount
            remaining_funds = round(remaining_funds, 2)
            
            # Time gap: seconds to minutes
            current_time = add_time_offset(current_time, 10, 120)
            
            txn_l1 = Transaction(
                timestamp=current_time,
                sender_id="MULE_NETWORK",
                sender_name="Mule Entry",
                sender_account=entry_mule,
                sender_device_fingerprint="MULE_BOT_DEVICE",
                sender_ip="185.x.x.x",
                sender_geo=(0.0, 0.0),
                receiver_id="MULE_L1",
                receiver_name="Mule L1",
                receiver_account=l1_mule,
                receiver_mcc="N/A",
                amount=split_amount,
                currency=config.BASE_CURRENCY,
                payment_rail="RTP",
                channel="MOBILE",
                status="APPROVED",
                is_fraud=True,
                fraud_type="MULE_LAYERING_L1",
                fraud_family="LAYERING",
                fraud_stage="LAYERING",
                fraud_campaign_id=self.campaign_id,
                # Attach hop chain artifact only on first L1 transaction
                genai_artifact=hop_artifact if idx_l1 == 0 else {},
            )
            transactions.append(txn_l1)
            
            # Layer 2 dispersion (each L1 mule sends to 2-3 L2 mules)
            l2_funds_remaining = split_amount
            layer2_mules = [f"{l1_mule}_L2_{j}" for j in range(random.randint(2, 3))]
            
            l2_time = current_time
            for l2_mule in layer2_mules:
                if l2_funds_remaining <= 0:
                    break
                    
                l2_split = round(random.uniform(0.3, 0.8) * split_amount, 2)
                if l2_split > l2_funds_remaining or l2_mule == layer2_mules[-1]:
                    l2_split = l2_funds_remaining
                    
                l2_funds_remaining -= l2_split
                l2_funds_remaining = round(l2_funds_remaining, 2)
                
                l2_time = add_time_offset(l2_time, 5, 60)
                
                txn_l2 = Transaction(
                    timestamp=l2_time,
                    sender_id="MULE_NETWORK",
                    sender_name="Mule L1",
                    sender_account=l1_mule,
                    sender_device_fingerprint="MULE_BOT_DEVICE",
                    sender_ip="185.x.x.x",
                    sender_geo=(0.0, 0.0),
                    receiver_id="MULE_L2",
                    receiver_name="Mule L2",
                    receiver_account=l2_mule,
                    receiver_mcc="N/A",
                    amount=l2_split,
                    currency=config.BASE_CURRENCY,
                    payment_rail="RTP",
                    channel="MOBILE",
                    status="APPROVED",
                    is_fraud=True,
                    fraud_type="MULE_LAYERING_L2",
                    fraud_family="LAYERING",
                    fraud_stage="LAYERING",
                    fraud_campaign_id=self.campaign_id
                )
                transactions.append(txn_l2)
                
        return transactions
