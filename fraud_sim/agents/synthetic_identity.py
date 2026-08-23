import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.identity import generate_synthetic_identity_blend
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.distributions import generate_retail_amount
from fraud_sim.core.card import generate_card_number, mask_card
import fraud_sim.config as config

class SyntheticIdentityAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        # Create a synthetic ID
        synth_id = generate_synthetic_identity_blend()
        card_num = generate_card_number()
        masked_card = mask_card(card_num)
        
        # 1. Nurture phase (months of small legitimate-looking transactions)
        # We'll compress this into a shorter window for the simulation if needed, but space them out.
        nurture_count = random.randint(5, 15)
        current_time = generate_timestamp(start_date, start_date + datetime.timedelta(days=7))
        
        for _ in range(nurture_count):
            merchant = random.choice(self.merchants)
            txn = Transaction(
                timestamp=current_time,
                sender_id=synth_id.id,
                sender_name=synth_id.name,
                sender_account=masked_card,
                sender_device_fingerprint=synth_id.device_fingerprint,
                sender_ip=synth_id.ip_address,
                sender_geo=(synth_id.geo_lat, synth_id.geo_lon),
                receiver_id=merchant.id,
                receiver_name=merchant.name,
                receiver_account=merchant.id,
                receiver_mcc=merchant.mcc,
                amount=generate_retail_amount(mean_amount=25.0, sigma=0.5), # small transactions
                currency=config.BASE_CURRENCY,
                payment_rail="CARD_CNP",
                channel="ONLINE",
                status="APPROVED",
                is_fraud=True,
                fraud_type="SYNTHETIC_ID_NURTURE",
                fraud_family="IDENTITY",
                fraud_stage="TRUST_BUILD",
                fraud_campaign_id=self.campaign_id
            )
            transactions.append(txn)
            # Advance time by 3-10 days
            current_time = add_time_offset(current_time, 3*86400, 10*86400)
            if current_time > end_date:
                break
                
        # 2. Bust-out phase (max out credit lines in rapid succession)
        if current_time < end_date:
            bustout_count = random.randint(3, 8)
            for _ in range(bustout_count):
                merchant = random.choice(self.merchants)
                txn = Transaction(
                    timestamp=current_time,
                    sender_id=synth_id.id,
                    sender_name=synth_id.name,
                    sender_account=masked_card,
                    sender_device_fingerprint=synth_id.device_fingerprint,
                    sender_ip=synth_id.ip_address,
                    sender_geo=(synth_id.geo_lat, synth_id.geo_lon),
                    receiver_id=merchant.id,
                    receiver_name=merchant.name,
                    receiver_account=merchant.id,
                    receiver_mcc=merchant.mcc,
                    amount=generate_retail_amount(mean_amount=1500.0, sigma=0.2), # large transactions
                    currency=config.BASE_CURRENCY,
                    payment_rail="CARD_CNP",
                    channel="ONLINE",
                    status="APPROVED",
                    is_fraud=True,
                    fraud_type="SYNTHETIC_ID_BUSTOUT",
                    fraud_family="IDENTITY",
                    fraud_stage="EXECUTION",
                    fraud_campaign_id=self.campaign_id
                )
                transactions.append(txn)
                # Rapid succession (minutes apart)
                current_time = add_time_offset(current_time, 60, 3600)
                if current_time > end_date:
                    break
                    
        return transactions
