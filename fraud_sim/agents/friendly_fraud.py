import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.distributions import generate_retail_amount
from fraud_sim.core.card import generate_card_number, mask_card
import fraud_sim.config as config

class FriendlyFraudAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities or not self.merchants:
            return []
            
        buyer = random.choice(self.identities)
        merchant = random.choice(self.merchants)
        card_num = mask_card(generate_card_number())
        
        # Initial purchase - looks entirely normal
        purchase_time = generate_timestamp(start_date, end_date)
        purchase_amount = generate_retail_amount(mean_amount=150.0, sigma=1.0) # Often slightly higher value items
        
        purchase_txn = Transaction(
            timestamp=purchase_time,
            sender_id=buyer.id,
            sender_name=buyer.name,
            sender_account=card_num,
            sender_device_fingerprint=buyer.device_fingerprint,
            sender_ip=buyer.ip_address,
            sender_geo=(buyer.geo_lat, buyer.geo_lon),
            receiver_id=merchant.id,
            receiver_name=merchant.name,
            receiver_account=merchant.id,
            receiver_mcc=merchant.mcc,
            amount=purchase_amount,
            currency=config.BASE_CURRENCY,
            payment_rail="CARD_CNP",
            channel="ONLINE",
            status="APPROVED",
            is_fraud=True, # It is technically fraud, though initially looks legit
            fraud_type="FRIENDLY_FRAUD_PURCHASE",
            fraud_family="CARD_CNP",
            fraud_stage="TRUST_BUILD",
            fraud_campaign_id=self.campaign_id
        )
        transactions.append(purchase_txn)
        
        # Chargeback occurs 15-45 days later
        chargeback_time = add_time_offset(purchase_time, 15*86400, 45*86400)
        
        if chargeback_time <= end_date:
            chargeback_txn = Transaction(
                timestamp=chargeback_time,
                sender_id=buyer.id,
                sender_name=buyer.name,
                sender_account=card_num,
                sender_device_fingerprint=buyer.device_fingerprint,
                sender_ip=buyer.ip_address,
                sender_geo=(buyer.geo_lat, buyer.geo_lon),
                receiver_id=merchant.id,
                receiver_name=merchant.name,
                receiver_account=merchant.id,
                receiver_mcc=merchant.mcc,
                amount=purchase_amount, # Reverse the exact amount
                currency=config.BASE_CURRENCY,
                payment_rail="CARD_CNP",
                channel="API", # usually initiated via bank API
                status="REVERSED",
                is_fraud=True,
                fraud_type="FRIENDLY_FRAUD_CHARGEBACK",
                fraud_family="CARD_CNP",
                fraud_stage="EXECUTION",
                fraud_campaign_id=self.campaign_id,
                metadata={"dispute_reason": random.choice(["item_not_received", "not_as_described", "unauthorized"])}
            )
            transactions.append(chargeback_txn)
            
        return transactions
