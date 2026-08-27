import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.merchant import Merchant
from fraud_sim.core.card import mask_card, generate_card_number
import fraud_sim.config as config

class FakeMerchantAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        # Create a completely fake merchant
        fake_merchant = Merchant(is_fake=True)
        fake_merchant.id = "MCH_FAKE_" + self.campaign_id
        
        # Burst of activity: fake merchant accepts a ton of payments in a 2-3 day window, then vanishes
        burst_window_end = end_date - datetime.timedelta(days=3)
        if burst_window_end <= start_date:
            burst_window_end = start_date
        burst_start = generate_timestamp(start_date, burst_window_end)

        num_victims = random.randint(20, 50)
        
        current_time = burst_start
        for _ in range(num_victims):
            victim = random.choice(self.identities)
            txn = Transaction(
                timestamp=current_time,
                sender_id=victim.id,
                sender_name=victim.name,
                sender_account=mask_card(generate_card_number()),
                sender_device_fingerprint=victim.device_fingerprint,
                sender_ip=victim.ip_address,
                sender_geo=(victim.geo_lat, victim.geo_lon),
                receiver_id=fake_merchant.id,
                receiver_name=fake_merchant.name,
                receiver_account=fake_merchant.id,
                receiver_mcc=fake_merchant.mcc,
                amount=random.uniform(20.0, 250.0),
                currency=config.BASE_CURRENCY,
                payment_rail="CARD_CNP",
                channel="ONLINE",
                status="APPROVED",
                is_fraud=True,
                fraud_type="FAKE_MERCHANT_TRIANGULATION",
                fraud_family="CARD_CNP",
                fraud_stage="EXECUTION",
                fraud_campaign_id=self.campaign_id,
                metadata={"merchant_age_days": 1}
            )
            transactions.append(txn)
            current_time = add_time_offset(current_time, 300, 3600) # payments rolling in fast
            
            # (Optional in a full simulation: create the secondary 'triangulation' purchase where the attacker 
            # uses the stolen card at a real merchant to fulfill the fake order. Omitted for simplicity here.)
            
        return transactions
