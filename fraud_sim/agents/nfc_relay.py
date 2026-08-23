import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.card import generate_card_number, mask_card
import fraud_sim.config as config

class NFCRelayAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities or not self.merchants:
            return []
            
        victim = random.choice(self.identities)
        merchant = random.choice(self.merchants)
        card_num = mask_card(generate_card_number())
        
        attack_time = generate_timestamp(start_date, end_date)
        
        # Victim's actual location (e.g. New York)
        victim_geo = (victim.geo_lat, victim.geo_lon)
        
        # Attacker's location (e.g. London POS terminal)
        # We simulate this by having the transaction originate from the victim's device/IP 
        # (because it's relayed) but the Merchant is far away, OR the attacker's device is used
        # to tap. In a pure relay, the POS sees the real card token, but the physical location is anomalous.
        
        # We model a burst of transactions just under the contactless limit
        num_taps = random.randint(2, 5)
        
        current_time = attack_time
        for _ in range(num_taps):
            txn = Transaction(
                timestamp=current_time,
                sender_id=victim.id,
                sender_name=victim.name,
                sender_account=card_num,
                sender_device_fingerprint="NFC_RELAY_APP_HASH", # The malware
                sender_ip=victim.ip_address, # Relayed through victim's network
                sender_geo=victim_geo,
                receiver_id=merchant.id,
                receiver_name=merchant.name,
                receiver_account=merchant.id,
                receiver_mcc=merchant.mcc,
                amount=random.uniform(50.0, 99.0), # Just under $100 typical limit
                currency=config.BASE_CURRENCY,
                payment_rail="CARD_CP", # Card Present!
                channel="MOBILE", # Mobile wallet tap
                status="APPROVED",
                auth_method="NONE", # Contactless under limit often doesn't require PIN
                is_fraud=True,
                fraud_type="NFC_RELAY_GHOST_TAP",
                fraud_family="CARD_CP",
                fraud_stage="EXECUTION",
                fraud_campaign_id=self.campaign_id,
                metadata={"geo_velocity_anomaly": True}
            )
            transactions.append(txn)
            current_time = add_time_offset(current_time, 30, 300)
            
        return transactions
