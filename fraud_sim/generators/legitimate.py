import random
import datetime
from .base import Transaction
from fraud_sim.core.distributions import generate_retail_amount, generate_wire_amount
from fraud_sim.core.temporal import generate_timestamp
from fraud_sim.core.identity import generate_identity, Identity
from fraud_sim.core.merchant import Merchant
from fraud_sim.core.card import generate_card_number, mask_card
import fraud_sim.config as config

class LegitimateGenerator:
    def __init__(self, merchants: list[Merchant]):
        self.merchants = merchants
        self.identities: list[Identity] = []
        
    def add_identities(self, count: int):
        for _ in range(count):
            self.identities.append(generate_identity())
            
    def generate_transaction(self, start_date: datetime.datetime, end_date: datetime.datetime) -> Transaction:
        sender = random.choice(self.identities) if self.identities else generate_identity()
        receiver = random.choice(self.merchants)
        
        rail = random.choices(
            ['CARD_CNP', 'CARD_CP', 'ACH', 'RTP', 'WIRE', 'P2P', 'CHECK', 'CRYPTO'],
            weights=[30, 25, 25, 10, 4, 3, 2, 1],
            k=1
        )[0]
        if rail in ["CARD_CNP", "CARD_CP"]:
            amount = generate_retail_amount()
            account = mask_card(generate_card_number())
        else:
            amount = generate_wire_amount() if random.random() < 0.1 else generate_retail_amount() * 5
            account = mask_card(f"ACCT_{random.randint(10000000, 99999999)}")
            
        return Transaction(
            timestamp=generate_timestamp(start_date, end_date),
            sender_id=sender.id,
            sender_name=sender.name,
            sender_account=account,
            sender_device_fingerprint=sender.device_fingerprint,
            sender_ip=sender.ip_address,
            sender_geo=(sender.geo_lat, sender.geo_lon),
            receiver_id=receiver.id,
            receiver_name=receiver.name,
            receiver_account=receiver.id,
            receiver_mcc=receiver.mcc,
            amount=amount,
            currency=config.BASE_CURRENCY,
            payment_rail=rail,
            channel="ONLINE" if rail == "CARD_CNP" else "MOBILE",
            auth_method=random.choice(['PASSWORD', 'PASSWORD', 'PASSWORD', 'MFA', 'BIOMETRIC', 'PIN', 'NONE']),
            status="APPROVED",
            is_fraud=False
        )
