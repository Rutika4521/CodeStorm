import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.card import generate_card_number, mask_card
import fraud_sim.config as config

class CardTestingAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.merchants:
            return []
            
        current_time = generate_timestamp(start_date, end_date)
        
        # Select 1 or 2 merchants for the BIN attack
        target_merchant = random.choice(self.merchants)
        
        # Determine number of test attempts
        num_tests = random.randint(10, 50)
        
        # Same IP/Device for the botnet node (in real life it might rotate, we'll keep it static here for a clear signal)
        bot_ip = f"{random.randint(1, 254)}.{random.randint(1, 254)}.x.x"
        bot_device = "BOTNET_NODE_" + self.campaign_id
        
        bin_prefix = str(random.randint(400000, 499999)) # E.g., Visa BIN
        
        for i in range(num_tests):
            card_num = generate_card_number(bin_prefix=bin_prefix)
            masked_card = mask_card(card_num)
            
            # Simulated outcome: most fail, a few succeed
            is_success = random.random() < 0.05
            status = "APPROVED" if is_success else "DECLINED"
            
            txn = Transaction(
                timestamp=current_time,
                sender_id="UNKNOWN_BOT",
                sender_name="Card Tester",
                sender_account=masked_card,
                sender_device_fingerprint=bot_device,
                sender_ip=bot_ip,
                sender_geo=(0.0, 0.0),
                receiver_id=target_merchant.id,
                receiver_name=target_merchant.name,
                receiver_account=target_merchant.id,
                receiver_mcc=target_merchant.mcc,
                amount=random.choice([0.00, 0.01, 1.00, 1.50]), # Classic card testing amounts
                currency=config.BASE_CURRENCY,
                payment_rail="CARD_CNP",
                channel="API", # Often hits automated checkout endpoints
                status=status,
                is_fraud=True,
                fraud_type="CARD_TESTING",
                fraud_family="CARD_CNP",
                fraud_stage="RECON",
                fraud_campaign_id=self.campaign_id
            )
            transactions.append(txn)
            
            # If successful, maybe follow up with a large purchase elsewhere
            if is_success:
                current_time = add_time_offset(current_time, 60, 300) # minutes later
                high_value_merchant = random.choice(self.merchants)
                hv_txn = Transaction(
                    timestamp=current_time,
                    sender_id="UNKNOWN_BOT",
                    sender_name="Card Tester",
                    sender_account=masked_card,
                    sender_device_fingerprint=bot_device,
                    sender_ip=bot_ip,
                    sender_geo=(0.0, 0.0),
                    receiver_id=high_value_merchant.id,
                    receiver_name=high_value_merchant.name,
                    receiver_account=high_value_merchant.id,
                    receiver_mcc=high_value_merchant.mcc,
                    amount=random.uniform(500.0, 2000.0),
                    currency=config.BASE_CURRENCY,
                    payment_rail="CARD_CNP",
                    channel="ONLINE",
                    status="APPROVED",
                    is_fraud=True,
                    fraud_type="CARDING_CASHOUT",
                    fraud_family="CARD_CNP",
                    fraud_stage="EXECUTION",
                    fraud_campaign_id=self.campaign_id
                )
                transactions.append(hv_txn)
            
            # Fast velocity
            current_time = add_time_offset(current_time, 1, 10) # 1-10 seconds apart
            if current_time > end_date:
                break
                
        return transactions
