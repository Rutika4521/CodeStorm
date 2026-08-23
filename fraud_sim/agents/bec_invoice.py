import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.distributions import generate_wire_amount
import fraud_sim.config as config

class BECInvoiceAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities or not self.merchants:
            return []
            
        buyer = random.choice(self.identities)
        vendor = random.choice(self.merchants)
        
        # 1. Compromise & Recon (Simulated email compromise)
        recon_time = generate_timestamp(start_date, start_date + datetime.timedelta(days=14))
        
        # 2. Payment Redirect Request
        # Attackers send a realistic email updating the vendor's ACH/Wire instructions.
        fraudulent_account = f"ACCT_FRAUD_VENDOR_{random.randint(1000, 9999)}"
        
        # 3. Execution: AP department pays the fraudulent invoice
        execution_time = add_time_offset(recon_time, 7*86400, 30*86400) # Paid 1-4 weeks later (AP cycle)
        
        if execution_time <= end_date:
            txn = Transaction(
                timestamp=execution_time,
                sender_id=buyer.id,
                sender_name=buyer.name, # Usually a business name in this context
                sender_account=f"ACCT_CORP_{random.randint(1000,9999)}",
                sender_device_fingerprint=buyer.device_fingerprint,
                sender_ip=buyer.ip_address,
                sender_geo=(buyer.geo_lat, buyer.geo_lon),
                receiver_id=vendor.id,
                receiver_name=vendor.name, # Payee name matches the real vendor (important for BEC)
                receiver_account=fraudulent_account, # The only anomaly!
                receiver_mcc="B2B_SERVICE",
                amount=generate_wire_amount(), # High value
                currency=config.BASE_CURRENCY,
                payment_rail=random.choice(["WIRE", "ACH"]),
                channel="API", # AP automation or corporate portal
                status="APPROVED",
                is_fraud=True,
                fraud_type="BEC_INVOICE_REDIRECT",
                fraud_family="SOCIAL_ENG",
                fraud_stage="EXECUTION",
                fraud_campaign_id=self.campaign_id,
                metadata={"ai_generated_lure": True, "anomalies": ["new_receiver_account"]}
            )
            transactions.append(txn)
            
        return transactions
