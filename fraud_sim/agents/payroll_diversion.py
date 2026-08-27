import random
import datetime
from typing import List
from .base_agent import BaseFraudAgent
from fraud_sim.generators.base import Transaction
from fraud_sim.core.temporal import generate_timestamp, add_time_offset
from fraud_sim.core.account import generate_account_number
import fraud_sim.config as config

class PayrollDiversionAgent(BaseFraudAgent):
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        transactions = []
        if not self.identities:
            return []
            
        employee = random.choice(self.identities)
        
        # Recon/Compromise timing — clamp so window never inverts on short scenarios
        recon_window_end = end_date - datetime.timedelta(days=14)
        if recon_window_end <= start_date:
            recon_window_end = start_date
        recon_time = generate_timestamp(start_date, recon_window_end)

        
        # Payroll cycle (simulate a single hijacked paycheck)
        payroll_time = add_time_offset(recon_time, 2*86400, 14*86400) 
        
        fraudulent_account = f"ACCT_PREPAID_{generate_account_number(8)}"
        
        if payroll_time <= end_date:
            txn = Transaction(
                timestamp=payroll_time,
                sender_id="CORP_HR_001",
                sender_name="Corporate Payroll",
                sender_account="ACCT_CORP_PAYROLL_99",
                sender_device_fingerprint="PAYROLL_SYSTEM",
                sender_ip="10.0.x.x",
                sender_geo=(0.0, 0.0),
                receiver_id=employee.id,
                receiver_name=employee.name,
                receiver_account=fraudulent_account, # The only anomaly!
                receiver_mcc="PAYROLL",
                amount=random.uniform(2000.0, 6000.0), # typical paycheck
                currency=config.BASE_CURRENCY,
                payment_rail="ACH",
                channel="API", # Automated clearing
                status="APPROVED",
                is_fraud=True,
                fraud_type="PAYROLL_DIVERSION",
                fraud_family="SOCIAL_ENG",
                fraud_stage="EXECUTION",
                fraud_campaign_id=self.campaign_id,
                metadata={"hr_impersonation": True}
            )
            transactions.append(txn)
            
        return transactions
