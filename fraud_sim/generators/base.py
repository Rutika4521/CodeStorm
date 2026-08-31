import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any
from fraud_sim.config import new_uuid

@dataclass
class Transaction:
    txn_id: str = field(default_factory=lambda: str(new_uuid()))
    timestamp: Optional[datetime.datetime] = None
    sender_id: str = ""
    sender_name: str = ""
    sender_account: str = ""
    sender_device_fingerprint: str = ""
    sender_ip: str = ""
    sender_geo: tuple = (0.0, 0.0)
    
    receiver_id: str = ""
    receiver_name: str = ""
    receiver_account: str = ""
    receiver_mcc: str = ""
    
    amount: float = 0.0
    currency: str = "USD"
    payment_rail: str = "CARD_CNP"
    channel: str = "ONLINE"
    auth_method: str = "PASSWORD"
    status: str = "APPROVED"

    # Institution-side context available at authorization time. These are
    # deliberately operational signals rather than simulator labels: vendor
    # master history, beneficiary history, acquiring/consortium telemetry and
    # message/invoice verification can all be supplied by a payment platform.
    vendor_change_age_hours: float = 8760.0
    vendor_change_verified: float = 1.0
    payroll_beneficiary_match: float = 1.0
    beneficiary_age_days: float = 365.0
    beneficiary_new_senders_24h: float = 0.0
    merchant_age_days: float = 730.0
    merchant_dispute_rate_90d: float = 0.005
    consortium_declines_10m: float = 0.0
    invoice_account_match: float = 1.0
    message_impersonation_score: float = 0.0
    receiver_chargeback_rate_90d: float = 0.005
    network_intelligence_risk: float = 0.02
    identity_verification_risk: float = 0.02
    workflow_change_risk: float = 0.02
    
    is_fraud: bool = False
    fraud_type: Optional[str] = None
    fraud_family: Optional[str] = None
    fraud_stage: Optional[str] = None
    fraud_campaign_id: Optional[str] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)

    # GenAI-synthesized attack content (phishing text, voice transcript,
    # forged document fields, injection payload, etc.)
    # Empty dict for legitimate transactions and non-content fraud types.
    # Schema: {modality, content, red_flags, model}
    genai_artifact: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self):
        import json
        d = asdict(self)
        if self.timestamp:
            d['timestamp'] = self.timestamp.isoformat()
        # Serialize nested dicts to JSON strings for CSV compatibility
        d['metadata'] = json.dumps(d['metadata']) if d['metadata'] else ""
        d['genai_artifact'] = json.dumps(d['genai_artifact']) if d['genai_artifact'] else ""
        return d
