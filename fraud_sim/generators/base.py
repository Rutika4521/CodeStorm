import uuid
import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any

@dataclass
class Transaction:
    txn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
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
