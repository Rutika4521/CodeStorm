from fraud_sim.config import new_uuid
import datetime
from abc import ABC, abstractmethod
from typing import List
from fraud_sim.generators.base import Transaction
from fraud_sim.core.identity import Identity
from fraud_sim.core.merchant import Merchant

class BaseFraudAgent(ABC):
    def __init__(self, merchants: List[Merchant], identities: List[Identity]):
        self.merchants = merchants
        self.identities = identities
        self.campaign_id = "CMP_" + str(new_uuid())[:8]

    @abstractmethod
    def generate_campaign(self, start_date: datetime.datetime, end_date: datetime.datetime) -> List[Transaction]:
        """
        Generate a sequence of transactions that represent a single attack campaign.
        """
        pass
        
    def _apply_evasion_transforms(self, txn: Transaction) -> Transaction:
        """
        Base evasion: occasionally slightly tweak amounts or timings to evade rules.
        """
        # (Simplified implementation for simulation framework)
        return txn
