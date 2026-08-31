from fraud_sim.config import new_uuid
from faker import Faker
import random
from fraud_sim.core.distributions import generate_zipf_frequency

fake = Faker()

class Merchant:
    def __init__(self, is_fake: bool = False, popularity_rank: int | None = None,
                 popularity_weight: float | None = None):
        self.id = "MCH_" + str(new_uuid())[:8]
        if is_fake:
            self.name = fake.company() + " " + fake.company_suffix()
            # Fake merchants often use vague MCCs like 5999 (Misc Retail)
            self.mcc = "5999"
        else:
            self.name = fake.company()
            self.mcc = random.choice([
                "5411", "5812", "5999", "5732", "5311", "5541", "5912",
                "6012", "6051", "7372", "7399", "4829", "7995", "4900", "4111", "5045",
            ])
        self.popularity_rank = popularity_rank
        self.popularity_weight = popularity_weight
            
    def to_dict(self):
        return {
            "merchant_id": self.id,
            "merchant_name": self.name,
            "mcc": self.mcc,
            "popularity_rank": self.popularity_rank,
            "popularity_weight": self.popularity_weight,
        }

def generate_merchant_pool(size: int = 100, zipf_exponent: float = 1.2) -> list[Merchant]:
    """Create merchants ranked by popularity with normalized Zipf weights."""
    if size <= 0:
        return []
    probabilities = generate_zipf_frequency(size, a=zipf_exponent)
    return [
        Merchant(popularity_rank=rank, popularity_weight=float(probabilities[rank - 1]))
        for rank in range(1, size + 1)
    ]
