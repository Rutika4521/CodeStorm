import uuid
from faker import Faker

fake = Faker()

class Merchant:
    def __init__(self, is_fake: bool = False):
        self.id = "MCH_" + str(uuid.uuid4())[:8]
        if is_fake:
            self.name = fake.company() + " " + fake.company_suffix()
            # Fake merchants often use vague MCCs like 5999 (Misc Retail)
            self.mcc = "5999"
        else:
            self.name = fake.company()
            self.mcc = str(fake.random_int(min=5000, max=5999))
            
    def to_dict(self):
        return {
            "merchant_id": self.id,
            "merchant_name": self.name,
            "mcc": self.mcc
        }

def generate_merchant_pool(size: int = 100) -> list[Merchant]:
    return [Merchant() for _ in range(size)]
