from fraud_sim.config import new_uuid
import random
from faker import Faker

fake = Faker()

class Identity:
    def __init__(self):
        self.id = str(new_uuid())
        self.name = fake.name()
        self.address = fake.address().replace('\n', ', ')
        self.email = fake.email()
        self.ip_address = fake.ipv4()
        self.device_fingerprint = fake.sha256()[:16]
        self.geo_lat = float(fake.latitude())
        self.geo_lon = float(fake.longitude())
        
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "ip": self.ip_address,
            "device": self.device_fingerprint,
            "geo": (self.geo_lat, self.geo_lon)
        }

def generate_identity() -> Identity:
    return Identity()

def generate_synthetic_identity_blend() -> Identity:
    """
    Simulates a synthetic identity that uses a mix of fake and realistic attributes.
    """
    ident = Identity()
    # In a real synthetic ID, the name might be fake but the SSN (not modeled here) is real.
    # We simulate this by giving it a highly generic name but distinct device footprint.
    ident.name = random.choice(["John Smith", "Maria Garcia", "David Johnson", "Michael Brown", "Sarah Williams"])
    return ident
