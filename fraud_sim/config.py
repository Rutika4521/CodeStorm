"""
Fraud Simulation Framework Global Configuration.
"""
import random
import numpy as np
import uuid
from faker import Faker

# Global seed for reproducibility
RANDOM_SEED = 42

def set_seed(seed: int = 42):
    global RANDOM_SEED
    RANDOM_SEED = seed
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)

def new_uuid() -> uuid.UUID:
    """Seed-controlled UUID for byte-reproducible simulation artifacts."""
    return uuid.UUID(int=random.getrandbits(128), version=4)

# Base configuration values
BASE_CURRENCY = "USD"
CHANNELS = ["ONLINE", "MOBILE", "BRANCH", "ATM", "PHONE", "API"]
PAYMENT_RAILS = ["WIRE", "ACH", "RTP", "CARD_CNP", "CARD_CP", "CHECK", "P2P", "CRYPTO"]
AUTH_METHODS = ["PASSWORD", "BIOMETRIC", "MFA", "VOICE", "NONE"]
STATUSES = ["APPROVED", "DECLINED", "PENDING", "REVERSED"]

# Default simulation parameters
DEFAULT_FRAUD_RATE = 0.02
DEFAULT_DURATION_DAYS = 30
