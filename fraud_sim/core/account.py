import random

def generate_routing_number() -> str:
    """
    Generate a structurally valid US ABA routing number.
    (Simplified for simulation purposes - valid length and checksum).
    """
    prefix = str(random.randint(1, 12)).zfill(2)
    middle = str(random.randint(0, 9999)).zfill(4)
    suffix = str(random.randint(0, 99)).zfill(2)
    
    # Calculate checksum digit
    base = prefix + middle + suffix
    digits = [int(d) for d in base]
    weights = [3, 7, 1, 3, 7, 1, 3, 7]
    
    checksum = sum(d * w for d, w in zip(digits, weights))
    check_digit = (10 - (checksum % 10)) % 10
    
    return base + str(check_digit)

def generate_account_number(length: int = 10) -> str:
    """Generate a random account number."""
    return "".join([str(random.randint(0, 9)) for _ in range(length)])

def mask_account(account_number: str) -> str:
    """Mask account number, leaving last 4 digits visible."""
    if len(account_number) <= 4:
        return account_number
    return "*" * (len(account_number) - 4) + account_number[-4:]
