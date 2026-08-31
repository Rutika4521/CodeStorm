import random

def luhn_checksum(card_number: str) -> str:
    """Calculate the Luhn checksum digit for a given card number prefix."""
    def digits_of(n):
        return [int(d) for d in str(n)]
    
    digits = digits_of(card_number)
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]
    
    checksum = 0
    checksum += sum(odd_digits)
    for d in even_digits:
        checksum += sum(digits_of(d * 2))
        
    return str((10 - (checksum % 10)) % 10)

def generate_card_number(bin_prefix: str = "4", length: int = 16) -> str:
    """
    Generates a Luhn-valid card number starting with the given BIN prefix.
    """
    num_random_digits = length - len(bin_prefix) - 1
    random_digits = "".join([str(random.randint(0, 9)) for _ in range(num_random_digits)])
    prefix_and_random = bin_prefix + random_digits
    check_digit = luhn_checksum(prefix_and_random)
    return prefix_and_random + check_digit

def mask_card(card_number: str) -> str:
    """Returns a masked card number e.g., ****-****-****-1234"""
    if len(card_number) < 4:
        return card_number
    return f"****-****-****-{card_number[-4:]}"
