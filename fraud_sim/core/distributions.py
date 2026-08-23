import numpy as np

def generate_lognormal_amount(mean_amount: float = 50.0, sigma: float = 1.0) -> float:
    """
    Generates a realistic transaction amount using a log-normal distribution.
    Real payment amounts are heavily right-skewed.
    """
    # Convert desired mean to underlying log-normal parameters
    # E[X] = exp(mu + sigma^2 / 2) -> mu = ln(E[X]) - sigma^2 / 2
    mu = np.log(mean_amount) - (sigma**2) / 2
    amount = np.random.lognormal(mean=mu, sigma=sigma)
    return round(amount, 2)

def generate_wire_amount() -> float:
    """Wire transfers have a much higher average amount."""
    return generate_lognormal_amount(mean_amount=5000.0, sigma=1.5)

def generate_retail_amount(mean_amount: float = 65.0, sigma: float = 1.2) -> float:
    """Retail purchases are typically smaller."""
    return generate_lognormal_amount(mean_amount=mean_amount, sigma=sigma)

def generate_zipf_frequency(n: int, a: float = 1.2) -> np.ndarray:
    """
    Generates probabilities for N items following a Zipf distribution.
    Useful for modeling merchant popularity (a few merchants get most volume).
    """
    ranks = np.arange(1, n + 1)
    probabilities = 1.0 / (ranks ** a)
    probabilities /= probabilities.sum()
    return probabilities
