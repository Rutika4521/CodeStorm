"""Statistical conformance checks for synthetic legitimate transactions.

These checks compare generated data with this simulator's declared reference
profiles. They are not a claim of validation against proprietary network data.
"""

from collections import Counter, defaultdict
import math

import numpy as np

from fraud_sim.core.temporal import HOURLY_INTENSITY


def _correlation(left, right) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def validate_statistical_shapes(transactions, expected_volume: int | None = None) -> dict:
    """Return metrics and explicit pass/fail checks for generated transactions."""
    legitimate = [transaction for transaction in transactions if not transaction.is_fraud]
    merchant_counts = Counter(transaction.receiver_id for transaction in legitimate)
    merchant_ranks = {}
    profile_hours = defaultdict(lambda: np.zeros(24, dtype=int))
    profile_weekdays = defaultdict(lambda: np.zeros(7, dtype=int))

    for transaction in legitimate:
        metadata = transaction.metadata or {}
        rank = metadata.get("merchant_popularity_rank")
        if rank is not None:
            merchant_ranks[transaction.receiver_id] = int(rank)
        profile = metadata.get("temporal_profile")
        if profile in HOURLY_INTENSITY and transaction.timestamp is not None:
            profile_hours[profile][transaction.timestamp.hour] += 1
            profile_weekdays[profile][transaction.timestamp.weekday()] += 1

    ranked_counts = sorted(
        ((merchant_ranks[merchant], count) for merchant, count in merchant_counts.items()
         if merchant in merchant_ranks),
        key=lambda pair: pair[0],
    )
    log_rank_count_correlation = _correlation(
        [math.log(rank) for rank, _ in ranked_counts],
        [math.log(count) for _, count in ranked_counts],
    ) if ranked_counts else 0.0

    merchant_count = max(merchant_ranks.values(), default=0)
    top_cutoff = max(1, math.ceil(merchant_count * 0.10))
    top_transactions = sum(count for rank, count in ranked_counts if rank <= top_cutoff)
    top_decile_share = top_transactions / len(legitimate) if legitimate else 0.0

    hourly_correlations = {}
    for profile, observed in profile_hours.items():
        hourly_correlations[profile] = _correlation(observed, HOURLY_INTENSITY[profile])

    b2b_weekday_total = profile_weekdays["b2b"].sum()
    b2b_weekday_share = (
        float(profile_weekdays["b2b"][:5].sum() / b2b_weekday_total)
        if b2b_weekday_total else 0.0
    )
    poisson_z_score = None
    if expected_volume and expected_volume > 0:
        poisson_z_score = float((len(legitimate) - expected_volume) / math.sqrt(expected_volume))

    checks = {
        "zipf_rank_frequency_decreases": log_rank_count_correlation <= -0.65,
        "zipf_top_decile_concentrated": top_decile_share >= 0.60,
        "all_hourly_profiles_match": (
            set(hourly_correlations) == set(HOURLY_INTENSITY)
            and all(value >= 0.80 for value in hourly_correlations.values())
        ),
        "b2b_is_weekday_concentrated": b2b_weekday_share >= 0.90,
        "poisson_count_within_4_sigma": (
            poisson_z_score is None or abs(poisson_z_score) <= 4.0
        ),
    }
    return {
        "reference": "declared_synthetic_profiles_v1",
        "external_reference_dataset": False,
        "legitimate_count": len(legitimate),
        "expected_volume": expected_volume,
        "poisson_z_score": poisson_z_score,
        "merchant_log_rank_count_correlation": log_rank_count_correlation,
        "merchant_top_decile_transaction_share": top_decile_share,
        "hourly_profile_correlations": hourly_correlations,
        "b2b_weekday_share": b2b_weekday_share,
        "checks": checks,
        "passed": all(checks.values()),
    }
