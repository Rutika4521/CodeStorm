import datetime
import random
import numpy as np

# Piecewise-constant hourly intensity curves. Values are relative rates and are
# normalized over the requested simulation window by the NHPP sampler.
HOURLY_INTENSITY = {
    "retail": [0.10, 0.07, 0.05, 0.04, 0.04, 0.06, 0.12, 0.25, 0.50, 0.80, 1.05, 1.25,
               1.45, 1.30, 1.15, 1.10, 1.20, 1.45, 1.55, 1.35, 1.00, 0.65, 0.35, 0.18],
    "payroll": [0.02, 0.02, 0.02, 0.02, 0.03, 0.06, 0.18, 0.55, 1.50, 2.00, 1.70, 1.25,
                0.90, 0.70, 0.55, 0.40, 0.25, 0.12, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02],
    "b2b": [0.01, 0.01, 0.01, 0.01, 0.01, 0.03, 0.10, 0.35, 1.00, 1.45, 1.55, 1.50,
            1.15, 1.35, 1.45, 1.20, 0.80, 0.30, 0.10, 0.04, 0.02, 0.01, 0.01, 0.01],
    "card_present": [0.02, 0.01, 0.01, 0.01, 0.01, 0.03, 0.08, 0.20, 0.50, 0.85, 1.10, 1.30,
                     1.45, 1.35, 1.20, 1.20, 1.35, 1.55, 1.65, 1.45, 1.05, 0.55, 0.20, 0.07],
    "ecommerce": [0.55, 0.38, 0.28, 0.22, 0.20, 0.24, 0.35, 0.52, 0.70, 0.82, 0.90, 0.95,
                  1.00, 1.02, 1.05, 1.10, 1.20, 1.38, 1.60, 1.80, 1.95, 1.85, 1.45, 0.92],
}

WEEKDAY_MULTIPLIERS = {
    "retail": [0.90, 0.92, 0.95, 1.00, 1.18, 1.35, 1.20],
    "payroll": [1.25, 1.10, 1.00, 1.05, 1.35, 0.15, 0.10],
    "b2b": [1.10, 1.08, 1.05, 1.08, 0.95, 0.12, 0.08],
    "card_present": [0.88, 0.90, 0.92, 1.00, 1.22, 1.45, 1.25],
    "ecommerce": [0.95, 0.95, 0.98, 1.00, 1.10, 1.25, 1.30],
}


def _thanksgiving(year: int) -> datetime.date:
    day = datetime.date(year, 11, 1)
    return day + datetime.timedelta(days=(3 - day.weekday()) % 7 + 21)


def holiday_multiplier(moment: datetime.datetime, profile: str) -> float:
    """Return deterministic US-market holiday/holiday-season intensity."""
    day = moment.date()
    fixed_holiday = (day.month, day.day) in {(1, 1), (7, 4), (12, 25)}
    black_friday = day == _thanksgiving(day.year) + datetime.timedelta(days=1)
    december_peak = day.month == 12 and 15 <= day.day <= 24
    if profile in {"retail", "card_present", "ecommerce"}:
        if black_friday:
            return 2.0 if profile == "ecommerce" else 1.75
        if december_peak:
            return 1.45 if profile == "ecommerce" else 1.30
        return 0.85 if fixed_holiday else 1.0
    if fixed_holiday:
        return 0.12
    # Payroll settlement often accelerates immediately before major holidays.
    if profile == "payroll" and day.month == 12 and 20 <= day.day <= 24:
        return 1.35
    return 1.0


def temporal_intensity(moment: datetime.datetime, profile: str = "retail") -> float:
    """Relative intensity at a moment for a declared payment profile."""
    if profile not in HOURLY_INTENSITY:
        raise ValueError(f"Unknown temporal profile: {profile}")
    return (HOURLY_INTENSITY[profile][moment.hour]
            * WEEKDAY_MULTIPLIERS[profile][moment.weekday()]
            * holiday_multiplier(moment, profile))


def _hour_bins(start_date: datetime.datetime, end_date: datetime.datetime):
    cursor = start_date
    while cursor < end_date:
        next_hour = cursor.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
        stop = min(next_hour, end_date)
        midpoint = cursor + (stop - cursor) / 2
        yield cursor, stop, midpoint
        cursor = stop


def generate_nonhomogeneous_poisson_arrivals(
    start_date: datetime.datetime,
    end_date: datetime.datetime,
    expected_events: float,
    profile: str = "retail",
) -> list[datetime.datetime]:
    """Sample arrivals from an hourly piecewise-constant NHPP.

    ``expected_events`` is the expected total count over the whole window; the
    realized count is deliberately Poisson-random rather than forced to match it.
    """
    if expected_events <= 0 or end_date <= start_date:
        return []
    bins = list(_hour_bins(start_date, end_date))
    raw = np.asarray([
        temporal_intensity(midpoint, profile) * ((stop - start).total_seconds() / 3600.0)
        for start, stop, midpoint in bins
    ], dtype=float)
    if raw.sum() <= 0:
        return []
    lambdas = expected_events * raw / raw.sum()
    counts = np.random.poisson(lambdas)
    arrivals = []
    for (start, stop, _), count in zip(bins, counts):
        width = (stop - start).total_seconds()
        arrivals.extend(start + datetime.timedelta(seconds=random.random() * width)
                        for _ in range(int(count)))
    arrivals.sort()
    return arrivals

def generate_timestamp(start_date: datetime.datetime, end_date: datetime.datetime,
                       business_hours_only: bool = False,
                       profile: str = "retail") -> datetime.datetime:
    """
    Generate one intensity-weighted timestamp between the bounds.

    This compatibility helper is used by fraud agents. Legitimate volume uses
    ``generate_nonhomogeneous_poisson_arrivals`` so its count is also Poisson.
    """
    time_diff = end_date - start_date
    if time_diff.total_seconds() <= 0:
        return start_date  # guard: inverted or zero-width window
    chosen_profile = "b2b" if business_hours_only else profile
    bins = list(_hour_bins(start_date, end_date))
    weights = [temporal_intensity(midpoint, chosen_profile) * (stop - start).total_seconds()
               for start, stop, midpoint in bins]
    start, stop, _ = random.choices(bins, weights=weights, k=1)[0]
    return start + datetime.timedelta(seconds=random.random() * (stop - start).total_seconds())

def add_time_offset(base: datetime.datetime, min_seconds: int, max_seconds: int) -> datetime.datetime:
    """Add a random offset to a timestamp."""
    offset = random.randint(min_seconds, max_seconds)
    return base + datetime.timedelta(seconds=offset)
