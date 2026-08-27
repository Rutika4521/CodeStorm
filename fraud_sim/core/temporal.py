import datetime
import random
import numpy as np

def generate_timestamp(start_date: datetime.datetime, end_date: datetime.datetime, business_hours_only: bool = False) -> datetime.datetime:
    """
    Generate a random timestamp between start_date and end_date.
    If business_hours_only is True, skews heavily towards 9 AM - 5 PM local time.
    """
    time_diff = end_date - start_date
    if time_diff.total_seconds() <= 0:
        return start_date  # guard: inverted or zero-width window
    random_seconds = random.randint(0, int(time_diff.total_seconds()))

    base_time = start_date + datetime.timedelta(seconds=random_seconds)
    
    if business_hours_only:
        # Simple skew: if outside 9-17, re-roll hours
        while base_time.hour < 9 or base_time.hour > 17:
            base_time = base_time.replace(hour=random.randint(9, 17))
            
    return base_time

def add_time_offset(base: datetime.datetime, min_seconds: int, max_seconds: int) -> datetime.datetime:
    """Add a random offset to a timestamp."""
    offset = random.randint(min_seconds, max_seconds)
    return base + datetime.timedelta(seconds=offset)
