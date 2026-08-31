"""Provenance-aware comparison of simulated and reference transaction data."""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import jensenshannon


CANONICAL_COLUMNS = [
    "timestamp", "amount", "payment_rail", "sender_id", "receiver_id",
    "sender_account", "receiver_account", "sender_device_fingerprint",
    "status", "is_fraud", "fraud_campaign_id",
]


def _empty_column(frame: pd.DataFrame, name: str):
    if name not in frame:
        frame[name] = np.nan


def _to_boolean(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return bool(value)


def standardize_transactions(frame: pd.DataFrame, adapter: str = "native") -> pd.DataFrame:
    """Map supported public/reference schemas into the project schema.

    Supported adapters: native, paysim, banksim, ieee_cis and ulb_creditcard.
    Missing concepts
    remain null so the report says "unavailable" instead of inventing values.
    """
    source = frame.copy()
    adapter = adapter.lower()
    required_columns = {
        "paysim": {"step", "type", "amount", "nameOrig", "nameDest", "isFraud"},
        "banksim": {"step", "category", "amount", "customer", "merchant", "fraud"},
        "ieee_cis": {"TransactionDT", "TransactionAmt", "ProductCD", "isFraud"},
        "ulb_creditcard": {"Time", "Amount", "Class"},
    }
    missing = required_columns.get(adapter, set()) - set(source.columns)
    if missing:
        raise ValueError(
            f"{adapter} reference is missing required columns: {', '.join(sorted(missing))}"
        )
    if adapter == "native":
        normalized = source
    elif adapter == "paysim":
        normalized = pd.DataFrame(index=source.index)
        normalized["timestamp"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(
            pd.to_numeric(source.get("step"), errors="coerce"), unit="h"
        )
        normalized["amount"] = source.get("amount")
        normalized["payment_rail"] = source.get("type").map({
            "PAYMENT": "CARD_CNP", "TRANSFER": "RTP", "CASH_OUT": "ATM",
            "CASH_IN": "CASH", "DEBIT": "ACH",
        })
        normalized["sender_id"] = source.get("nameOrig")
        normalized["receiver_id"] = source.get("nameDest")
        normalized["sender_account"] = source.get("nameOrig")
        normalized["receiver_account"] = source.get("nameDest")
        normalized["is_fraud"] = source.get("isFraud")
    elif adapter == "banksim":
        normalized = pd.DataFrame(index=source.index)
        normalized["timestamp"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(
            pd.to_numeric(source.get("step"), errors="coerce"), unit="D"
        )
        normalized["amount"] = source.get("amount")
        normalized["payment_rail"] = source.get("category")
        normalized["sender_id"] = source.get("customer")
        normalized["receiver_id"] = source.get("merchant")
        normalized["receiver_account"] = source.get("merchant")
        normalized["is_fraud"] = source.get("fraud")
    elif adapter == "ieee_cis":
        normalized = pd.DataFrame(index=source.index)
        normalized["timestamp"] = pd.Timestamp("2017-12-01") + pd.to_timedelta(
            pd.to_numeric(source.get("TransactionDT"), errors="coerce"), unit="s"
        )
        normalized["amount"] = source.get("TransactionAmt")
        normalized["payment_rail"] = source.get("ProductCD")
        normalized["sender_account"] = source.get("card1")
        normalized["sender_id"] = source.get("card1")
        normalized["receiver_id"] = source.get("addr1")
        normalized["sender_device_fingerprint"] = source.get("DeviceInfo")
        normalized["is_fraud"] = source.get("isFraud")
    elif adapter == "ulb_creditcard":
        normalized = pd.DataFrame(index=source.index)
        # OpenML 1597 exposes elapsed seconds but not the actual calendar date.
        # An arbitrary epoch preserves hour/inter-arrival shape without claiming
        # knowledge of the confidential transaction dates.
        normalized["timestamp"] = pd.Timestamp("2013-09-01") + pd.to_timedelta(
            pd.to_numeric(source.get("Time"), errors="coerce"), unit="s"
        )
        normalized["amount"] = source.get("Amount")
        normalized["is_fraud"] = source.get("Class")
    else:
        raise ValueError(f"Unsupported reference adapter: {adapter}")

    for column in CANONICAL_COLUMNS:
        _empty_column(normalized, column)
    normalized = normalized[CANONICAL_COLUMNS].copy()
    timestamp_present = int(normalized["timestamp"].notna().sum())
    normalized["timestamp"] = pd.to_datetime(
        normalized["timestamp"], format="mixed", errors="coerce", utc=True
    ).dt.tz_convert(None)
    timestamp_parsed = int(normalized["timestamp"].notna().sum())
    normalized.attrs["timestamp_parse_audit"] = {
        "source_non_null": timestamp_present,
        "parsed": timestamp_parsed,
        "coverage": timestamp_parsed / max(1, timestamp_present),
        "minimum_required": 0.9999,
        "passed": timestamp_present == 0 or timestamp_parsed / timestamp_present >= 0.9999,
    }
    normalized["amount"] = pd.to_numeric(normalized["amount"], errors="coerce")
    normalized["is_fraud"] = normalized["is_fraud"].map(_to_boolean)
    return normalized


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Content fingerprint used to reject self-comparisons after standardization."""
    comparable = frame[CANONICAL_COLUMNS].copy().astype("string").fillna("<NA>")
    row_hashes = np.sort(pd.util.hash_pandas_object(comparable, index=False).to_numpy())
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def _clean_numeric(values: Iterable) -> np.ndarray:
    result = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    return result[np.isfinite(result)]


def distribution_distances(
    simulated: Iterable,
    reference: Iterable,
    histogram_smoothing_sigma: float = 0.0,
) -> dict | None:
    """KS, Wasserstein and histogram Jensen-Shannon divergence."""
    sim = _clean_numeric(simulated)
    ref = _clean_numeric(reference)
    if len(sim) < 2 or len(ref) < 2:
        return None
    combined = np.concatenate([sim, ref])
    if np.min(combined) == np.max(combined):
        js_divergence = 0.0
    else:
        edges = np.unique(np.quantile(combined, np.linspace(0, 1, 51)))
        if len(edges) < 3:
            edges = np.linspace(np.min(combined), np.max(combined), 3)
        sim_hist, _ = np.histogram(sim, bins=edges)
        ref_hist, _ = np.histogram(ref, bins=edges)
        if histogram_smoothing_sigma > 0:
            # Profiled references and live simulations can have different time
            # resolutions (for example 1/180 vs 1/30 events/day). A small,
            # declared kernel prevents bin-boundary artifacts from dominating
            # JS while KS and Wasserstein remain completely unsmoothed.
            sim_hist = gaussian_filter1d(
                sim_hist.astype(float), histogram_smoothing_sigma
            )
            ref_hist = gaussian_filter1d(
                ref_hist.astype(float), histogram_smoothing_sigma
            )
        epsilon = 1e-12
        js_divergence = float(jensenshannon(
            sim_hist + epsilon, ref_hist + epsilon, base=2
        ) ** 2)
    ks = stats.ks_2samp(sim, ref)
    wasserstein = float(stats.wasserstein_distance(sim, ref))
    reference_iqr = float(np.quantile(ref, .75) - np.quantile(ref, .25))
    reference_range = float(np.max(ref) - np.min(ref))
    # Raw Wasserstein units cannot share one gate across dollars, seconds and
    # frequencies. IQR normalization makes the declared gate dimensionless;
    # the range fallback handles sparse/binary references whose IQR is zero.
    scale = reference_iqr or reference_range or float(np.std(ref)) or 1.0
    return {
        "simulated_n": int(len(sim)),
        "reference_n": int(len(ref)),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "wasserstein_distance": wasserstein,
        "normalized_wasserstein_distance": wasserstein / scale,
        "wasserstein_reference_scale": scale,
        "jensen_shannon_divergence": js_divergence,
        "js_histogram_smoothing_sigma": float(histogram_smoothing_sigma),
    }


def _group_frequencies(frame: pd.DataFrame, column: str) -> np.ndarray:
    usable = frame.dropna(subset=[column])
    return usable.groupby(column).size().to_numpy(dtype=float) if len(usable) else np.array([])


def _interarrival_seconds(frame: pd.DataFrame) -> np.ndarray:
    usable = frame.dropna(subset=["sender_id", "timestamp"]).sort_values(["sender_id", "timestamp"])
    return _clean_numeric(usable.groupby("sender_id")["timestamp"].diff().dt.total_seconds())


def _campaign_durations(frame: pd.DataFrame) -> np.ndarray:
    usable = frame.dropna(subset=["fraud_campaign_id", "timestamp"])
    if usable.empty:
        return np.array([])
    duration = usable.groupby("fraud_campaign_id")["timestamp"].agg(lambda values: (
        values.max() - values.min()
    ).total_seconds())
    return _clean_numeric(duration)


def _merchant_shares(frame: pd.DataFrame) -> np.ndarray:
    frequencies = _group_frequencies(frame, "receiver_id")
    return np.sort(frequencies / frequencies.sum())[::-1] if frequencies.size else frequencies


def _status_failure(frame: pd.DataFrame) -> np.ndarray:
    status = frame["status"].dropna().astype(str).str.upper()
    return status.isin(["DECLINED", "REVERSED"]).astype(int).to_numpy()


def compare_transaction_data(simulated: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Compare every defensible common dimension; unavailable fields are explicit."""
    if dataset_fingerprint(simulated) == dataset_fingerprint(reference):
        raise ValueError("Reference and simulated datasets are identical; self-comparison is invalid")

    dimensions = {
        "amount_overall": (np.log1p(simulated["amount"].clip(lower=0)),
                           np.log1p(reference["amount"].clip(lower=0))),
        "hour_of_day": (simulated["timestamp"].dt.hour, reference["timestamp"].dt.hour),
        "weekday": (simulated["timestamp"].dt.weekday, reference["timestamp"].dt.weekday),
        "customer_transaction_frequency": (_group_frequencies(simulated, "sender_id"),
                                            _group_frequencies(reference, "sender_id")),
        "merchant_concentration": (_merchant_shares(simulated), _merchant_shares(reference)),
        "fraud_rate": (simulated["is_fraud"].dropna().astype(int),
                       reference["is_fraud"].dropna().astype(int)),
        "campaign_duration_seconds": (_campaign_durations(simulated), _campaign_durations(reference)),
        "customer_interarrival_seconds": (_interarrival_seconds(simulated), _interarrival_seconds(reference)),
        "decline_or_reversal_rate": (_status_failure(simulated), _status_failure(reference)),
        "account_reuse_frequency": (_group_frequencies(simulated, "sender_account"),
                                    _group_frequencies(reference, "sender_account")),
        "receiver_account_reuse_frequency": (_group_frequencies(simulated, "receiver_account"),
                                             _group_frequencies(reference, "receiver_account")),
        "device_reuse_frequency": (_group_frequencies(simulated, "sender_device_fingerprint"),
                                   _group_frequencies(reference, "sender_device_fingerprint")),
    }
    common_rails = sorted(
        set(simulated["payment_rail"].dropna().astype(str))
        & set(reference["payment_rail"].dropna().astype(str))
    )
    if not common_rails:
        dimensions["amount_by_rail"] = (np.array([]), np.array([]))
    for rail in common_rails:
        sim_amount = simulated.loc[simulated["payment_rail"].astype(str) == rail, "amount"]
        ref_amount = reference.loc[reference["payment_rail"].astype(str) == rail, "amount"]
        dimensions[f"amount_by_rail:{rail}"] = (np.log1p(sim_amount.clip(lower=0)),
                                                 np.log1p(ref_amount.clip(lower=0)))

    rows = []
    for dimension, (sim_values, ref_values) in dimensions.items():
        distances = distribution_distances(sim_values, ref_values)
        if distances is None:
            rows.append({
                "dimension": dimension, "available": False,
                "reason": "missing or insufficient field in one dataset",
                "simulated_n": len(_clean_numeric(sim_values)),
                "reference_n": len(_clean_numeric(ref_values)),
                "ks_statistic": np.nan, "ks_pvalue": np.nan,
                "wasserstein_distance": np.nan,
                "normalized_wasserstein_distance": np.nan,
                "wasserstein_reference_scale": np.nan,
                "jensen_shannon_divergence": np.nan,
            })
        else:
            rows.append({"dimension": dimension, "available": True, "reason": "", **distances})
    return pd.DataFrame(rows)
