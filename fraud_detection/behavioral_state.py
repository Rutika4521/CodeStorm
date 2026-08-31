"""Online point-in-time state for behavioral payment features.

The batch evaluator and the payment API must see the same history semantics.
This module provides a small in-memory implementation for the demo and a
protocol that can be backed by Redis or an institution feature store.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import threading
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.independent_context import (
    CONTEXT_DEFAULTS, CONTEXT_FEATURES, CONTEXT_RISK_FEATURES,
    context_risk_summary,
)


FEATURE_COLUMNS = (
    "amount_log", "auth_risk", "rail_risk", "channel_risk",
    "seconds_since_sender_txn", "sender_age_seconds", "device_age_seconds",
    "ip_age_seconds", "receiver_age_seconds", "sender_prior_txn_count",
    "device_prior_txn_count", "ip_prior_txn_count", "receiver_prior_txn_count",
    "sender_velocity_1m", "sender_velocity_10m", "device_velocity_10m",
    "ip_velocity_10m", "receiver_velocity_10m", "receiver_velocity_1h",
    "device_account_diversity", "ip_account_diversity",
    "receiver_sender_diversity", "sender_receiver_diversity",
    "amount_sender_zscore",
) + tuple(CONTEXT_FEATURES) + tuple(CONTEXT_RISK_FEATURES)


class BehavioralStateError(ValueError):
    """Base error for invalid online history updates."""


class OutOfOrderTransactionError(BehavioralStateError):
    """Raised when an entity event arrives earlier than committed history."""


@dataclass
class FeatureResult:
    features: pd.DataFrame
    transaction_key: str
    duplicate: bool = False
    committed: bool = False


class BehavioralStateStore(ABC):
    """Interface implemented by online behavioral feature stores."""

    @abstractmethod
    def features_for(self, transaction: dict[str, Any], *, update: bool = True) -> FeatureResult:
        """Return pre-transaction features and optionally commit the event."""

    @abstractmethod
    def reset(self) -> None:
        """Remove all online state."""


@dataclass
class _EntityState:
    count: int = 0
    first_seen: pd.Timestamp | None = None
    last_seen: pd.Timestamp | None = None
    recent: deque[pd.Timestamp] = field(default_factory=deque)
    related: set[str] = field(default_factory=set)


@dataclass
class _AmountState:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def zscore(self, amount: float) -> float:
        if self.count == 0:
            return 0.0
        std = math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else 0.0
        return abs(amount - self.mean) / max(1.0, std)

    def update(self, amount: float) -> None:
        self.count += 1
        delta = amount - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (amount - self.mean)


def _identifier(transaction: dict[str, Any], field_name: str) -> str | None:
    value = transaction.get(field_name)
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _transaction_key(transaction: dict[str, Any]) -> str:
    supplied = transaction.get("txn_id", transaction.get("transaction_id"))
    if supplied is not None and str(supplied).strip():
        return str(supplied).strip()
    # Direct Python/UI callers remain supported. The authenticated API requires
    # txn_id, so this fallback is not used for production idempotency.
    payload = json.dumps(transaction, sort_keys=True, default=str, separators=(",", ":"))
    return "derived:" + hashlib.sha256(payload.encode()).hexdigest()


class InMemoryBehavioralStateStore(BehavioralStateStore):
    """Thread-safe demo state store with exact batch-feature semantics.

    A production adapter can implement the same interface with atomic Redis
    scripts or an online feature store. Events are rejected when they arrive
    before already committed history for any entity used by the transaction;
    silently accepting them would create features that cannot match event-time
    batch evaluation.
    """

    ENTITY_FIELDS = {
        "sender": "sender_id",
        "account": "sender_account",
        "device": "sender_device_fingerprint",
        "ip": "sender_ip",
        "receiver": "receiver_id",
    }

    def __init__(self):
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.RLock()):
            self._entities: dict[str, dict[str, _EntityState]] = {
                name: defaultdict(_EntityState) for name in self.ENTITY_FIELDS
            }
            self._sender_amount: dict[str, _AmountState] = defaultdict(_AmountState)
            self._committed: dict[str, pd.DataFrame] = {}

    @staticmethod
    def _timestamp(transaction: dict[str, Any]) -> pd.Timestamp:
        value = pd.to_datetime(transaction.get("timestamp"), format="mixed", errors="coerce")
        if pd.isna(value):
            raise BehavioralStateError("timestamp must be a valid ISO-8601 event time")
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return value

    @staticmethod
    def _risk_features(transaction: dict[str, Any], amount: float) -> dict[str, float]:
        auth = str(transaction.get("auth_method", "NONE")).upper()
        rail = str(transaction.get("payment_rail", "ACH")).upper()
        channel = str(transaction.get("channel", "ONLINE")).upper()
        result = {
            "amount_log": float(np.log1p(max(0.0, amount))),
            "auth_risk": float({"MFA": 0, "BIOMETRIC": 0, "OTP": 1, "PASSWORD": 1,
                                "PIN": 2, "NONE": 3}.get(auth, 1)),
            "rail_risk": float({"CRYPTO": 3, "P2P": 2, "RTP": 2, "CARD_CNP": 2,
                                "WIRE": 1, "CARD_CP": 0, "CARD_PRESENT": 0,
                                "ACH": 0}.get(rail, 1)),
            "channel_risk": float({"ONLINE": 2, "MOBILE": 2, "API": 2, "ATM": 1,
                                   "POS": 0, "BRANCH": 0}.get(channel, 1)),
        }
        for name, default in CONTEXT_DEFAULTS.items():
            try:
                result[name] = float(transaction.get(name, default))
            except (TypeError, ValueError):
                result[name] = float(default)
        result.update(context_risk_summary(result))
        return result

    @staticmethod
    def _age(state: _EntityState, timestamp: pd.Timestamp) -> float:
        if state.first_seen is None:
            return 0.0
        return float(np.clip((timestamp - state.first_seen).total_seconds(), 0, 31_536_000))

    @staticmethod
    def _velocity(state: _EntityState, timestamp: pd.Timestamp, seconds: int) -> float:
        cutoff = timestamp - pd.Timedelta(seconds=seconds)
        return float(sum(value >= cutoff for value in state.recent))

    def features_for(self, transaction: dict[str, Any], *, update: bool = True) -> FeatureResult:
        key = _transaction_key(transaction)
        with self._lock:
            cached = self._committed.get(key)
            if cached is not None:
                return FeatureResult(cached.copy(), key, duplicate=True, committed=False)

            timestamp = self._timestamp(transaction)
            identifiers = {
                name: _identifier(transaction, field_name)
                for name, field_name in self.ENTITY_FIELDS.items()
            }
            states = {
                name: self._entities[name][value] if value is not None else _EntityState()
                for name, value in identifiers.items()
            }
            out_of_order = [
                name for name, state in states.items()
                if state.last_seen is not None and timestamp < state.last_seen
            ]
            if out_of_order:
                raise OutOfOrderTransactionError(
                    "event time precedes committed history for: " + ", ".join(out_of_order)
                )

            try:
                amount = float(transaction.get("amount", 0) or 0)
            except (TypeError, ValueError):
                amount = 0.0
            sender = states["sender"]
            device = states["device"]
            ip = states["ip"]
            receiver = states["receiver"]
            sender_key = identifiers["sender"]
            account_key = identifiers["account"]
            receiver_key = identifiers["receiver"]
            amount_state = self._sender_amount[sender_key] if sender_key is not None else _AmountState()

            features = {
                **self._risk_features(transaction, amount),
                "seconds_since_sender_txn": (
                    86400.0 if sender.last_seen is None else
                    float(np.clip((timestamp - sender.last_seen).total_seconds(), 0, 86400))
                ),
                "sender_age_seconds": self._age(sender, timestamp),
                "device_age_seconds": self._age(device, timestamp),
                "ip_age_seconds": self._age(ip, timestamp),
                "receiver_age_seconds": self._age(receiver, timestamp),
                "sender_prior_txn_count": float(sender.count),
                "device_prior_txn_count": float(device.count),
                "ip_prior_txn_count": float(ip.count),
                "receiver_prior_txn_count": float(receiver.count),
                "sender_velocity_1m": self._velocity(sender, timestamp, 60),
                "sender_velocity_10m": self._velocity(sender, timestamp, 600),
                "device_velocity_10m": self._velocity(device, timestamp, 600),
                "ip_velocity_10m": self._velocity(ip, timestamp, 600),
                "receiver_velocity_10m": self._velocity(receiver, timestamp, 600),
                "receiver_velocity_1h": self._velocity(receiver, timestamp, 3600),
                "device_account_diversity": len(device.related) / max(1, device.count),
                "ip_account_diversity": len(ip.related) / max(1, ip.count),
                "receiver_sender_diversity": len(receiver.related) / max(1, receiver.count),
                "sender_receiver_diversity": len(sender.related) / max(1, sender.count),
                "amount_sender_zscore": amount_state.zscore(amount),
            }
            frame = pd.DataFrame([features], columns=FEATURE_COLUMNS).fillna(0.0)

            if update:
                for state in states.values():
                    if state.first_seen is None:
                        state.first_seen = timestamp
                    state.last_seen = timestamp
                    state.count += 1
                    state.recent.append(timestamp)
                    cutoff = timestamp - pd.Timedelta(hours=1)
                    while state.recent and state.recent[0] < cutoff:
                        state.recent.popleft()
                if account_key is not None:
                    device.related.add(account_key)
                    ip.related.add(account_key)
                if sender_key is not None:
                    receiver.related.add(sender_key)
                    amount_state.update(amount)
                if receiver_key is not None:
                    sender.related.add(receiver_key)
                self._committed[key] = frame.copy()
            return FeatureResult(frame, key, duplicate=False, committed=update)


def streaming_history_features(
    frame: pd.DataFrame, store: BehavioralStateStore | None = None
) -> pd.DataFrame:
    """Replay rows chronologically through the same state contract used live."""
    if frame.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=frame.index, dtype=float)
    state = store or InMemoryBehavioralStateStore()
    work = frame.reset_index(drop=True).copy()
    work["_original_index"] = np.arange(len(work))
    work["_event_time"] = pd.to_datetime(work.get("timestamp"), format="mixed", errors="coerce")
    work["_event_time"] = work["_event_time"].fillna(pd.Timestamp("1970-01-01"))
    work = work.sort_values(["_event_time", "_original_index"], kind="stable")
    rows: list[pd.DataFrame] = []
    positions: list[int] = []
    for record in work.drop(columns=["_event_time"]).to_dict("records"):
        position = int(record.pop("_original_index"))
        # Dataset txn_id values are unique. If an input lacks one, assign a
        # replay-only identity so identical legitimate payments are not deduped.
        if not str(record.get("txn_id", "")).strip():
            record["txn_id"] = f"replay:{position}"
        rows.append(state.features_for(record, update=True).features)
        positions.append(position)
    result = pd.concat(rows, ignore_index=True)
    result["_original_index"] = positions
    return (
        result.sort_values("_original_index").drop(columns="_original_index")
        .reset_index(drop=True)[list(FEATURE_COLUMNS)]
    )
