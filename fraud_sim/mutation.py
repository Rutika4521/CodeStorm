"""Connected red-team mutation policies for closed-loop adversarial generation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import datetime
import random
import statistics

import numpy as np


TRIGGER_REPLACEMENTS = {
    "urgent": "time-sensitive",
    "immediately": "after review",
    "wire": "payment",
    "verify": "review",
    "password": "account detail",
    "transfer now": "complete the payment",
}


@dataclass(frozen=True)
class MutationPolicy:
    intensity: int = 3
    target_vectors: tuple[str, ...] = ()
    amount_legitimate_blend: float = 0.35
    amount_variance_scale: float = 0.75
    timing_gap_scale: float = 2.0
    auth_mimic_probability: float = 0.60
    text_urgency_scale: float = 0.60
    account_age_shift_days: int = 90
    hop_count_delta: int = 1
    device_reuse_probability: float = 0.65
    ip_reuse_probability: float = 0.55
    content_paraphrase_strength: float = 0.55
    remove_trigger_phrases: bool = True
    detection_drivers: tuple[str, ...] = ("balanced",)

    def __post_init__(self):
        if not 1 <= self.intensity <= 5:
            raise ValueError("Mutation intensity must be between 1 and 5")
        for name in (
            "amount_legitimate_blend", "amount_variance_scale",
            "auth_mimic_probability", "text_urgency_scale",
            "device_reuse_probability", "ip_reuse_probability",
            "content_paraphrase_strength",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.timing_gap_scale < 1:
            raise ValueError("timing_gap_scale must be at least 1")

    @classmethod
    def from_intensity(cls, intensity: int, target_vectors=()):
        level = max(1, min(5, int(intensity)))
        fraction = level / 5
        return cls(
            intensity=level,
            target_vectors=tuple(target_vectors),
            amount_legitimate_blend=round(.12 + .58 * fraction, 3),
            amount_variance_scale=round(1 - .55 * fraction, 3),
            timing_gap_scale=round(1 + 3.5 * fraction, 3),
            auth_mimic_probability=round(.35 + .55 * fraction, 3),
            text_urgency_scale=round(1 - .72 * fraction, 3),
            account_age_shift_days=30 + 75 * level,
            hop_count_delta=max(1, round(level / 2)),
            device_reuse_probability=round(.40 + .10 * level, 3),
            ip_reuse_probability=round(.30 + .11 * level, 3),
            content_paraphrase_strength=round(.20 + .15 * level, 3),
            remove_trigger_phrases=level >= 2,
            detection_drivers=("ui_intensity",),
        )

    @classmethod
    def from_dict(cls, values: dict):
        values = dict(values)
        values["target_vectors"] = tuple(values.get("target_vectors", ()))
        values["detection_drivers"] = tuple(values.get("detection_drivers", ("balanced",)))
        return cls(**values)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["target_vectors"] = list(self.target_vectors)
        result["detection_drivers"] = list(self.detection_drivers)
        return result

    def applies_to(self, fraud_type: str | None) -> bool:
        return not self.target_vectors or fraud_type in self.target_vectors

    def adapt_to_detection_gaps(self, per_vector: dict) -> "MutationPolicy":
        """Translate missed-vector signals into detector-specific mutations."""
        from fraud_sim.vector_specs import VECTOR_SPECS

        scored = []
        for vector_id, metrics in per_vector.items():
            total = max(1, int(metrics.get("n_test_holdout", 0)))
            miss_rate = float(metrics.get("fn", 0)) / total
            if vector_id in VECTOR_SPECS:
                scored.append((miss_rate, vector_id, VECTOR_SPECS[vector_id]))
        if not scored:
            return self
        scored.sort(reverse=True, key=lambda item: item[0])
        selected = scored[:max(1, len(scored) // 4)]
        targets = self.target_vectors or tuple(vector_id for _, vector_id, _ in selected)
        words = " ".join(
            signal.lower() for _, _, spec in selected
            for signal in spec.expected_detection_signals
        )
        modalities = {spec.artifact.modality for _, _, spec in selected}
        drivers = []
        changes = {}
        if any(token in words for token in (
            "amount", "value", "large", "tiny", "threshold", "invoice", "deposit"
        )):
            drivers.append("amount_sensitive")
            changes.update(amount_legitimate_blend=min(.85, self.amount_legitimate_blend + .15),
                           amount_variance_scale=max(.25, self.amount_variance_scale - .15))
        if modalities & {"text", "email", "chat", "prompt", "document", "multimodal"}:
            drivers.append("content_sensitive")
            changes.update(text_urgency_scale=max(.10, self.text_urgency_scale - .20),
                           content_paraphrase_strength=min(1, self.content_paraphrase_strength + .20),
                           remove_trigger_phrases=True)
        if any(token in words for token in ("rapid", "burst", "velocity", "probe", "parallel", "timing")):
            drivers.append("velocity_sensitive")
            changes["timing_gap_scale"] = min(8, self.timing_gap_scale + 1.5)
        if any(token in words for token in ("graph", "shared", "reuse", "convergence", "multi-hop", "community")):
            drivers.append("graph_sensitive")
            changes.update(hop_count_delta=min(5, self.hop_count_delta + 1),
                           device_reuse_probability=max(.15, self.device_reuse_probability - .20),
                           ip_reuse_probability=max(.15, self.ip_reuse_probability - .20))
        return replace(
            self,
            target_vectors=tuple(targets),
            detection_drivers=tuple(drivers or ["balanced"]),
            **changes,
        )

    def parameter_comparison(self) -> list[dict]:
        return [
            {"Parameter": "Amount blend toward legitimate", "Before": 0.0,
             "After": self.amount_legitimate_blend},
            {"Parameter": "Amount variance multiplier", "Before": 1.0,
             "After": self.amount_variance_scale},
            {"Parameter": "Timing gap multiplier", "Before": 1.0,
             "After": self.timing_gap_scale},
            {"Parameter": "Legitimate-auth probability", "Before": 0.0,
             "After": self.auth_mimic_probability},
            {"Parameter": "Text urgency multiplier", "Before": 1.0,
             "After": self.text_urgency_scale},
            {"Parameter": "Account age shift (days)", "Before": 0,
             "After": self.account_age_shift_days},
            {"Parameter": "Additional graph hops", "Before": 0,
             "After": self.hop_count_delta},
            {"Parameter": "Device reuse probability", "Before": 1.0,
             "After": self.device_reuse_probability},
            {"Parameter": "IP reuse probability", "Before": 1.0,
             "After": self.ip_reuse_probability},
            {"Parameter": "Content paraphrase strength", "Before": 0.0,
             "After": self.content_paraphrase_strength},
        ]


def _paraphrase(content: str, policy: MutationPolicy) -> str:
    result = str(content or "")
    if policy.remove_trigger_phrases:
        for trigger, replacement in TRIGGER_REPLACEMENTS.items():
            result = result.replace(trigger, replacement).replace(trigger.title(), replacement.title())
    if policy.content_paraphrase_strength > .5:
        result = f"Routine context: {result} Please process after standard review."
    return result


def summarize_mutation_distribution(transactions) -> dict:
    fraud = [txn for txn in transactions if txn.is_fraud]
    if not fraud:
        return {"count": 0}
    amounts = [float(txn.amount) for txn in fraud]
    ordered = sorted(fraud, key=lambda txn: txn.timestamp or datetime.datetime.min)
    gaps = [
        (right.timestamp - left.timestamp).total_seconds()
        for left, right in zip(ordered, ordered[1:])
        if left.timestamp and right.timestamp
    ]
    urgencies = [float((txn.metadata or {}).get("text_urgency_score", 1.0)) for txn in fraud]
    ages = [float((txn.metadata or {}).get("account_age_days", 0)) for txn in fraud]
    hops = [float((txn.metadata or {}).get("effective_hop_count", 1)) for txn in fraud]
    return {
        "count": len(fraud),
        "amount_mean": float(np.mean(amounts)),
        "amount_std": float(np.std(amounts)),
        "median_interarrival_seconds": float(statistics.median(gaps)) if gaps else 0.0,
        "auth_distribution": dict(Counter(txn.auth_method for txn in fraud)),
        "text_urgency_mean": float(np.mean(urgencies)),
        "account_age_days_mean": float(np.mean(ages)),
        "effective_hop_count_mean": float(np.mean(hops)),
        "unique_device_ratio": len({txn.sender_device_fingerprint for txn in fraud}) / len(fraud),
        "unique_ip_ratio": len({txn.sender_ip for txn in fraud}) / len(fraud),
        "unique_receiver_ratio": len({txn.receiver_id for txn in fraud}) / len(fraud),
    }


def mutate_campaign(transactions, policy: MutationPolicy, legitimate_amount_mean: float,
                    end_date: datetime.datetime):
    """Apply a policy to actual transaction fields, returning new transactions."""
    if not transactions:
        return []
    ordered = sorted(transactions, key=lambda txn: txn.timestamp or datetime.datetime.min)
    applicable = [txn for txn in ordered if txn.is_fraud and policy.applies_to(txn.fraud_type)]
    if not applicable:
        return list(transactions)
    campaign_start = applicable[0].timestamp
    campaign_end = applicable[-1].timestamp
    effective_timing_scale = policy.timing_gap_scale
    if campaign_start and campaign_end and campaign_end > campaign_start:
        available_span = max(0.0, (end_date - campaign_start).total_seconds())
        original_span = (campaign_end - campaign_start).total_seconds()
        effective_timing_scale = max(1.0, min(
            policy.timing_gap_scale, available_span / original_span
        ))
    original_mean = float(np.mean([txn.amount for txn in applicable]))
    shared_device = applicable[0].sender_device_fingerprint
    shared_ip = applicable[0].sender_ip
    mutated = []
    applicable_index = 0
    for txn in ordered:
        if not txn.is_fraud or not policy.applies_to(txn.fraud_type):
            mutated.append(txn)
            continue
        deviation = (txn.amount - original_mean) * policy.amount_variance_scale
        shifted_mean = ((1 - policy.amount_legitimate_blend) * original_mean
                        + policy.amount_legitimate_blend * legitimate_amount_mean)
        amount = max(.01, shifted_mean + deviation)
        if campaign_start and txn.timestamp:
            timestamp = campaign_start + (txn.timestamp - campaign_start) * effective_timing_scale
        else:
            timestamp = txn.timestamp
        device = (shared_device if random.random() < policy.device_reuse_probability
                  else f"MUT_DEV_{txn.fraud_campaign_id}_{applicable_index}")
        ip = (shared_ip if random.random() < policy.ip_reuse_probability
              else f"172.16.{applicable_index % 255}.{(applicable_index * 19 + 1) % 255}")
        auth = (random.choice(["PASSWORD", "MFA", "BIOMETRIC", "PIN"])
                if random.random() < policy.auth_mimic_probability else txn.auth_method)
        metadata = dict(txn.metadata or {})
        metadata.update({
            "mutation_policy_applied": True,
            "mutation_intensity": policy.intensity,
            "mutation_detection_drivers": list(policy.detection_drivers),
            "text_urgency_score": policy.text_urgency_scale,
            "account_age_days": float(metadata.get("account_age_days", 0))
                                + policy.account_age_shift_days,
            "effective_hop_count": float(metadata.get("effective_hop_count", 1))
                                  + policy.hop_count_delta,
        })
        artifact = dict(txn.genai_artifact or {})
        artifact["content"] = _paraphrase(artifact.get("content", ""), policy)
        artifact["mutation_paraphrase_strength"] = policy.content_paraphrase_strength
        receiver_id = f"{txn.receiver_id}_HOP{applicable_index % (policy.hop_count_delta + 1)}"
        mutated.append(replace(
            txn, amount=round(amount, 2), timestamp=timestamp,
            auth_method=auth, sender_device_fingerprint=device, sender_ip=ip,
            receiver_id=receiver_id, receiver_account=f"ACCT_{receiver_id[-16:]}",
            metadata=metadata, genai_artifact=artifact,
        ))
        applicable_index += 1
    return mutated
