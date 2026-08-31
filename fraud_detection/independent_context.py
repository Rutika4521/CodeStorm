"""Independent institution-context training and audit cohorts.

This module intentionally does not import VectorSpec, ScenarioRunner or any
fraud agent. It models authorization-time signals supplied by bank systems:
vendor/payroll master data, beneficiary history, merchant/acquirer history,
consortium attempt velocity and raw-message verification outcomes.

Train, selection and audit partitions use disjoint seeds, campaign identities,
parameter ranges and scenario names. The audit partition is never returned by
``augment_training`` and must only be scored after the service is locked.
"""
from __future__ import annotations

import datetime as dt
import random
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


CONTEXT_FEATURES = (
    "vendor_change_age_hours",
    "vendor_change_verified",
    "payroll_beneficiary_match",
    "beneficiary_age_days",
    "beneficiary_new_senders_24h",
    "merchant_age_days",
    "merchant_dispute_rate_90d",
    "consortium_declines_10m",
    "invoice_account_match",
    "message_impersonation_score",
    "receiver_chargeback_rate_90d",
    "network_intelligence_risk",
    "identity_verification_risk",
    "workflow_change_risk",
)

CONTEXT_RISK_FEATURES = (
    "institution_context_risk_max",
    "institution_context_risk_mean",
    "institution_context_alert_count",
)

CONTEXT_DEFAULTS = {
    "vendor_change_age_hours": 8760.0,
    "vendor_change_verified": 1.0,
    "payroll_beneficiary_match": 1.0,
    "beneficiary_age_days": 365.0,
    "beneficiary_new_senders_24h": 0.0,
    "merchant_age_days": 730.0,
    "merchant_dispute_rate_90d": 0.005,
    "consortium_declines_10m": 0.0,
    "invoice_account_match": 1.0,
    "message_impersonation_score": 0.0,
    "receiver_chargeback_rate_90d": 0.005,
    "network_intelligence_risk": 0.02,
    "identity_verification_risk": 0.02,
    "workflow_change_risk": 0.02,
}

TRAIN_SCENARIOS = (
    "UNVERIFIED_SUPPLIER_CHANGE",
    "FEDERATED_AUTHORIZATION_PROBES",
    "NOVEL_BENEFICIARY_CONVERGENCE",
    "NEW_MERCHANT_DISPUTE_CLUSTER",
    "ROSTER_DESTINATION_EXCEPTION",
    "INVOICE_IDENTITY_CONFLICT",
    "RECEIVER_CHARGEBACK_CLUSTER",
)

AUDIT_SCENARIOS = (
    "VENDOR_MASTER_TAKEOVER",
    "CROSS_ISSUER_LOW_RATE_PROBING",
    "DORMANT_PAYEE_FAN_IN",
    "CAMOUFLAGED_ACQUIRING_ENTITY",
    "PAYROLL_FILE_DESTINATION_DRIFT",
    "MULTIMODAL_INVOICE_IMPERSONATION",
    "POST_SETTLEMENT_DISPUTE_RING",
)


def ensure_context_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with numeric, neutral context defaults."""
    result = frame.copy()
    for name, default in CONTEXT_DEFAULTS.items():
        if name not in result:
            result[name] = default
        result[name] = pd.to_numeric(result[name], errors="coerce").fillna(default)
    return result


def neutralize_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the predeclared legacy authorization-only baseline."""
    result = ensure_context_columns(frame)
    for name, default in CONTEXT_DEFAULTS.items():
        result[name] = float(default)
    return result


def context_risk_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize heterogeneous institution evidence onto comparable scales.

    This contains no labels or simulator identifiers. Multi-signal summaries
    let models learn that a coherent combination is stronger than an isolated
    hard-negative alert.
    """
    work = ensure_context_columns(frame)
    risks = pd.DataFrame({
        "vendor_change": (1.0 - work["vendor_change_verified"].clip(0, 1))
        * (1.0 - work["vendor_change_age_hours"].clip(0, 168) / 168),
        "payroll_change": 1.0 - work["payroll_beneficiary_match"].clip(0, 1),
        "new_beneficiary": np.maximum(
            1.0 - work["beneficiary_age_days"].clip(0, 30) / 30,
            work["beneficiary_new_senders_24h"].clip(0, 10) / 10,
        ),
        "merchant_history": np.maximum(
            1.0 - work["merchant_age_days"].clip(0, 60) / 60,
            work["merchant_dispute_rate_90d"].clip(0, .15) / .15,
        ),
        "consortium": work["consortium_declines_10m"].clip(0, 12) / 12,
        "invoice_message": np.maximum(
            1.0 - work["invoice_account_match"].clip(0, 1),
            work["message_impersonation_score"].clip(0, 1),
        ),
        "chargeback": work["receiver_chargeback_rate_90d"].clip(0, .15) / .15,
        "network": work["network_intelligence_risk"].clip(0, 1),
        "identity": work["identity_verification_risk"].clip(0, 1),
        "workflow": work["workflow_change_risk"].clip(0, 1),
    }, index=work.index)
    return pd.DataFrame({
        "institution_context_risk_max": risks.max(axis=1),
        "institution_context_risk_mean": risks.mean(axis=1),
        "institution_context_alert_count": (risks >= .5).sum(axis=1).astype(float),
    }, index=work.index)


def context_risk_summary(values: Mapping[str, object]) -> dict[str, float]:
    """Scalar equivalent used by the online behavioral state store."""
    def number(name: str) -> float:
        default = float(CONTEXT_DEFAULTS[name])
        try:
            value = float(values.get(name, default))
            return value if np.isfinite(value) else default
        except (TypeError, ValueError):
            return default

    def clipped(value: float, low: float = 0.0, high: float = 1.0) -> float:
        return min(high, max(low, value))

    risks = (
        (1.0 - clipped(number("vendor_change_verified")))
        * (1.0 - clipped(number("vendor_change_age_hours"), 0, 168) / 168),
        1.0 - clipped(number("payroll_beneficiary_match")),
        max(1.0 - clipped(number("beneficiary_age_days"), 0, 30) / 30,
            clipped(number("beneficiary_new_senders_24h"), 0, 10) / 10),
        max(1.0 - clipped(number("merchant_age_days"), 0, 60) / 60,
            clipped(number("merchant_dispute_rate_90d"), 0, .15) / .15),
        clipped(number("consortium_declines_10m"), 0, 12) / 12,
        max(1.0 - clipped(number("invoice_account_match")),
            clipped(number("message_impersonation_score"))),
        clipped(number("receiver_chargeback_rate_90d"), 0, .15) / .15,
        clipped(number("network_intelligence_risk")),
        clipped(number("identity_verification_risk")),
        clipped(number("workflow_change_risk")),
    )
    return {
        "institution_context_risk_max": max(risks),
        "institution_context_risk_mean": sum(risks) / len(risks),
        "institution_context_alert_count": float(sum(risk >= .5 for risk in risks)),
    }


def _base_record(rng: random.Random, timestamp: dt.datetime, index: int,
                 prefix: str, fraud: bool) -> dict:
    rail = rng.choice(("ACH", "WIRE", "RTP", "CARD_CNP", "CARD_CP"))
    channel = rng.choice(("API", "ONLINE", "MOBILE", "POS"))
    sender = f"{prefix}-S-{index}"
    receiver = f"{prefix}-R-{index % 211}"
    row = {
        "txn_id": f"{prefix}-TX-{index}", "timestamp": timestamp.isoformat(),
        "sender_id": sender, "sender_name": "Independent cohort customer",
        "sender_account": f"{prefix}-A-{index}",
        "sender_device_fingerprint": f"{prefix}-D-{index % 503}",
        "sender_ip": f"198.18.{(index // 251) % 250}.{index % 251 + 1}",
        "sender_geo": "(19.076, 72.878)", "receiver_id": receiver,
        "receiver_name": "Independent cohort beneficiary",
        "receiver_account": f"{prefix}-RA-{index % 211}",
        "receiver_mcc": rng.choice(("5411", "5999", "6012", "7399", "4829")),
        "amount": round(rng.lognormvariate(5.6, 1.0), 2), "currency": "USD",
        "payment_rail": rail, "channel": channel,
        "auth_method": rng.choice(("MFA", "BIOMETRIC", "PASSWORD")),
        "status": "APPROVED", "is_fraud": fraud,
        "fraud_type": None, "fraud_family": None, "fraud_stage": None,
        "fraud_campaign_id": None, "metadata": "", "genai_artifact": "",
        **CONTEXT_DEFAULTS,
    }
    return row


def _legitimate_rows(seed: int, count: int, prefix: str,
                     start: dt.datetime) -> list[dict]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        row = _base_record(
            rng, start + dt.timedelta(seconds=index * 97), index, prefix, False
        )
        row.update({
            "vendor_change_age_hours": max(.25, rng.lognormvariate(7.1, 1.0)),
            "beneficiary_age_days": max(.25, rng.lognormvariate(5.7, 1.0)),
            "merchant_age_days": max(.25, rng.lognormvariate(6.4, .85)),
            "merchant_dispute_rate_90d": min(.3, rng.betavariate(1.2, 90)),
            "consortium_declines_10m": float(np_rng.poisson(.08)),
            "message_impersonation_score": rng.betavariate(1.0, 16.0),
            "receiver_chargeback_rate_90d": min(.3, rng.betavariate(1.1, 100)),
            "beneficiary_new_senders_24h": float(np_rng.poisson(.12)),
            "network_intelligence_risk": rng.betavariate(1.0, 28.0),
            "identity_verification_risk": rng.betavariate(1.0, 32.0),
            "workflow_change_risk": rng.betavariate(1.0, 28.0),
        })
        # Persistent identities and devices teach the behavioral model normal
        # repeat-customer history instead of an all-first-transaction baseline.
        sender_slot = index % max(100, count // 4)
        receiver_slot = rng.randrange(max(50, count // 12))
        row.update(
            sender_id=f"{prefix}-S-{sender_slot}",
            sender_account=f"{prefix}-A-{sender_slot}",
            sender_device_fingerprint=f"{prefix}-D-{sender_slot}",
            sender_ip=f"198.18.{(sender_slot // 251) % 250}.{sender_slot % 251 + 1}",
            receiver_id=f"{prefix}-R-{receiver_slot}",
            receiver_account=f"{prefix}-RA-{receiver_slot}",
        )
        # Hard negatives ensure no single suspicious field acts as a label.
        case = index % 17
        if case == 0:
            row.update(vendor_change_age_hours=rng.uniform(.25, 24),
                       vendor_change_verified=1.0, invoice_account_match=1.0)
        elif case == 1:
            row.update(merchant_age_days=rng.uniform(1, 14),
                       merchant_dispute_rate_90d=rng.uniform(0, .015))
        elif case == 2:
            row.update(consortium_declines_10m=float(rng.randint(4, 10)),
                       auth_method="MFA", merchant_age_days=1500.0)
        elif case == 3:
            row.update(payroll_beneficiary_match=0.0,
                       vendor_change_verified=1.0, beneficiary_age_days=900.0)
        elif case == 4:
            row.update(invoice_account_match=0.0,
                       message_impersonation_score=rng.uniform(0, .12),
                       vendor_change_verified=1.0)
        elif case == 5:
            row.update(beneficiary_new_senders_24h=float(rng.randint(5, 12)),
                       beneficiary_age_days=1200.0,
                       receiver_chargeback_rate_90d=.002)
        elif case == 6:
            row.update(network_intelligence_risk=rng.uniform(.55, .85),
                       merchant_age_days=1800.0, vendor_change_verified=1.0)
        elif case == 7:
            row.update(identity_verification_risk=rng.uniform(.55, .85),
                       auth_method="MFA", beneficiary_age_days=1200.0)
        elif case == 8:
            row.update(workflow_change_risk=rng.uniform(.55, .85),
                       vendor_change_verified=1.0, invoice_account_match=1.0)
        rows.append(row)
    return rows


def _apply_scenario(row: dict, scenario: str, rng: random.Random,
                    row_index: int, audit: bool) -> None:
    # Audit ranges deliberately differ from training ranges while retaining the
    # institution-observable concept that makes the fraud identifiable.
    if scenario in {"UNVERIFIED_SUPPLIER_CHANGE", "VENDOR_MASTER_TAKEOVER"}:
        row.update(payment_rail=rng.choice(("ACH", "WIRE")), auth_method="MFA",
                   vendor_change_age_hours=rng.uniform(.25, 8 if audit else 18),
                   vendor_change_verified=0.0, beneficiary_age_days=rng.uniform(.5, 9),
                   invoice_account_match=0.0,
                   message_impersonation_score=rng.uniform(.58 if audit else .68, .98),
                   workflow_change_risk=rng.uniform(.62, .94))
    elif scenario in {"FEDERATED_AUTHORIZATION_PROBES", "CROSS_ISSUER_LOW_RATE_PROBING"}:
        row.update(payment_rail="CARD_CNP", channel="ONLINE", auth_method="MFA",
                   amount=round(rng.uniform(18 if audit else 8, 140), 2),
                   consortium_declines_10m=float(rng.randint(7 if audit else 9, 24)),
                   merchant_age_days=rng.uniform(400, 2200),
                   network_intelligence_risk=rng.uniform(.62, .94))
    elif scenario in {"NOVEL_BENEFICIARY_CONVERGENCE", "DORMANT_PAYEE_FAN_IN"}:
        row.update(payment_rail=rng.choice(("RTP", "ACH")), auth_method="BIOMETRIC",
                   beneficiary_age_days=rng.uniform(.25, 8),
                   beneficiary_new_senders_24h=float(rng.randint(7, 22)),
                   amount=round(rng.uniform(120, 1100), 2),
                   network_intelligence_risk=rng.uniform(.55, .90))
    elif scenario in {"NEW_MERCHANT_DISPUTE_CLUSTER", "CAMOUFLAGED_ACQUIRING_ENTITY"}:
        row.update(payment_rail="CARD_CNP", channel="ONLINE",
                   merchant_age_days=rng.uniform(.5, 12),
                   merchant_dispute_rate_90d=rng.uniform(.10, .28),
                   receiver_chargeback_rate_90d=rng.uniform(.08, .22),
                   network_intelligence_risk=rng.uniform(.58, .92))
    elif scenario in {"ROSTER_DESTINATION_EXCEPTION", "PAYROLL_FILE_DESTINATION_DRIFT"}:
        row.update(payment_rail="ACH", channel="API", auth_method="MFA",
                   payroll_beneficiary_match=0.0,
                   beneficiary_age_days=rng.uniform(.25, 6),
                   vendor_change_age_hours=rng.uniform(.5, 24),
                   amount=round(rng.uniform(900, 5200), 2),
                   workflow_change_risk=rng.uniform(.65, .96))
    elif scenario in {"INVOICE_IDENTITY_CONFLICT", "MULTIMODAL_INVOICE_IMPERSONATION"}:
        row.update(payment_rail=rng.choice(("ACH", "WIRE")), auth_method="MFA",
                   invoice_account_match=0.0, vendor_change_verified=0.0,
                   message_impersonation_score=rng.uniform(.72, .99),
                   amount=round(rng.uniform(1400, 60000), 2),
                   identity_verification_risk=rng.uniform(.55, .88),
                   workflow_change_risk=rng.uniform(.65, .96))
    elif scenario in {"RECEIVER_CHARGEBACK_CLUSTER", "POST_SETTLEMENT_DISPUTE_RING"}:
        row.update(payment_rail="CARD_CNP", channel="ONLINE", auth_method="MFA",
                   receiver_chargeback_rate_90d=rng.uniform(.13, .32),
                   merchant_dispute_rate_90d=rng.uniform(.10, .27),
                   merchant_age_days=rng.uniform(25, 240),
                   network_intelligence_risk=rng.uniform(.60, .94))
    else:  # pragma: no cover - registry invariant
        raise ValueError(f"unknown independent scenario: {scenario}")


def build_context_cohort(*, partition: str, seed: int,
                         campaigns_per_scenario: int,
                         rows_per_campaign: int = 8,
                         legitimate_rows: int = 6000) -> pd.DataFrame:
    """Build a disjoint independent cohort for train, selection or audit."""
    if partition not in {"train", "selection", "audit"}:
        raise ValueError("partition must be train, selection or audit")
    audit = partition == "audit"
    scenarios: Iterable[str] = AUDIT_SCENARIOS if audit else TRAIN_SCENARIOS
    prefix = f"CTX-{partition.upper()}-{seed}"
    start = dt.datetime(2026, 7 if not audit else 11, 1)
    rows = _legitimate_rows(seed, legitimate_rows, prefix, start)
    rng = random.Random(seed + 7_919)
    offset = len(rows)
    for scenario_index, scenario in enumerate(scenarios):
        for campaign_index in range(campaigns_per_scenario):
            campaign = f"{prefix}-C-{scenario_index}-{campaign_index}"
            receiver = f"{prefix}-RISK-R-{scenario_index}-{campaign_index}"
            for row_index in range(rows_per_campaign):
                index = offset + len(rows) - legitimate_rows
                timestamp = start + dt.timedelta(
                    days=campaign_index * 2 + row_index,
                    hours=8 + scenario_index, minutes=rng.randrange(60),
                )
                row = _base_record(rng, timestamp, index, prefix, True)
                row.update(
                    receiver_id=receiver, receiver_account=f"A-{receiver}",
                    fraud_type=f"INDEPENDENT_{partition.upper()}_{scenario}",
                    fraud_family="independent_context_audit" if audit else "independent_context_training",
                    fraud_stage="authorization", fraud_campaign_id=campaign,
                )
                _apply_scenario(row, scenario, rng, row_index, audit)
                # Most development examples deliberately borrow a legitimate
                # payment surface. This counterfactual objective prevents rail,
                # MCC, amount or authentication from dominating institution
                # context. Audit mechanics keep their independently authored
                # surfaces and are never used for selection.
                if not audit and row_index % 4 != 0:
                    row.update(
                        payment_rail=rng.choice((
                            "ACH", "WIRE", "RTP", "CARD_CNP", "CARD_CP", "P2P"
                        )),
                        channel=rng.choice(("API", "ONLINE", "MOBILE", "POS")),
                        auth_method=rng.choice(("MFA", "BIOMETRIC", "PASSWORD")),
                        receiver_mcc=rng.choice(("5411", "5999", "6012", "7399", "4829")),
                        amount=round(rng.lognormvariate(5.6, 1.0), 2),
                    )
                # Do not let the behavioral model depend on one convenient
                # topology. Cross-issuer probes, camouflaged merchants and
                # payroll drift deliberately rotate local entities; their
                # detectability must come from consortium/master-data context.
                if scenario in {
                    "FEDERATED_AUTHORIZATION_PROBES", "CROSS_ISSUER_LOW_RATE_PROBING",
                    "NEW_MERCHANT_DISPUTE_CLUSTER", "CAMOUFLAGED_ACQUIRING_ENTITY",
                    "ROSTER_DESTINATION_EXCEPTION", "PAYROLL_FILE_DESTINATION_DRIFT",
                }:
                    rotated = f"{prefix}-ROT-R-{scenario_index}-{campaign_index}-{row_index}"
                    row["receiver_id"] = rotated
                    row["receiver_account"] = f"A-{rotated}"
                    row["sender_device_fingerprint"] = (
                        f"{prefix}-ROT-D-{scenario_index}-{campaign_index}-{row_index}"
                    )
                elif not audit and row_index % 4 != 0:
                    # Counterfactual rows also remove local entity reuse; their
                    # positive evidence must be the multi-field context itself.
                    row["receiver_id"] = f"{prefix}-CF-R-{scenario_index}-{campaign_index}-{row_index}"
                    row["receiver_account"] = f"A-{row['receiver_id']}"
                    row["sender_device_fingerprint"] = (
                        f"{prefix}-CF-D-{scenario_index}-{campaign_index}-{row_index}"
                    )
                rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["timestamp", "txn_id"], kind="stable"
    ).reset_index(drop=True)


def augment_training(frame: pd.DataFrame, *, seed: int = 61_001) -> tuple[pd.DataFrame, dict]:
    """Append independent training mechanics; never returns audit rows."""
    base = ensure_context_columns(frame)
    independent = build_context_cohort(
        partition="train", seed=seed, campaigns_per_scenario=30,
        rows_per_campaign=8, legitimate_rows=6000,
    )
    combined = pd.concat([base, independent], ignore_index=True, sort=False)
    return combined, {
        "source": "hand-coded institution-context mechanics (no VectorSpec or fraud agents)",
        "base_rows": int(len(base)), "independent_rows": int(len(independent)),
        "independent_fraud_rows": int(independent["is_fraud"].sum()),
        "scenario_count": len(TRAIN_SCENARIOS), "audit_rows_consumed": 0,
    }


def augment_selection(frame: pd.DataFrame, *, seed: int = 71_001) -> tuple[pd.DataFrame, dict]:
    """Append an independent selection cohort disjoint from train and audit."""
    base = ensure_context_columns(frame)
    independent = build_context_cohort(
        partition="selection", seed=seed, campaigns_per_scenario=10,
        rows_per_campaign=8, legitimate_rows=2500,
    )
    combined = pd.concat([base, independent], ignore_index=True, sort=False)
    return combined, {
        "base_rows": int(len(base)), "independent_rows": int(len(independent)),
        "independent_fraud_rows": int(independent["is_fraud"].sum()),
        "scenario_count": len(TRAIN_SCENARIOS), "audit_rows_consumed": 0,
    }
