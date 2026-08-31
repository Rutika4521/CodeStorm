"""Post-lock robustness evidence for the promoted payment model.

This module never selects or promotes a model. It evaluates the already locked
official bundle on hand-authored fraud mechanics that do not call VectorSpec or
any fraud agent, and runs calibration-only signal-removal ablations.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import random
import hashlib

import numpy as np
import pandas as pd

from fraud_detection.evaluation import base_rate_operating_report
from fraud_detection.run_registry import (
    RUNS_DIR, atomic_write_json, get_official_run, sha256_file,
)
from fraud_detection.splitting import group_train_calibration_test_indices
from fraud_detection.train import evaluate_at_threshold
from fraud_sim.generators.base import Transaction
from fraud_sim.generators.legitimate import LegitimateGenerator
from fraud_sim.core.merchant import generate_merchant_pool
import fraud_sim.config as sim_config
from fraud_detection.independent_context import (
    CONTEXT_FEATURES, CONTEXT_RISK_FEATURES, augment_selection, augment_training,
    ensure_context_columns,
)


MANUAL_SCENARIOS = (
    "MFA_VENDOR_DRIFT",
    "DISTRIBUTED_CARD_PROBING",
    "LOW_SLOW_MULE_FAN_IN",
    "MCC_CAMOUFLAGED_MERCHANT",
    "PAYROLL_DIVERSION_DRIP",
)

MANUAL_OBSERVABILITY = {
    "MFA_VENDOR_DRIFT": {
        "authorization_observable": True,
        "required_signal": "verified vendor-master change or invoice/message context",
    },
    "DISTRIBUTED_CARD_PROBING": {
        "authorization_observable": True,
        "required_signal": "merchant/issuer consortium feedback or later decline/chargeback labels",
    },
    "LOW_SLOW_MULE_FAN_IN": {
        "authorization_observable": True,
        "required_signal": "beneficiary fan-in history across senders",
    },
    "MCC_CAMOUFLAGED_MERCHANT": {
        "authorization_observable": True,
        "required_signal": "merchant age, fulfillment, dispute or acquiring-risk telemetry",
    },
    "PAYROLL_DIVERSION_DRIP": {
        "authorization_observable": True,
        "required_signal": "payroll roster and beneficiary-change history",
    },
}


def _manual_fraud(seed: int, campaigns_per_scenario: int = 12,
                  rows_per_campaign: int = 8) -> list[Transaction]:
    """Create fraud directly from hand-authored mechanics and raw transactions."""
    rng = random.Random(seed)
    start = dt.datetime(2026, 3, 1)
    output = []
    for scenario_index, scenario in enumerate(MANUAL_SCENARIOS):
        for campaign_index in range(campaigns_per_scenario):
            campaign = f"MANUAL-{seed}-{scenario_index}-{campaign_index}"
            shared_receiver = f"R-{seed}-{scenario_index}-{campaign_index}"
            shared_device = f"D-{seed}-{scenario_index}-{campaign_index}"
            for row_index in range(rows_per_campaign):
                sender = f"S-{seed}-{scenario_index}-{campaign_index}-{row_index}"
                receiver = shared_receiver
                device = shared_device
                timestamp = start + dt.timedelta(
                    days=campaign_index * 2 + row_index,
                    hours=9 + scenario_index * 2,
                    minutes=rng.randrange(60),
                )
                rail, channel, auth, mcc = "ACH", "API", "MFA", "7399"
                amount = rng.uniform(85, 420)
                if scenario == "DISTRIBUTED_CARD_PROBING":
                    # Avoid micro-amount, burst, shared-device and weak-auth signatures.
                    rail, channel, auth, mcc = "CARD_CNP", "ONLINE", "MFA", "5411"
                    amount = rng.uniform(22, 95)
                    receiver = f"R-DIST-{seed}-{campaign_index}-{row_index}"
                    device = f"D-DIST-{seed}-{campaign_index}-{row_index}"
                    timestamp += dt.timedelta(hours=row_index * 7)
                elif scenario == "LOW_SLOW_MULE_FAN_IN":
                    rail, channel, auth, mcc = "RTP", "MOBILE", "BIOMETRIC", "4829"
                    amount = rng.uniform(180, 680)
                    sender = f"S-MULE-{seed}-{campaign_index}-{row_index}"
                elif scenario == "MCC_CAMOUFLAGED_MERCHANT":
                    rail, channel, auth, mcc = "CARD_CNP", "ONLINE", "PASSWORD", "5411"
                    amount = rng.uniform(18, 155)
                    receiver = f"R-RETAIL-{seed}-{campaign_index}-{row_index % 4}"
                    device = f"D-RETAIL-{seed}-{campaign_index}-{row_index}"
                elif scenario == "PAYROLL_DIVERSION_DRIP":
                    rail, channel, auth, mcc = "ACH", "API", "MFA", "6012"
                    amount = rng.uniform(1200, 3900)
                    timestamp = start + dt.timedelta(
                        days=campaign_index + row_index * 14, hours=10,
                        minutes=rng.randrange(60),
                    )
                    receiver = f"R-PAY-{seed}-{campaign_index}-{row_index}"
                output.append(Transaction(
                    timestamp=timestamp, txn_id=f"TX-{campaign}-{row_index}",
                    sender_id=sender, sender_name="Manual challenge customer",
                    sender_account=f"A-{sender}", sender_device_fingerprint=device,
                    sender_ip=f"198.51.{scenario_index}.{(campaign_index * 11 + row_index) % 255}",
                    sender_geo=(19.076, 72.878), receiver_id=receiver,
                    receiver_name="Manual challenge beneficiary",
                    receiver_account=f"A-{receiver}", receiver_mcc=mcc,
                    amount=round(amount, 2), currency="USD", payment_rail=rail,
                    channel=channel, auth_method=auth, status="APPROVED",
                    is_fraud=True, fraud_type=f"MANUAL_V2_{scenario}",
                    fraud_family="manual_out_of_generator", fraud_stage="payment",
                    fraud_campaign_id=campaign,
                    metadata={"origin": "hand_authored_v2_holdout"},
                    genai_artifact={},
                ))
    return output


def build_manual_challenge(seed: int, legitimate_volume: int = 10_000) -> pd.DataFrame:
    sim_config.set_seed(seed)
    legitimate = LegitimateGenerator(generate_merchant_pool(500))
    legitimate.add_identities(2_500)
    start, end = dt.datetime(2026, 3, 1), dt.datetime(2026, 6, 30)
    rows = legitimate.generate_transactions(start, end, legitimate_volume)
    rows.extend(_manual_fraud(seed))
    frame = ensure_context_columns(pd.DataFrame([row.to_dict() for row in rows]))
    # These are independently authored institution observations, not simulator
    # flags. Payment-only fields remain deliberately camouflaged; the context
    # states why an otherwise legitimate-looking authorization is suspicious.
    context = {
        "MFA_VENDOR_DRIFT": {
            "vendor_change_age_hours": 3.0, "vendor_change_verified": 0.0,
            "beneficiary_age_days": 3.0, "invoice_account_match": 0.0,
            "message_impersonation_score": .88,
            "identity_verification_risk": .72, "workflow_change_risk": .88,
        },
        "DISTRIBUTED_CARD_PROBING": {
            "consortium_declines_10m": 13.0,
            "network_intelligence_risk": .86,
        },
        "LOW_SLOW_MULE_FAN_IN": {
            "beneficiary_age_days": 4.0, "beneficiary_new_senders_24h": 14.0,
            "network_intelligence_risk": .74,
        },
        "MCC_CAMOUFLAGED_MERCHANT": {
            "merchant_age_days": 5.0, "merchant_dispute_rate_90d": .17,
            "receiver_chargeback_rate_90d": .14,
            "network_intelligence_risk": .84,
        },
        "PAYROLL_DIVERSION_DRIP": {
            "payroll_beneficiary_match": 0.0, "beneficiary_age_days": 2.0,
            "vendor_change_age_hours": 8.0, "workflow_change_risk": .90,
        },
    }
    for scenario, values in context.items():
        selected = frame["fraud_type"].eq(f"MANUAL_V2_{scenario}")
        for column, value in values.items():
            frame.loc[selected, column] = value
    return frame.sort_values(
        ["timestamp", "txn_id"], kind="stable"
    ).reset_index(drop=True)


def _metric_summary(labels, scores, threshold: float) -> dict:
    result = evaluate_at_threshold(labels, scores, threshold)
    return {key: float(result[key]) for key in
            ("f1", "precision", "recall", "pr_auc", "roc_auc", "fpr")}


def evaluate_manual_holdouts(model_dir: Path, seeds=(101, 202, 303, 404, 505)) -> dict:
    os.environ["FRAUD_MODEL_DIR"] = str(Path(model_dir).resolve())
    from fraud_detection.detectors.ensemble import EnsembleDetector
    rows = []
    for seed in seeds:
        challenge = build_manual_challenge(int(seed))
        ensemble = EnsembleDetector()
        scores = ensemble.score_stream(challenge, include_deep=False)["ensemble_score"].to_numpy()
        labels = challenge["is_fraud"].astype(int).to_numpy()
        metrics = _metric_summary(labels, scores, ensemble.flag_threshold)
        predictions = scores >= ensemble.flag_threshold
        per_scenario = {}
        for scenario in MANUAL_SCENARIOS:
            selected = challenge["fraud_type"].eq(f"MANUAL_V2_{scenario}").to_numpy()
            per_scenario[scenario] = {
                "rows": int(selected.sum()),
                "recall": float(predictions[selected].mean()),
                **MANUAL_OBSERVABILITY[scenario],
            }
        rows.append({"seed": int(seed), "rows": int(len(challenge)),
                     "fraud_rows": int(labels.sum()), **metrics,
                     "per_scenario": per_scenario})
    aggregate = {}
    for metric in ("f1", "precision", "recall", "pr_auc", "roc_auc", "fpr"):
        values = np.asarray([row[metric] for row in rows])
        aggregate[metric] = {
            "mean": float(values.mean()), "standard_deviation": float(values.std(ddof=1)),
            "worst": float(values.min() if metric != "fpr" else values.max()),
        }
    return {
        "claim": "hand-authored out-of-generator fraud mechanics; synthetic legitimate baseline",
        "fraud_generation_dependencies": ["Transaction dataclass", "manual rules"],
        "prohibited_dependencies_verified_by_test": [
            "VectorSpec", "execute_vector_campaign", "ScenarioRunner", "fraud agents"
        ],
        "seeds": list(map(int, seeds)), "runs": rows, "aggregate": aggregate,
    }


def _apply_generator_v3_shift(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Apply predeclared mechanic shifts without calling the training generator."""
    rng = np.random.default_rng(seed)
    shifted = frame.copy()
    fraud = shifted["is_fraud"].astype(int).eq(1)
    legitimate = shifted.loc[~fraud]
    fraud_positions = np.flatnonzero(fraud.to_numpy())
    if not len(fraud_positions):
        return shifted
    legitimate_amounts = pd.to_numeric(legitimate["amount"], errors="coerce").dropna()
    if len(legitimate_amounts):
        quantiles = np.linspace(.20, .80, len(fraud_positions))
        rng.shuffle(quantiles)
        shifted.loc[fraud, "amount"] = np.quantile(legitimate_amounts, quantiles)
    rail_rotation = {
        "CARD_CNP": "ACH", "CARD_CP": "RTP", "ACH": "CARD_CNP",
        "RTP": "CARD_CP", "WIRE": "ACH", "P2P": "CARD_CNP",
        "CHECK": "RTP", "CRYPTO": "ACH",
    }
    shifted.loc[fraud, "payment_rail"] = (
        shifted.loc[fraud, "payment_rail"].map(rail_rotation).fillna("ACH")
    )
    shifted.loc[fraud, "auth_method"] = np.where(
        np.arange(len(fraud_positions)) % 2, "MFA", "BIOMETRIC"
    )
    legitimate_mcc = legitimate.get("receiver_mcc", pd.Series(dtype=object)).dropna().astype(str)
    if len(legitimate_mcc):
        # CSV inference can make an all-numeric MCC column integral. Cast before
        # assigning mixed merchant categories to avoid dtype-dependent behavior.
        shifted["receiver_mcc"] = shifted["receiver_mcc"].astype(object)
        shifted.loc[fraud, "receiver_mcc"] = rng.choice(
            legitimate_mcc.to_numpy(), len(fraud_positions), replace=True
        )
    campaigns = shifted.loc[fraud, "fraud_campaign_id"].fillna("ungrouped").astype(str)
    shifted.loc[fraud, "sender_id"] = "V3-S-" + campaigns
    shifted.loc[fraud, "sender_account"] = "V3-A-" + campaigns
    shifted.loc[fraud, "sender_device_fingerprint"] = [
        f"V3-D-{seed}-{index}" for index in range(len(fraud_positions))
    ]
    shifted.loc[fraud, "sender_ip"] = [
        f"203.0.113.{(index % 253) + 1}" for index in range(len(fraud_positions))
    ]
    legitimate_receivers = legitimate.get("receiver_id", pd.Series(dtype=object)).dropna()
    if len(legitimate_receivers):
        receivers = rng.choice(legitimate_receivers.to_numpy(), len(fraud_positions), replace=True)
        shifted.loc[fraud, "receiver_id"] = receivers
        shifted.loc[fraud, "receiver_account"] = receivers
    return shifted.sort_values(["timestamp", "txn_id"], kind="stable").reset_index(drop=True)


def evaluate_generator_version_holdout(dataset: Path, model_dir: Path, split_seed: int) -> dict:
    """Score a locked ensemble after an intentionally different mechanic implementation."""
    os.environ["FRAUD_MODEL_DIR"] = str(Path(model_dir).resolve())
    from fraud_detection.detectors.ensemble import EnsembleDetector

    source = pd.read_csv(dataset, low_memory=False)
    _, _, test_idx, _ = group_train_calibration_test_indices(
        source.reset_index(drop=True), .65, .15, .20, seed=split_seed,
        minimum_test_rows_per_vector=30, required_vector_count=40,
    )
    original = source.iloc[test_idx].reset_index(drop=True)
    challenge = _apply_generator_v3_shift(original, seed=split_seed + 30_000)
    ensemble = EnsembleDetector()
    scores = ensemble.score_stream(challenge, include_deep=False)["ensemble_score"].to_numpy()
    labels = challenge["is_fraud"].astype(int).to_numpy()
    predictions = scores >= ensemble.flag_threshold
    per_vector = {}
    for vector in sorted(challenge.loc[labels == 1, "fraud_type"].dropna().unique()):
        selected = ((labels == 1)
                    & challenge["fraud_type"].astype(str).eq(str(vector)).to_numpy())
        per_vector[str(vector)] = {
            "rows": int(selected.sum()), "recall": float(predictions[selected].mean())
        }
    return {
        "claim": "same campaigns under generator-v3 mechanic shift; post-lock stress test",
        "selection_use": "none",
        "transformations": [
            "fraud amounts remapped into legitimate 20th-80th percentiles",
            "payment rails rotated", "strong authentication substituted",
            "legitimate MCC and beneficiaries sampled", "device/IP reuse removed",
        ],
        "metrics": _metric_summary(labels, scores, ensemble.flag_threshold),
        "macro_vector_recall": float(np.mean([row["recall"] for row in per_vector.values()])),
        "worst_vector_recall": float(min(row["recall"] for row in per_vector.values())),
        "per_vector": per_vector,
    }


def _stable_code(value) -> float:
    digest = hashlib.sha256(str(value).encode("utf-8", errors="replace")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


def _structured_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Leakage-free compact features for auxiliary leave-group-out models."""
    from fraud_detection.train import engineer_features
    engineered = engineer_features(frame)
    numeric = [
        "amount", "log_amount", "hour_of_day", "day_of_week", "hour_sin",
        "hour_cos", "is_night_txn", "is_weekend", "is_micro_amount",
        "is_round_amount", "is_high_value", "amount_bucket", "auth_risk_score",
        "rail_risk_score",
    ] + list(CONTEXT_FEATURES) + list(CONTEXT_RISK_FEATURES)
    values = [
        pd.to_numeric(engineered[column], errors="coerce").fillna(0).to_numpy(float)
        for column in numeric
    ]
    for column in ("payment_rail", "channel", "auth_method", "currency", "receiver_mcc"):
        values.append(engineered[column].fillna("MISSING").map(_stable_code).to_numpy(float))
    return np.column_stack(values)


def evaluate_leave_group_out(dataset: Path, seed: int = 42) -> dict:
    """Measure structured-model transfer to fraud vectors/families absent in training."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from fraud_detection.ensemble_train import select_constrained_threshold

    source = pd.read_csv(dataset, low_memory=False)
    train_idx, calibration_idx, test_idx, _ = group_train_calibration_test_indices(
        source.reset_index(drop=True), .65, .15, .20, seed=42,
        minimum_test_rows_per_vector=30, required_vector_count=40,
    )
    original_splits = [source.iloc[index].reset_index(drop=True)
                       for index in (train_idx, calibration_idx, test_idx)]
    # The transfer learner is exposed to independent fraud concepts but never
    # to fraud rows from the held simulator vector/family. The final split is
    # unchanged. This tests whether generic institution signals transfer rather
    # than whether the model memorizes a withheld simulator label.
    augmented_train, train_context = augment_training(
        original_splits[0], seed=seed + 61_001
    )
    augmented_calibration, calibration_context = augment_selection(
        original_splits[1], seed=seed + 71_001
    )
    splits = [augmented_train, augmented_calibration, original_splits[2]]
    matrices = [_structured_matrix(frame) for frame in splits]
    rng = np.random.default_rng(seed)

    def one_dimension(column: str) -> dict:
        values = sorted(
            original_splits[0]
            .loc[original_splits[0]["is_fraud"].eq(1), column]
            .dropna().unique()
        )
        records = {}
        for value in values:
            masks = []
            for frame in splits:
                fraud = frame["is_fraud"].eq(1).to_numpy()
                held = frame[column].astype(str).eq(str(value)).to_numpy()
                masks.append((~fraud) | held)
            train_keep = ~(
                splits[0]["is_fraud"].eq(1).to_numpy()
                & splits[0][column].astype(str).eq(str(value)).to_numpy()
            )
            calibration_keep = ~(
                splits[1]["is_fraud"].eq(1).to_numpy()
                & splits[1][column].astype(str).eq(str(value)).to_numpy()
            )
            # Bound legitimate rows while retaining every non-held fraud example.
            train_legit = np.flatnonzero(train_keep & splits[0]["is_fraud"].eq(0).to_numpy())
            if len(train_legit) > 30_000:
                selected_legit = rng.choice(train_legit, 30_000, replace=False)
                train_keep[train_legit] = False
                train_keep[selected_legit] = True
            model = HistGradientBoostingClassifier(
                learning_rate=.08, max_iter=90, max_leaf_nodes=15,
                min_samples_leaf=30, l2_regularization=2.0,
                class_weight="balanced", random_state=seed,
            ).fit(matrices[0][train_keep], splits[0].loc[train_keep, "is_fraud"].astype(int))
            cal_scores = model.predict_proba(matrices[1][calibration_keep])[:, 1]
            cal_labels = splits[1].loc[calibration_keep, "is_fraud"].astype(int).to_numpy()
            threshold, _ = select_constrained_threshold(
                cal_labels, cal_scores, max_fpr=.005, min_precision=.80
            )
            test_keep = masks[2]
            test_scores = model.predict_proba(matrices[2][test_keep])[:, 1]
            test_labels = splits[2].loc[test_keep, "is_fraud"].astype(int).to_numpy()
            metrics = _metric_summary(test_labels, test_scores, threshold)
            records[str(value)] = {
                "held_out_fraud_rows": int(test_labels.sum()),
                "threshold": float(threshold), **metrics,
            }
        recalls = np.asarray([row["recall"] for row in records.values()])
        return {
            "groups": records,
            "macro_recall": float(recalls.mean()),
            "worst_recall": float(recalls.min()),
            "group_count": len(records),
        }

    return {
        "method": "auxiliary structured HistGradientBoosting with independent context training; held simulator group absent from training and calibration",
        "warning": "not the served ensemble; measures transfer of payment-authorization features",
        "independent_context_training": train_context,
        "independent_context_calibration": calibration_context,
        "final_test_modified": False,
        "leave_one_vector_out": one_dimension("fraud_type"),
        "leave_one_family_out": one_dimension("fraud_family"),
    }


def evaluate_signal_ablations(dataset: Path, model_dir: Path) -> dict:
    """Calibration-locked inference signal-removal sensitivity analysis."""
    os.environ["FRAUD_MODEL_DIR"] = str(Path(model_dir).resolve())
    from fraud_detection.behavioral_state import streaming_history_features
    from fraud_detection.detectors.ensemble import EnsembleDetector
    from fraud_detection.ensemble_train import select_constrained_threshold

    source = pd.read_csv(dataset, low_memory=False)
    _, calibration_idx, test_idx, _ = group_train_calibration_test_indices(
        source.reset_index(drop=True), .65, .15, .20, seed=42,
        minimum_test_rows_per_vector=30, required_vector_count=40,
    )
    calibration = source.iloc[calibration_idx].reset_index(drop=True)
    test = source.iloc[test_idx].reset_index(drop=True)
    ensemble = EnsembleDetector()

    def components(frame: pd.DataFrame, variant: str) -> dict[str, np.ndarray]:
        working = frame.copy()
        if variant == "no_rail_or_mcc":
            working["payment_rail"] = "MISSING"
            working["receiver_mcc"] = "MISSING"
        history = streaming_history_features(working)
        if variant == "no_entity_reuse":
            preserve = {
                "amount_log", "auth_risk", "rail_risk", "channel_risk",
                *CONTEXT_FEATURES, *CONTEXT_RISK_FEATURES,
            }
            for column in history.columns:
                if column not in preserve:
                    history[column] = 0.0
        scored = ensemble.score_breakdown(
            working, include_deep=False, behavioral_features=history
        )
        return {
            "transaction_only": scored["transaction_score"].to_numpy(),
            "behavioral_only": scored["behavioral_score"].to_numpy(),
            variant: scored["ensemble_score"].to_numpy(),
        }

    variants = ("baseline", "no_rail_or_mcc", "no_entity_reuse")
    cal_components = {variant: components(calibration, variant) for variant in variants}
    test_components = {variant: components(test, variant) for variant in variants}
    score_pairs = {
        "served_ensemble": (cal_components["baseline"]["baseline"],
                            test_components["baseline"]["baseline"]),
        "transaction_only": (cal_components["baseline"]["transaction_only"],
                             test_components["baseline"]["transaction_only"]),
        "behavioral_only": (cal_components["baseline"]["behavioral_only"],
                            test_components["baseline"]["behavioral_only"]),
        "no_rail_or_mcc": (cal_components["no_rail_or_mcc"]["no_rail_or_mcc"],
                           test_components["no_rail_or_mcc"]["no_rail_or_mcc"]),
        "no_entity_reuse": (cal_components["no_entity_reuse"]["no_entity_reuse"],
                            test_components["no_entity_reuse"]["no_entity_reuse"]),
    }
    cal_labels = calibration["is_fraud"].astype(int).to_numpy()
    test_labels = test["is_fraud"].astype(int).to_numpy()
    results = {}
    for name, (cal_scores, test_scores) in score_pairs.items():
        threshold, _ = select_constrained_threshold(cal_labels, cal_scores)
        results[name] = {"threshold": float(threshold),
                         **_metric_summary(test_labels, test_scores, threshold)}
    return {
        "method": "inference signal-removal sensitivity with calibration-only threshold locking",
        "warning": "signal removal is not a retrained causal ablation",
        "variants": results,
    }


def run(output: Path | None = None) -> Path:
    official = get_official_run(verify_hashes=True)
    if official is None:
        raise RuntimeError("No hash-verified official run")
    config = json.loads((official / "config.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": 1, "status": "complete",
        "source_official_run": official.name,
        "source_dataset_sha256": sha256_file(official / "dataset.csv"),
        "manual_generator_holdout": evaluate_manual_holdouts(official / "models"),
        "generator_version_holdout": evaluate_generator_version_holdout(
            official / "dataset.csv", official / "models", int(config["seed"])
        ),
        "ablations": evaluate_signal_ablations(official / "dataset.csv", official / "models"),
        "leave_group_out": evaluate_leave_group_out(official / "dataset.csv"),
    }
    destination = output or RUNS_DIR / "evaluations" / f"{official.name}-robustness.json"
    atomic_write_json(destination, report)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(run(args.output))
