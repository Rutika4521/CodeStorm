"""Integrity and parity tests for out-of-simulator context hardening."""
import ast
import inspect

import numpy as np
import pandas as pd

import fraud_detection.independent_context as independent
from fraud_detection.behavioral_state import streaming_history_features
from fraud_detection.detectors.behavioral_detector import _history_features


def test_independent_generator_has_no_vector_or_agent_dependency() -> None:
    source = inspect.getsource(independent)
    tree = ast.parse(source)
    imports = {
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "fraud_sim.vector_specs" not in imports
    assert not any(name.startswith("fraud_sim.agents") for name in imports)
    called = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not {"ScenarioRunner", "execute_vector_campaign"} & called


def test_train_selection_audit_are_disjoint_and_audit_has_depth() -> None:
    train = independent.build_context_cohort(
        partition="train", seed=11, campaigns_per_scenario=3,
        rows_per_campaign=4, legitimate_rows=50,
    )
    selection = independent.build_context_cohort(
        partition="selection", seed=12, campaigns_per_scenario=3,
        rows_per_campaign=4, legitimate_rows=50,
    )
    audit = independent.build_context_cohort(
        partition="audit", seed=13, campaigns_per_scenario=3,
        rows_per_campaign=4, legitimate_rows=50,
    )
    for left, right in ((train, selection), (train, audit), (selection, audit)):
        assert set(left.txn_id).isdisjoint(right.txn_id)
        assert set(left.sender_id).isdisjoint(right.sender_id)
        assert set(left.fraud_campaign_id.dropna()).isdisjoint(
            right.fraud_campaign_id.dropna()
        )
    assert audit.loc[audit.is_fraud, "fraud_type"].nunique() == 7
    assert audit.loc[audit.is_fraud, "fraud_campaign_id"].nunique() == 21


def test_context_contains_hard_negatives_not_single_field_labels() -> None:
    frame = independent.build_context_cohort(
        partition="train", seed=21, campaigns_per_scenario=3,
        rows_per_campaign=4, legitimate_rows=200,
    )
    legitimate = frame.loc[~frame.is_fraud]
    assert (legitimate.vendor_change_age_hours < 24).any()
    assert (legitimate.consortium_declines_10m >= 4).any()
    assert (legitimate.invoice_account_match == 0).any()
    assert (legitimate.beneficiary_new_senders_24h >= 5).any()


def test_context_batch_stream_feature_parity() -> None:
    frame = independent.build_context_cohort(
        partition="audit", seed=31, campaigns_per_scenario=2,
        rows_per_campaign=3, legitimate_rows=60,
    )
    batch = _history_features(frame)
    stream = streaming_history_features(frame)
    assert list(batch.columns) == list(stream.columns)
    assert np.allclose(batch.to_numpy(), stream.to_numpy(), atol=1e-12)


def test_missing_context_uses_neutral_defaults() -> None:
    frame = pd.DataFrame([{
        "txn_id": "x", "timestamp": "2026-01-01T00:00:00",
        "sender_id": "s", "sender_account": "a", "receiver_id": "r",
        "amount": 10, "payment_rail": "ACH", "channel": "API",
        "auth_method": "MFA",
    }])
    features = streaming_history_features(frame)
    for name, expected in independent.CONTEXT_DEFAULTS.items():
        assert float(features.loc[0, name]) == float(expected)
