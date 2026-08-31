"""Leakage-safe dataset splitting utilities.

Fraud rows are grouped by campaign so no campaign can appear on both sides of
an evaluation boundary. Legitimate rows are grouped by sender/customer so a
customer's normal history is not duplicated across train and test either.
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def build_evaluation_groups(df: pd.DataFrame) -> pd.Series:
    """Return a stable evaluation group for every transaction row.

    Priority:
      * fraud with a campaign id -> the complete fraud campaign;
      * otherwise -> the sender/customer history;
      * missing identifiers -> an isolated row group.

    Campaign and sender namespaces are deliberately distinct. This preserves
    multi-entity fraud campaigns while also preventing ordinary customer-history
    leakage among legitimate transactions.
    """
    result = []
    fraud = pd.to_numeric(
        df.get("is_fraud", pd.Series(0, index=df.index)), errors="coerce"
    ).fillna(0).astype(int)
    campaigns = df.get("fraud_campaign_id", pd.Series("", index=df.index))
    senders = df.get("sender_id", pd.Series("", index=df.index))

    for position, (is_fraud, campaign, sender) in enumerate(
        zip(fraud.to_numpy(), campaigns.to_numpy(), senders.to_numpy())
    ):
        campaign_text = "" if pd.isna(campaign) else str(campaign).strip()
        sender_text = "" if pd.isna(sender) else str(sender).strip()
        if is_fraud and campaign_text:
            result.append(f"campaign:{campaign_text}")
        elif sender_text:
            result.append(f"sender:{sender_text}")
        else:
            result.append(f"row:{position}")
    return pd.Series(result, index=df.index, name="evaluation_group")


def split_overlap_audit(
    df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray
) -> dict:
    """Measure evaluation-group and explicit fraud-campaign overlap."""
    groups = build_evaluation_groups(df).reset_index(drop=True)
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    def campaign_ids(indices: np.ndarray) -> set[str]:
        part = df.iloc[indices]
        if "fraud_campaign_id" not in part.columns:
            return set()
        fraud_mask = pd.to_numeric(part["is_fraud"], errors="coerce").fillna(0) == 1
        values = part.loc[fraud_mask, "fraud_campaign_id"].dropna().astype(str)
        return {value for value in values if value.strip()}

    train_campaigns = campaign_ids(train_idx)
    test_campaigns = campaign_ids(test_idx)
    group_overlap = train_groups & test_groups
    campaign_overlap = train_campaigns & test_campaigns
    labels = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)

    return {
        "strategy": "GroupShuffleSplit(campaign for fraud, sender for legitimate)",
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_groups": int(len(train_groups)),
        "test_groups": int(len(test_groups)),
        "group_overlap_count": int(len(group_overlap)),
        "fraud_campaign_overlap_count": int(len(campaign_overlap)),
        "train_fraud_rate": float(labels.iloc[train_idx].mean()),
        "test_fraud_rate": float(labels.iloc[test_idx].mean()),
        "zero_group_leakage": len(group_overlap) == 0,
        "zero_campaign_leakage": len(campaign_overlap) == 0,
    }


def group_train_test_indices(
    df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = 42,
    candidates: int = 64,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Choose a group-disjoint split with size and fraud-rate balance.

    GroupShuffleSplit itself is not stratified. We therefore generate several
    deterministic candidate splits and select the one closest to both the
    requested row fraction and the dataset's overall fraud rate.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if "is_fraud" not in df.columns:
        raise ValueError("dataset must contain is_fraud")

    labels = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
    groups = build_evaluation_groups(df)
    global_rate = float(labels.mean())
    splitter = GroupShuffleSplit(
        n_splits=candidates, test_size=test_size, random_state=seed
    )

    best = None
    for train_idx, test_idx in splitter.split(df, labels, groups):
        train_classes = labels.iloc[train_idx].nunique()
        test_classes = labels.iloc[test_idx].nunique()
        if train_classes < 2 or test_classes < 2:
            continue
        size_error = abs(len(test_idx) / len(df) - test_size)
        rate_error = abs(float(labels.iloc[test_idx].mean()) - global_rate)
        # Fraud balance matters more than a small row-count difference.
        score = size_error + 4.0 * rate_error
        if best is None or score < best[0]:
            best = (score, np.asarray(train_idx), np.asarray(test_idx))

    if best is None:
        raise ValueError("could not create a group-disjoint split containing both classes")

    train_idx, test_idx = best[1], best[2]
    audit = split_overlap_audit(df, train_idx, test_idx)
    if not audit["zero_group_leakage"] or not audit["zero_campaign_leakage"]:
        raise AssertionError(f"group leakage detected: {audit}")
    return train_idx, test_idx, audit


def group_train_calibration_test_indices(
    df: pd.DataFrame,
    train_size: float = 0.65,
    calibration_size: float = 0.15,
    test_size: float = 0.20,
    seed: int = 42,
    vector_stratify: bool = True,
    minimum_test_rows_per_vector: int = 0,
    minimum_campaigns_per_vector: tuple[int, int, int] = (1, 1, 1),
    required_vector_count: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Create campaign/customer-disjoint train, calibration, and test sets.

    The final test is separated first and is never used for model or threshold
    selection. The remaining development data is then split into model-training
    and calibration sets.
    """
    total = train_size + calibration_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError("train, calibration, and test sizes must sum to 1")

    development_idx, test_idx, development_test_audit = group_train_test_indices(
        df, test_size=test_size, seed=seed
    )
    development = df.iloc[development_idx].reset_index(drop=True)
    relative_calibration_size = calibration_size / (train_size + calibration_size)
    train_relative, calibration_relative, _ = group_train_test_indices(
        development,
        test_size=relative_calibration_size,
        seed=seed + 1,
    )
    train_idx = development_idx[train_relative]
    calibration_idx = development_idx[calibration_relative]

    if vector_stratify and _can_vector_stratify(df):
        train_idx, calibration_idx, test_idx = _replace_fraud_with_vector_split(
            df,
            train_idx,
            calibration_idx,
            test_idx,
            fractions=(train_size, calibration_size, test_size),
            seed=seed,
            minimum_test_rows_per_vector=minimum_test_rows_per_vector,
            minimum_campaigns_per_vector=minimum_campaigns_per_vector,
        )
        # Recompute the development-vs-test audit after replacing the fraud
        # assignments. The final test remains selected before any model fitting.
        development_test_audit = split_overlap_audit(
            df, np.concatenate([train_idx, calibration_idx]), test_idx
        )

    train_calibration_audit = split_overlap_audit(df, train_idx, calibration_idx)
    train_test_audit = split_overlap_audit(df, train_idx, test_idx)
    calibration_test_audit = split_overlap_audit(df, calibration_idx, test_idx)
    pairwise = {
        "train_vs_calibration": train_calibration_audit,
        "train_vs_test": train_test_audit,
        "calibration_vs_test": calibration_test_audit,
        "development_vs_test": development_test_audit,
    }
    audits = list(pairwise.values())
    audit = {
        "strategy": (
            "65/15/20 fraud-vector-stratified, campaign/customer-disjoint "
            "train/calibration/final-test split"
            if vector_stratify and _can_vector_stratify(df)
            else "65/15/20 group-disjoint train/calibration/final-test split"
        ),
        "train_rows": int(len(train_idx)),
        "calibration_rows": int(len(calibration_idx)),
        "test_rows": int(len(test_idx)),
        "train_fraud_rate": float(pd.to_numeric(
            df.iloc[train_idx]["is_fraud"], errors="coerce"
        ).fillna(0).mean()),
        "calibration_fraud_rate": float(pd.to_numeric(
            df.iloc[calibration_idx]["is_fraud"], errors="coerce"
        ).fillna(0).mean()),
        "test_fraud_rate": float(pd.to_numeric(
            df.iloc[test_idx]["is_fraud"], errors="coerce"
        ).fillna(0).mean()),
        "group_overlap_count": max(a["group_overlap_count"] for a in audits),
        "fraud_campaign_overlap_count": max(
            a["fraud_campaign_overlap_count"] for a in audits
        ),
        "zero_group_leakage": all(a["zero_group_leakage"] for a in audits),
        "zero_campaign_leakage": all(a["zero_campaign_leakage"] for a in audits),
        "final_test_untouched_during_selection": True,
        "pairwise": pairwise,
    }
    vector_audit = _vector_split_audit(
        df, train_idx, calibration_idx, test_idx,
        minimum_test_rows_per_vector=minimum_test_rows_per_vector,
        minimum_campaigns_per_vector=minimum_campaigns_per_vector,
    )
    audit["vector_coverage"] = vector_audit
    if required_vector_count is not None:
        audit["vector_coverage"]["required_vector_count"] = int(required_vector_count)
        audit["vector_coverage"]["required_vector_count_passed"] = (
            vector_audit["expected_vector_count"] == required_vector_count
            and vector_audit["all_vectors_in_every_split"]
        )
        if not audit["vector_coverage"]["required_vector_count_passed"]:
            raise ValueError(
                "vector-stratified split did not cover the required "
                f"{required_vector_count} vectors: {vector_audit}"
            )
    if not audit["zero_group_leakage"] or not audit["zero_campaign_leakage"]:
        raise AssertionError(f"three-way group leakage detected: {audit}")
    return train_idx, calibration_idx, test_idx, audit


def _can_vector_stratify(df: pd.DataFrame) -> bool:
    if "fraud_type" not in df.columns or "fraud_campaign_id" not in df.columns:
        return False
    fraud = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int) == 1
    rows = df.loc[fraud, ["fraud_type", "fraud_campaign_id"]].dropna()
    if rows.empty:
        return False
    rows = rows[
        rows["fraud_type"].astype(str).str.strip().ne("")
        & rows["fraud_campaign_id"].astype(str).str.strip().ne("")
    ]
    # Every vector needs at least one campaign in all three partitions.
    return bool((rows.groupby("fraud_type")["fraud_campaign_id"].nunique() >= 3).all())


def _campaign_assignments_by_vector(
    df: pd.DataFrame,
    fractions: tuple[float, float, float],
    seed: int,
    minimum_test_rows_per_vector: int,
    minimum_campaigns_per_vector: tuple[int, int, int],
) -> dict[str, str]:
    """Assign whole fraud campaigns to splits independently within each vector."""
    fraud = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int) == 1
    campaigns = (
        df.loc[fraud, ["fraud_type", "fraud_campaign_id"]]
        .assign(
            fraud_type=lambda value: value["fraud_type"].astype(str),
            fraud_campaign_id=lambda value: value["fraud_campaign_id"].astype(str),
        )
        .groupby(["fraud_type", "fraud_campaign_id"], as_index=False)
        .size()
        .rename(columns={"size": "rows"})
    )
    rng = np.random.default_rng(seed)
    split_names = ("train", "calibration", "test")
    minimum_campaigns = dict(zip(split_names, minimum_campaigns_per_vector))
    if any(value < 1 for value in minimum_campaigns.values()):
        raise ValueError("every split requires at least one campaign per vector")
    assignments: dict[str, str] = {}

    for vector, frame in campaigns.groupby("fraud_type", sort=True):
        records = frame.to_dict("records")
        required_campaigns = sum(minimum_campaigns.values())
        if len(records) < required_campaigns:
            raise ValueError(
                f"fraud vector {vector!r} has {len(records)} campaigns; at least "
                f"{required_campaigns} are required for {minimum_campaigns}"
            )
        rng.shuffle(records)
        # Seed every split with a complete campaign, then greedily place the
        # remainder in the partition with the largest relative row deficit.
        current = {name: 0 for name in split_names}
        assigned = {name: [] for name in split_names}
        cursor = 0
        for name in split_names:
            for record in records[cursor:cursor + minimum_campaigns[name]]:
                assigned[name].append(record)
                current[name] += int(record["rows"])
            cursor += minimum_campaigns[name]
        total_rows = int(frame["rows"].sum())
        targets = {
            name: max(1.0, total_rows * fraction)
            for name, fraction in zip(split_names, fractions)
        }
        for record in records[cursor:]:
            destination = max(
                split_names,
                key=lambda name: (targets[name] - current[name]) / targets[name],
            )
            assigned[destination].append(record)
            current[destination] += int(record["rows"])

        # A final-test sample-depth requirement takes precedence over an exact
        # 20% row target. Move the smallest suitable development campaigns while
        # retaining at least one campaign in train and calibration.
        while current["test"] < minimum_test_rows_per_vector:
            movable = []
            for source in ("train", "calibration"):
                if len(assigned[source]) > minimum_campaigns[source]:
                    movable.extend((int(row["rows"]), source, row) for row in assigned[source])
            if not movable:
                raise ValueError(
                    f"fraud vector {vector!r} cannot provide "
                    f"{minimum_test_rows_per_vector} final-test rows"
                )
            _, source, record = min(
                movable,
                key=lambda item: (
                    max(0, current["test"] + item[0] - minimum_test_rows_per_vector),
                    item[0],
                ),
            )
            assigned[source].remove(record)
            current[source] -= int(record["rows"])
            assigned["test"].append(record)
            current["test"] += int(record["rows"])

        for name in split_names:
            for record in assigned[name]:
                campaign_id = str(record["fraud_campaign_id"])
                if campaign_id in assignments:
                    raise ValueError(f"campaign {campaign_id!r} spans multiple fraud vectors")
                assignments[campaign_id] = name
    return assignments


def _replace_fraud_with_vector_split(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    calibration_idx: np.ndarray,
    test_idx: np.ndarray,
    fractions: tuple[float, float, float],
    seed: int,
    minimum_test_rows_per_vector: int,
    minimum_campaigns_per_vector: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
    assignments = _campaign_assignments_by_vector(
        df, fractions, seed, minimum_test_rows_per_vector,
        minimum_campaigns_per_vector,
    )
    base = {
        "train": np.asarray(train_idx),
        "calibration": np.asarray(calibration_idx),
        "test": np.asarray(test_idx),
    }
    result: dict[str, list[int]] = {
        name: list(indices[labels.iloc[indices].to_numpy() == 0])
        for name, indices in base.items()
    }
    fraud_positions = np.flatnonzero(labels.to_numpy() == 1)
    for position in fraud_positions:
        campaign = str(df.iloc[position]["fraud_campaign_id"])
        destination = assignments.get(campaign)
        if destination is None:
            raise ValueError(f"fraud row has no vector campaign assignment: {campaign!r}")
        result[destination].append(int(position))
    return tuple(
        np.asarray(sorted(result[name]), dtype=int)
        for name in ("train", "calibration", "test")
    )


def _vector_counts(df: pd.DataFrame, indices: Iterable[int]) -> dict[str, dict[str, int]]:
    part = df.iloc[np.asarray(list(indices), dtype=int)]
    fraud = pd.to_numeric(part["is_fraud"], errors="coerce").fillna(0).astype(int) == 1
    selected = part.loc[fraud].copy()
    if selected.empty or "fraud_type" not in selected:
        return {}
    selected["fraud_type"] = selected["fraud_type"].astype(str)
    rows = selected.groupby("fraud_type").size()
    campaigns = selected.groupby("fraud_type")["fraud_campaign_id"].nunique()
    return {
        vector: {"rows": int(rows[vector]), "campaigns": int(campaigns[vector])}
        for vector in sorted(rows.index)
    }


def _vector_split_audit(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    calibration_idx: np.ndarray,
    test_idx: np.ndarray,
    minimum_test_rows_per_vector: int,
    minimum_campaigns_per_vector: tuple[int, int, int],
) -> dict:
    if "fraud_type" not in df.columns:
        return {
            "available": False,
            "expected_vector_count": 0,
            "all_vectors_in_every_split": False,
        }
    fraud = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int) == 1
    expected = sorted(
        value for value in df.loc[fraud, "fraud_type"].dropna().astype(str).unique()
        if value.strip()
    )
    counts = {
        "train": _vector_counts(df, train_idx),
        "calibration": _vector_counts(df, calibration_idx),
        "test": _vector_counts(df, test_idx),
    }
    missing = {
        name: sorted(set(expected) - set(values)) for name, values in counts.items()
    }
    minimum_test_rows = min(
        (counts["test"].get(vector, {}).get("rows", 0) for vector in expected),
        default=0,
    )
    split_names = ("train", "calibration", "test")
    required_campaigns = dict(zip(split_names, minimum_campaigns_per_vector))
    observed_campaigns = {
        name: min(
            (counts[name].get(vector, {}).get("campaigns", 0) for vector in expected),
            default=0,
        )
        for name in split_names
    }
    return {
        "available": True,
        "expected_vectors": expected,
        "expected_vector_count": len(expected),
        "counts": counts,
        "missing": missing,
        "all_vectors_in_every_split": all(not value for value in missing.values()),
        "minimum_test_rows_per_vector_required": int(minimum_test_rows_per_vector),
        "minimum_test_rows_per_vector_observed": int(minimum_test_rows),
        "minimum_test_rows_passed": minimum_test_rows >= minimum_test_rows_per_vector,
        "minimum_campaigns_per_vector_required": required_campaigns,
        "minimum_campaigns_per_vector_observed": observed_campaigns,
        "minimum_campaigns_passed": all(
            observed_campaigns[name] >= required_campaigns[name]
            for name in split_names
        ),
    }


def make_stratified_group_kfold(
    n_splits: int = 5, seed: int = 42
) -> StratifiedGroupKFold:
    """Return the shared campaign-aware cross-validation splitter."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
