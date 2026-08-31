"""Evaluation helpers that never tune on the final test set."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_DEPLOYMENT_PREVALENCES = (0.001, 0.005, 0.01)


def select_review_capacity_threshold(
    labels,
    probabilities,
    *,
    max_false_positive_rate: float = 0.05,
    minimum_precision: float = 0.75,
) -> tuple[float, dict]:
    """Lock an asynchronous-review threshold to a declared queue budget.

    Among operating points that meet the false-positive and precision limits,
    maximize recall, then F1. This is intentionally different from selecting
    the unconstrained maximum-F1 point.
    """
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    order = np.argsort(-scores, kind="stable")
    ordered_labels = labels[order]
    ordered_scores = scores[order]
    tp = np.cumsum(ordered_labels)
    fp = np.cumsum(1 - ordered_labels)
    positives = max(1, int(labels.sum()))
    negatives = max(1, int((1 - labels).sum()))
    precision = tp / np.maximum(1, tp + fp)
    recall = tp / positives
    fpr = fp / negatives
    f1 = 2 * precision * recall / np.maximum(1e-12, precision + recall)
    distinct = np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    eligible = distinct & (fpr <= max_false_positive_rate) & (precision >= minimum_precision)
    if not eligible.any():
        raise ValueError("no specialist threshold meets the review-capacity constraints")
    candidates = np.flatnonzero(eligible)
    selected = max(candidates, key=lambda index: (recall[index], f1[index], precision[index]))
    return float(ordered_scores[selected]), {
        "precision": float(precision[selected]), "recall": float(recall[selected]),
        "f1": float(f1[selected]), "fpr": float(fpr[selected]),
        "max_false_positive_rate": float(max_false_positive_rate),
        "minimum_precision": float(minimum_precision),
        "selection_objective": "maximum recall within review-capacity constraints",
    }


def review_workload_report(labels, probabilities, threshold: float,
                           inspected_artifacts: int = 10_000) -> dict:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    predictions = scores >= threshold
    negatives = labels == 0
    positives = labels == 1
    fpr = float(predictions[negatives].mean()) if negatives.any() else 0.0
    recall = float(predictions[positives].mean()) if positives.any() else 0.0
    prevalence = float(labels.mean()) if len(labels) else 0.0
    review_rate = float(predictions.mean()) if len(predictions) else 0.0
    return {
        "inspected_artifacts": int(inspected_artifacts),
        "evaluation_prevalence": prevalence,
        "expected_false_reviews_per_10k": inspected_artifacts * (1 - prevalence) * fpr,
        "expected_true_reviews_per_10k": inspected_artifacts * prevalence * recall,
        "expected_total_reviews_per_10k": inspected_artifacts * review_rate,
        "review_rate": review_rate,
        "false_positive_rate": fpr,
        "recall": recall,
        "interpretation": "artifact-review workload at the evaluation prevalence",
    }


def prior_probability_shift(probabilities, source_prevalence: float,
                            target_prevalence: float) -> np.ndarray:
    """Adjust calibrated probabilities for a pure prior/base-rate shift."""
    if not 0 < source_prevalence < 1 or not 0 < target_prevalence < 1:
        raise ValueError("source and target prevalence must be between zero and one")
    values = np.clip(np.asarray(probabilities, dtype=float), 1e-9, 1 - 1e-9)
    source_odds = source_prevalence / (1 - source_prevalence)
    target_odds = target_prevalence / (1 - target_prevalence)
    shifted_odds = (values / (1 - values)) * (target_odds / source_odds)
    return shifted_odds / (1 + shifted_odds)


def _reliability_bins(labels, probabilities, bins: int = 10) -> list[dict]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    rows = []
    for index in range(bins):
        selected = assignments == index
        rows.append({
            "lower": float(edges[index]), "upper": float(edges[index + 1]),
            "n": int(selected.sum()),
            "mean_predicted_probability": (
                float(probabilities[selected].mean()) if selected.any() else None
            ),
            "observed_fraud_rate": (
                float(labels[selected].mean()) if selected.any() else None
            ),
        })
    return rows


def base_rate_operating_report(labels, probabilities, threshold: float,
                               prevalences=DEFAULT_DEPLOYMENT_PREVALENCES,
                               payments: int = 1_000_000,
                               review_cost: float = 5.0,
                               missed_fraud_cost: float = 500.0) -> dict:
    """Translate measured TPR/FPR into explicit deployment-prevalence scenarios."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    tpr = float(tp / (tp + fn)) if tp + fn else 0.0
    fpr = float(fp / (fp + tn)) if fp + tn else 0.0
    source_prevalence = float(labels.mean())
    scenarios = []
    for prevalence in prevalences:
        prevalence = float(prevalence)
        expected_tp = payments * prevalence * tpr
        expected_fn = payments * prevalence * (1 - tpr)
        expected_fp = payments * (1 - prevalence) * fpr
        expected_alerts = expected_tp + expected_fp
        shifted = prior_probability_shift(probabilities, source_prevalence, prevalence)
        scenarios.append({
            "fraud_prevalence": prevalence,
            "base_rate_adjusted_precision": (
                expected_tp / expected_alerts if expected_alerts else 0.0
            ),
            "expected_true_positives_per_million": expected_tp,
            "expected_false_positives_per_million": expected_fp,
            "expected_false_negatives_per_million": expected_fn,
            "expected_review_or_block_volume_per_million": expected_alerts,
            "expected_review_or_block_rate": expected_alerts / payments,
            "illustrative_operational_cost_per_million": (
                expected_alerts * review_cost + expected_fn * missed_fraud_cost
            ),
            "prior_shift_adjusted_score_mean": float(shifted.mean()),
        })
    return {
        "schema_version": 1,
        "claim": "scenario analysis under stable class-conditional TPR/FPR; not production validation",
        "benchmark_prevalence": source_prevalence,
        "measured_tpr": tpr, "measured_fpr": fpr,
        "payments_per_scenario": int(payments),
        "illustrative_cost_assumptions": {
            "review_or_block_cost": float(review_cost),
            "missed_fraud_cost": float(missed_fraud_cost),
            "currency": "USD-equivalent illustrative units",
        },
        "benchmark_brier_score": float(brier_score_loss(labels, probabilities)),
        "benchmark_reliability_curve": _reliability_bins(labels, probabilities),
        "probability_recalibration": {
            "method": "Bayes prior-probability shift",
            "assumption": "class-conditional score distributions remain stable",
            "institution_specific_recalibration_required": True,
        },
        "scenarios": scenarios,
    }


def _metric_values(y_true, y_proba, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(auc(recall_curve, precision_curve)),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
    }


def bootstrap_metric_confidence_intervals(
    y_true,
    y_proba,
    threshold: float,
    groups=None,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Return cluster-bootstrap confidence intervals for final-test metrics.

    Entire campaigns/customers are resampled together, preserving within-group
    dependence. Positive and negative groups are sampled separately so every
    bootstrap replicate contains both classes.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    if groups is None:
        groups = np.asarray([f"row:{i}" for i in range(len(y_true))], dtype=object)
    else:
        groups = np.asarray(groups, dtype=object)
    if not (len(y_true) == len(y_proba) == len(groups)):
        raise ValueError("labels, probabilities, and groups must have equal length")
    if len(np.unique(y_true)) < 2:
        raise ValueError("confidence intervals require both classes")

    group_positions = {}
    for position, group in enumerate(groups):
        group_positions.setdefault(group, []).append(position)
    grouped = {key: np.asarray(value, dtype=int) for key, value in group_positions.items()}
    negative_groups = [key for key, positions in grouped.items() if y_true[positions[0]] == 0]
    positive_groups = [key for key, positions in grouped.items() if y_true[positions[0]] == 1]
    if not negative_groups or not positive_groups:
        raise ValueError("group bootstrap requires positive and negative groups")

    rng = np.random.default_rng(seed)
    distributions = {key: [] for key in _metric_values(y_true, y_proba, threshold)}
    for _ in range(n_bootstrap):
        sampled_negative = rng.choice(
            negative_groups, size=len(negative_groups), replace=True
        )
        sampled_positive = rng.choice(
            positive_groups, size=len(positive_groups), replace=True
        )
        positions = np.concatenate(
            [grouped[group] for group in sampled_negative]
            + [grouped[group] for group in sampled_positive]
        )
        values = _metric_values(y_true[positions], y_proba[positions], threshold)
        for metric, value in values.items():
            distributions[metric].append(value)

    alpha = (1.0 - confidence) / 2.0
    point = _metric_values(y_true, y_proba, threshold)
    return {
        metric: {
            "point": point[metric],
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
            "confidence": confidence,
        }
        for metric, values in distributions.items()
    }


def per_vector_recall_report(
    y_true,
    y_proba,
    threshold: float,
    fraud_types,
    groups,
    expected_vectors,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Report campaign-bootstrap recall for every expected fraud vector."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    fraud_types = np.asarray(fraud_types, dtype=object)
    groups = np.asarray(groups, dtype=object)
    predictions = (y_proba >= threshold).astype(int)
    expected = sorted(str(value) for value in expected_vectors)
    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    per_vector = {}

    for vector in expected:
        positions = np.flatnonzero((y_true == 1) & (fraud_types.astype(str) == vector))
        vector_groups = sorted(set(groups[positions]))
        if not len(positions):
            per_vector[vector] = {
                "n": 0, "campaigns": 0, "tp": 0, "fn": 0, "recall": None,
                "confidence_interval_95": None,
            }
            continue
        group_positions = {
            group: positions[groups[positions] == group] for group in vector_groups
        }
        samples = []
        for _ in range(n_bootstrap):
            sampled = rng.choice(vector_groups, size=len(vector_groups), replace=True)
            selected = np.concatenate([group_positions[group] for group in sampled])
            samples.append(float(predictions[selected].mean()))
        recall = float(predictions[positions].mean())
        per_vector[vector] = {
            "n": int(len(positions)),
            "campaigns": int(len(vector_groups)),
            "tp": int(predictions[positions].sum()),
            "fn": int(len(positions) - predictions[positions].sum()),
            "recall": recall,
            "confidence_interval_95": {
                "point": recall,
                "lower": float(np.quantile(samples, alpha)),
                "upper": float(np.quantile(samples, 1.0 - alpha)),
                "confidence": confidence,
                "method": "fraud-campaign bootstrap",
            },
        }

    observed = {key: value for key, value in per_vector.items() if value["n"] > 0}
    recalls = {key: value["recall"] for key, value in observed.items()}
    worst_vector = min(recalls, key=recalls.get) if recalls else None
    fraud_positions = np.flatnonzero(y_true == 1)
    return {
        "expected_vector_count": len(expected),
        "observed_vector_count": len(observed),
        "missing_vectors": sorted(set(expected) - set(observed)),
        "all_expected_vectors_evaluated": len(observed) == len(expected),
        "minimum_samples_per_vector": min(
            (value["n"] for value in observed.values()), default=0
        ),
        "micro_recall": float(predictions[fraud_positions].mean())
        if len(fraud_positions) else 0.0,
        "macro_recall": float(np.mean(list(recalls.values()))) if recalls else 0.0,
        "worst_vector": worst_vector,
        "worst_vector_recall": float(recalls[worst_vector]) if worst_vector else 0.0,
        "per_vector": per_vector,
    }
