"""Train, evaluate, snapshot and package the synchronous scoring service.

This module is deliberately the single contract shared by official evaluation,
closed-loop hardening and deployment. Scores are always produced by a
transaction-plus-behavioral ensemble using chronological streaming features.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.detectors.behavioral_detector import BehavioralDetector
from fraud_detection.detectors.ensemble import (
    DEFAULT_BLOCK_THRESHOLD, DEFAULT_FLAG_THRESHOLD, DEFAULT_WEIGHTS,
    EnsembleDetector,
)
from fraud_detection.ensemble_train import calibrate_ensemble, train_transaction_detector
from fraud_detection.evaluation import per_vector_recall_report
from fraud_detection.run_registry import (
    active_model_dir, atomic_write_json, sha256_file,
)
from fraud_detection.splitting import build_evaluation_groups
from fraud_detection.train import evaluate_at_threshold
from fraud_detection.independent_context import augment_selection, augment_training


SERVICE_MODEL_FILES = (
    "fraud_model.pkl",
    "transaction_model.pkl",
    "behavioral_model.pkl",
    "ensemble_config.pkl",
)
OPTIONAL_ASYNC_MODEL_FILES = ("content_model.pkl", "document_model.pkl")


def snapshot_service_bundle(destination: Path, *, include_async: bool = True) -> dict:
    """Copy the complete active service into an immutable directory."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    names = list(SERVICE_MODEL_FILES)
    if include_async:
        names.extend(OPTIONAL_ASYNC_MODEL_FILES)
    copied = []
    for name in names:
        source = active_model_dir() / name
        if name in SERVICE_MODEL_FILES and not source.is_file():
            raise FileNotFoundError(f"Incomplete service bundle: missing {source}")
        if source.is_file():
            shutil.copy2(source, destination / name)
            copied.append(name)
    manifest = {
        "schema_version": 1,
        "service_semantics": "chronological one-event streaming replay",
        "synchronous_detectors": ["transaction", "behavioral"],
        "asynchronous_detectors": ["content", "document"],
        "files": {name: sha256_file(destination / name) for name in copied},
    }
    atomic_write_json(destination / "bundle_manifest.json", manifest)
    return manifest


def restore_service_bundle(source: Path) -> None:
    """Atomically restore a previously validated bundle into the active model dir."""
    source = Path(source)
    manifest = json.loads((source / "bundle_manifest.json").read_text())
    for name, expected in manifest["files"].items():
        artifact = source / name
        if sha256_file(artifact) != expected:
            raise ValueError(f"Service artifact hash mismatch: {name}")
    target = active_model_dir()
    target.mkdir(parents=True, exist_ok=True)
    from fraud_detection.run_registry import atomic_write_bytes
    for name in manifest["files"]:
        atomic_write_bytes(target / name, (source / name).read_bytes())


def train_service_bundle(train_df: pd.DataFrame,
                         calibration_df: pd.DataFrame, *,
                         include_independent_context: bool = True) -> dict:
    """Retrain both synchronous detectors and calibration-lock their ensemble."""
    context_protocol = None
    if include_independent_context:
        train_df, training_context = augment_training(train_df)
        calibration_df, selection_context = augment_selection(calibration_df)
        context_protocol = {
            "training": training_context, "selection": selection_context,
            "audit_consumed": False,
        }
    transaction_metrics = train_transaction_detector(train_df)
    behavioral_metrics = BehavioralDetector().fit_deployment(train_df, calibration_df)
    ensemble = EnsembleDetector()
    ensemble.weights = DEFAULT_WEIGHTS.copy()
    ensemble.flag_threshold = DEFAULT_FLAG_THRESHOLD
    ensemble.block_threshold = DEFAULT_BLOCK_THRESHOLD
    calibration_metrics = calibrate_ensemble(ensemble, calibration_df)
    return {
        "transaction_training": transaction_metrics,
        "behavioral_training": behavioral_metrics,
        "ensemble_calibration": calibration_metrics,
        "selected_weights": dict(ensemble.weights),
        "locked_service_threshold": float(ensemble.flag_threshold),
        "retrained_components": ["transaction", "behavioral"],
        "calibration_semantics": "chronological one-event streaming replay",
        "final_audit_consumed": False,
        "independent_context_hardening": context_protocol,
    }


def evaluate_locked_service(frame: pd.DataFrame, *, return_details: bool = False):
    """Evaluate the active calibration-locked service via streaming replay."""
    frame = frame.reset_index(drop=True)
    labels = frame["is_fraud"].astype(int).to_numpy()
    ensemble = EnsembleDetector()
    scores = ensemble.score_stream(frame, include_deep=False)["ensemble_score"].to_numpy()
    metrics = evaluate_at_threshold(labels, scores, ensemble.flag_threshold)
    predictions = scores >= ensemble.flag_threshold
    negatives = labels == 0
    positives = labels == 1
    metrics.update({
        "threshold": float(ensemble.flag_threshold),
        "fpr": float(predictions[negatives].mean()) if negatives.any() else 0.0,
        "true_positives": int((predictions & positives).sum()),
        "false_positives": int((predictions & negatives).sum()),
        "false_negatives": int((~predictions & positives).sum()),
        "true_negatives": int((~predictions & negatives).sum()),
        "n_holdout": int(len(frame)),
        "n_fraud": int(positives.sum()),
        "evaluation_mode": "chronological one-event streaming replay",
        "served_system": "transaction + behavioral ensemble",
        "weights": dict(ensemble.weights),
    })
    fraud_types = frame.get("fraud_type", pd.Series([""] * len(frame))).fillna("").astype(str)
    from fraud_sim.scenarios.presets import THREAT_VECTOR_TO_AGENT
    observed_fraud_types = set(fraud_types[labels == 1].astype(str))
    expected_vectors = sorted(set(THREAT_VECTOR_TO_AGENT) | observed_fraud_types)
    report = per_vector_recall_report(
        labels, scores, ensemble.flag_threshold, fraud_types.to_numpy(),
        groups=build_evaluation_groups(frame).to_numpy(),
        expected_vectors=expected_vectors, n_bootstrap=200,
    )
    per_vector = {
        vector: {
            "n_test_holdout": int(values["n"]),
            "n_campaigns": int(values.get("campaigns", 0)),
            "tp": int(values["tp"]),
            "fn": int(values["fn"]),
            "recall": float(values["recall"]),
            "capture_rate": float(values["recall"]),
            "reliable": int(values.get("campaigns", 0)) >= 10,
            "confidence_interval_95": values.get("confidence_interval_95"),
        }
        for vector, values in report["per_vector"].items()
        if values["recall"] is not None
    }
    metrics["macro_vector_recall"] = float(report["macro_recall"])
    metrics["worst_vector_recall"] = float(report["worst_vector_recall"])
    metrics["observed_vector_count"] = int(report["observed_vector_count"])
    if not return_details:
        return metrics, per_vector
    return metrics, per_vector, {
        "labels": labels,
        "scores": np.asarray(scores, dtype=float),
        "threshold": float(ensemble.flag_threshold),
        "groups": build_evaluation_groups(frame).to_numpy(),
        "fraud_types": fraud_types.to_numpy(),
    }


def package_service_bundle(bundle_dir: Path, archive_path: Path) -> dict:
    """Create a deterministic deployable archive and return its identity."""
    bundle_dir, archive_path = Path(bundle_dir), Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle_dir.iterdir()):
            if path.is_file():
                archive.write(path, arcname=path.name)
    temporary.replace(archive_path)
    return {"path": str(archive_path), "sha256": sha256_file(archive_path)}
