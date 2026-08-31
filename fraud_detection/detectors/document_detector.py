"""Document detector using derived OCR, layout, MICR, metadata and image features."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.splitting import group_train_calibration_test_indices
from fraud_detection.evaluation import (
    bootstrap_metric_confidence_intervals,
    review_workload_report,
    select_review_capacity_threshold,
)
from fraud_detection.run_registry import active_model_dir, atomic_joblib_dump
from fraud_detection.feature_context import FeatureContext, parse_artifact

MODEL_PATH = active_model_dir() / "document_model.pkl"
FEATURES = (
    "ocr_low_confidence", "ocr_character_disagreement", "amount_text_mismatch",
    "micr_format_invalid", "routing_checksum_invalid", "alignment_variance",
    "font_count", "baseline_drift", "field_overlap", "creation_time_missing",
    "scanner_make_missing", "high_frequency_energy", "compression_blocks",
    "edge_halo", "noise_uniformity",
)


def _parse_artifact(value) -> dict:
    return parse_artifact(value)


def _extract_document(row: dict) -> Optional[dict]:
    artifact = _parse_artifact(row.get("genai_artifact", {}))
    return artifact if artifact.get("modality") == "document" else None


def document_mask(df: pd.DataFrame, context: FeatureContext | None = None) -> np.ndarray:
    context = context or FeatureContext.from_frame(df)
    return np.asarray(context.modalities == "document", dtype=bool)


def _aba_valid(value: str) -> bool:
    digits = re.sub(r"\D", "", str(value))
    if len(digits) != 9:
        return False
    nums = list(map(int, digits))
    return (3 * sum(nums[0:9:3]) + 7 * sum(nums[1:9:3])
            + sum(nums[2:9:3])) % 10 == 0


def _number_from_words(value: str) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def derive_document_features(artifact: dict) -> dict:
    """Derive deployable numeric signals from raw extraction measurements."""
    ocr = artifact.get("ocr", {}) or {}
    layout = artifact.get("layout", {}) or {}
    metadata = artifact.get("file_metadata", {}) or {}
    image = artifact.get("image_features", {}) or {}
    numeric = float(ocr.get("amount_numeric", 0) or 0)
    written = _number_from_words(ocr.get("amount_words", ""))
    micr = str(ocr.get("micr_line", ""))
    routing = str(ocr.get("routing_number", ""))
    expects_micr = artifact.get("document_type") == "check"
    return {
        "ocr_low_confidence": 1 - float(ocr.get("mean_confidence", 0) or 0),
        "ocr_character_disagreement": float(ocr.get("character_disagreement_rate", 0) or 0),
        "amount_text_mismatch": float(written is not None and abs(written - numeric) > .01),
        "micr_format_invalid": float(expects_micr and not bool(re.fullmatch(r"⑆\d{9}⑆ \d{10}⑈", micr))),
        "routing_checksum_invalid": float(bool(routing) and not _aba_valid(routing)),
        "alignment_variance": float(layout.get("alignment_variance_px", 0) or 0),
        "font_count": float(layout.get("font_count", 0) or 0),
        "baseline_drift": float(layout.get("baseline_drift_px", 0) or 0),
        "field_overlap": float(layout.get("field_overlap_ratio", 0) or 0),
        "creation_time_missing": float(not bool(metadata.get("creation_timestamp"))),
        "scanner_make_missing": float(not bool(metadata.get("scanner_make"))),
        "high_frequency_energy": float(image.get("high_frequency_energy_ratio", 0) or 0),
        "compression_blocks": float(image.get("compression_block_score", 0) or 0),
        "edge_halo": float(image.get("edge_halo_score", 0) or 0),
        "noise_uniformity": float(image.get("noise_uniformity", 0) or 0),
    }


def _feature_frame(df: pd.DataFrame, context: FeatureContext | None = None) -> pd.DataFrame:
    context = context or FeatureContext.from_frame(df)
    rows = [
        derive_document_features(artifact) if modality == "document"
        else {key: 0 for key in FEATURES}
        for artifact, modality in zip(context.artifacts, context.modalities)
    ]
    return pd.DataFrame(rows, columns=FEATURES)


def _metrics(labels, scores, threshold, modalities=None):
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    p, r, _ = precision_recall_curve(labels, scores)
    result = {
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "pr_auc": float(auc(r, p)), "roc_auc": float(roc_auc_score(labels, scores)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n_samples": len(labels), "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
    }
    if modalities is not None:
        result["per_modality"] = {}
        modalities = np.asarray(modalities)
        for modality in sorted(set(modalities)):
            mask = modalities == modality
            if len(np.unique(labels[mask])) == 2:
                result["per_modality"][str(modality)] = _metrics(labels[mask], scores[mask], threshold)
    return result


class DocumentDetector:
    CATEGORIES_COVERED = ["Identity Layer", "Document Forgery"]

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.threshold = .5
        self._load()

    def _load(self):
        model_path = active_model_dir() / "document_model.pkl"
        if model_path.exists():
            bundle = joblib.load(model_path)
            self.pipeline = bundle.get("pipeline")
            self.threshold = float(bundle.get("threshold", bundle.get("thresholds", {}).get("document", .5)))

    def fit(self, train_df, calibration_df=None, test_df=None) -> dict:
        if calibration_df is None or test_df is None:
            tr, cal, te, split_audit = group_train_calibration_test_indices(
                train_df.reset_index(drop=True), .65, .15, .20, seed=42)
            calibration_df, test_df, train_df = train_df.iloc[cal], train_df.iloc[te], train_df.iloc[tr]
        else:
            split_audit = {"strategy": "pre-partitioned independent artifact benchmark",
                           "final_test_untouched_during_selection": True}
        train_df = train_df.loc[document_mask(train_df)].reset_index(drop=True)
        calibration_df = calibration_df.loc[document_mask(calibration_df)].reset_index(drop=True)
        test_df = test_df.loc[document_mask(test_df)].reset_index(drop=True)
        if min(map(len, (train_df, calibration_df, test_df))) == 0:
            raise ValueError("Document detector requires document train/calibration/test rows")

        self.pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=.7, class_weight="balanced", max_iter=1000,
                                       solver="liblinear", random_state=42)),
        ]).fit(_feature_frame(train_df), train_df["is_fraud"].astype(int))

        cal_scores = self.score(calibration_df)
        cal_labels = calibration_df["is_fraud"].astype(int).to_numpy()
        self.threshold, threshold_selection = select_review_capacity_threshold(
            cal_labels, cal_scores, max_false_positive_rate=.05,
            minimum_precision=.75,
        )

        scores = self.score(test_df)
        labels = test_df["is_fraud"].astype(int).to_numpy()
        modalities = test_df.get("artifact_modality", pd.Series(["document"] * len(test_df))).to_numpy()
        result = _metrics(labels, scores, self.threshold, modalities)
        result["confidence_intervals_95"] = bootstrap_metric_confidence_intervals(
            labels, scores, self.threshold,
            groups=test_df["sender_id"].astype(str).to_numpy(),
            n_bootstrap=300, confidence=.95, seed=43,
        )
        result["review_workload_per_10000"] = review_workload_report(
            labels, scores, self.threshold, inspected_artifacts=10_000,
        )
        result.update({
            "detector": "DocumentDetector", "threshold": self.threshold,
            "evaluation_scope": "document-bearing artifacts only",
            "n_train_document_samples": len(train_df),
            "n_calibration_document_samples": len(calibration_df),
            "n_test_document_samples": len(test_df),
            "split_audit": split_audit,
            "threshold_source": "independent document calibration partition",
            "threshold_selection": threshold_selection,
            "operating_policy": {
                "purpose": "asynchronous analyst review",
                "maximum_calibration_fpr": .05,
                "minimum_calibration_precision": .75,
                "synchronous_blocking": False,
            },
            "final_test_touched_during_selection": False,
            "feature_provenance": list(FEATURES),
        })
        model_path = active_model_dir() / "document_model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_joblib_dump({"pipeline": self.pipeline, "threshold": self.threshold,
                            "feature_provenance": list(FEATURES)}, model_path)
        return result

    def score(self, df, context: FeatureContext | None = None):
        scores = np.zeros(len(df), dtype=float)
        context = context or FeatureContext.from_frame(df)
        mask = document_mask(df, context)
        if mask.any() and self.pipeline is not None:
            selected = np.flatnonzero(mask)
            selected_context = FeatureContext(
                tuple(context.artifacts[index] for index in selected),
                context.modalities[mask], context.texts[mask],
            )
            scores[mask] = self.pipeline.predict_proba(
                _feature_frame(df.loc[mask], selected_context)
            )[:, 1]
        return scores

    def evaluate_artifact_audit(self, df: pd.DataFrame,
                                source: str = "manually authored") -> dict:
        scoped = df.loc[document_mask(df)].reset_index(drop=True)
        labels = scoped["is_fraud"].astype(int).to_numpy()
        scores = self.score(scoped)
        result = _metrics(labels, scores, self.threshold,
                          scoped["artifact_modality"].to_numpy())
        result["review_workload_per_10000"] = review_workload_report(
            labels, scores, self.threshold, inspected_artifacts=10_000,
        )
        result["evaluation_source"] = source
        result["threshold_locked_before_audit"] = True
        return result

    def predict(self, df):
        return (self.score(df) >= self.threshold).astype(int)
