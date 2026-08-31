"""Deployable text detector trained and evaluated only on raw-content rows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from fraud_detection.splitting import group_train_calibration_test_indices
from fraud_detection.evaluation import (
    bootstrap_metric_confidence_intervals,
    review_workload_report,
    select_review_capacity_threshold,
)
from fraud_detection.run_registry import active_model_dir, atomic_joblib_dump
from fraud_detection.feature_context import FeatureContext, parse_artifact

MODEL_PATH = active_model_dir() / "content_model.pkl"
# Raw text can be extracted from each of these live evidence payloads. Binary
# image/document inspection remains the document detector's responsibility.
CONTENT_MODALITIES = {
    "email", "sms", "voice_transcript", "prompt_injection", "investment_chat",
    "chat", "text", "audio", "video", "multimodal", "web", "code", "prompt",
    "telemetry", "graph", "agent_trace", "model_trace", "data", "marketplace",
}


def _parse_artifact(value) -> dict:
    return parse_artifact(value)


def _extract_text(row: dict) -> str:
    """Use only content visible to a live payment/message integration."""
    artifact = _parse_artifact(row.get("genai_artifact", {}))
    return " ".join(str(artifact.get(key, "")) for key in ("subject", "content")).strip()


def content_mask(df: pd.DataFrame, context: FeatureContext | None = None) -> np.ndarray:
    context = context or FeatureContext.from_frame(df)
    return (np.asarray(context.texts, dtype=str) != "") & np.isin(
        context.modalities, tuple(CONTENT_MODALITIES)
    )


def build_content_pipeline() -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(max_features=12000, ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True, strip_accents="unicode")),
            ("char", TfidfVectorizer(max_features=12000, analyzer="char_wb",
                                     ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=.12, class_weight="balanced", max_iter=1500,
                                   solver="liblinear", random_state=42)),
    ])


def _metrics(labels, scores, threshold: float, modalities=None) -> dict:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    p, r, _ = precision_recall_curve(labels, scores)
    result = {
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "pr_auc": float(auc(r, p)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n_samples": int(len(labels)), "n_positive": int(labels.sum()),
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


class ContentDetector:
    CATEGORIES_COVERED = ["Social Engineering", "B2B Payments", "Crypto", "Meta-Attacks on AI"]

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.threshold = .5
        self.trained = False
        self._load()

    def _load(self):
        model_path = active_model_dir() / "content_model.pkl"
        if model_path.exists():
            bundle = joblib.load(model_path)
            self.pipeline = bundle.get("pipeline")
            self.threshold = float(bundle.get("threshold", .5))
            self.trained = self.pipeline is not None

    def is_loaded(self):
        return self.pipeline is not None

    def fit(self, train_df: pd.DataFrame, calibration_df: pd.DataFrame | None = None,
            test_df: pd.DataFrame | None = None) -> dict:
        if calibration_df is None or test_df is None:
            tr, cal, te, split_audit = group_train_calibration_test_indices(
                train_df.reset_index(drop=True), .65, .15, .20, seed=42)
            calibration_df, test_df = train_df.iloc[cal], train_df.iloc[te]
            train_df = train_df.iloc[tr]
        else:
            split_audit = {"strategy": "pre-partitioned independent artifact benchmark",
                           "final_test_untouched_during_selection": True}

        train_df = train_df.loc[content_mask(train_df)].reset_index(drop=True)
        calibration_df = calibration_df.loc[content_mask(calibration_df)].reset_index(drop=True)
        test_df = test_df.loc[content_mask(test_df)].reset_index(drop=True)
        if min(len(train_df), len(calibration_df), len(test_df)) == 0:
            raise ValueError("Content detector requires content-bearing train/calibration/test rows")

        X_train = [_extract_text(r.to_dict()) for _, r in train_df.iterrows()]
        self.pipeline = build_content_pipeline().fit(
            X_train, train_df["is_fraud"].astype(int).to_numpy())
        self.trained = True

        cal_scores = self.score(calibration_df)
        cal_labels = calibration_df["is_fraud"].astype(int).to_numpy()
        self.threshold, threshold_selection = select_review_capacity_threshold(
            cal_labels, cal_scores, max_false_positive_rate=.05,
            minimum_precision=.75,
        )

        scores = self.score(test_df)
        labels = test_df["is_fraud"].astype(int).to_numpy()
        modalities = test_df.get("artifact_modality", pd.Series(["content"] * len(test_df))).to_numpy()
        result = _metrics(labels, scores, self.threshold, modalities)
        result["confidence_intervals_95"] = bootstrap_metric_confidence_intervals(
            labels, scores, self.threshold,
            groups=test_df["sender_id"].astype(str).to_numpy(),
            n_bootstrap=300, confidence=.95, seed=42,
        )
        result["review_workload_per_10000"] = review_workload_report(
            labels, scores, self.threshold, inspected_artifacts=10_000,
        )
        result.update({
            "detector": "ContentDetector", "threshold": self.threshold,
            "evaluation_scope": "content-bearing artifacts only",
            "n_train_content_samples": len(train_df),
            "n_calibration_content_samples": len(calibration_df),
            "n_test_content_samples": len(test_df),
            "split_audit": split_audit,
            "threshold_source": "independent content calibration partition",
            "threshold_selection": threshold_selection,
            "operating_policy": {
                "purpose": "asynchronous analyst review",
                "maximum_calibration_fpr": .05,
                "minimum_calibration_precision": .75,
                "synchronous_blocking": False,
            },
            "final_test_touched_during_selection": False,
            "feature_provenance": "raw subject/content word and character n-grams",
        })
        model_path = active_model_dir() / "content_model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_joblib_dump({"pipeline": self.pipeline, "threshold": self.threshold,
                            "feature_provenance": result["feature_provenance"]}, model_path)
        return result

    def score(self, df: pd.DataFrame, context: FeatureContext | None = None) -> np.ndarray:
        scores = np.zeros(len(df), dtype=float)
        context = context or FeatureContext.from_frame(df)
        mask = content_mask(df, context)
        if mask.any() and self.is_loaded():
            scores[mask] = self.pipeline.predict_proba(context.texts[mask].tolist())[:, 1]
        return scores

    def evaluate_artifact_audit(self, df: pd.DataFrame,
                                source: str = "manually authored") -> dict:
        scoped = df.loc[content_mask(df)].reset_index(drop=True)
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

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.threshold).astype(int)
