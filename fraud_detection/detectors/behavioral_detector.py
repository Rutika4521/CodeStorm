"""Deployable novelty detector using transaction-history velocity and graph features."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from fraud_detection.splitting import group_train_calibration_test_indices
from fraud_detection.evaluation import bootstrap_metric_confidence_intervals
from fraud_detection.splitting import build_evaluation_groups
from fraud_detection.run_registry import active_model_dir, atomic_joblib_dump
from fraud_detection.behavioral_state import streaming_history_features
from fraud_detection.independent_context import (
    CONTEXT_DEFAULTS, CONTEXT_FEATURES, CONTEXT_RISK_FEATURES,
    context_risk_frame,
)

MODEL_PATH = active_model_dir() / "behavioral_model.pkl"
BEHAVIORAL_FEATURES = (
    "amount_log", "auth_risk", "rail_risk", "channel_risk",
    "seconds_since_sender_txn", "sender_age_seconds", "device_age_seconds",
    "ip_age_seconds", "receiver_age_seconds", "sender_prior_txn_count",
    "device_prior_txn_count", "ip_prior_txn_count", "receiver_prior_txn_count",
    "sender_velocity_1m",
    "sender_velocity_10m", "device_velocity_10m", "ip_velocity_10m",
    "receiver_velocity_10m", "receiver_velocity_1h",
    "device_account_diversity", "ip_account_diversity", "receiver_sender_diversity",
    "sender_receiver_diversity", "amount_sender_zscore",
) + tuple(CONTEXT_FEATURES) + tuple(CONTEXT_RISK_FEATURES)
BEHAVIORAL_TOKENS = (
    "CARD_TESTING", "MULE", "MODEL_EVASION", "MODEL_EXTRACTION", "DATA_POISONING",
    "PROMPT_INJECTION", "FRAUD_AS_A_SERVICE", "DEEPFAKE_AS_A_SERVICE", "AGENT_SWARMS",
    "BOT", "LAYERING",
)


def behavioral_evaluation_mask(df: pd.DataFrame) -> np.ndarray:
    labels = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int).to_numpy()
    fraud_types = df.get("fraud_type", pd.Series([""] * len(df))).fillna("").astype(str).str.upper()
    covered = fraud_types.map(lambda value: any(token in value for token in BEHAVIORAL_TOKENS)).to_numpy()
    return (labels == 0) | covered


def _history_features(
    df: pd.DataFrame, include_legacy_status: bool = False
) -> pd.DataFrame:
    """Create vectorized point-in-time features using only earlier rows."""
    work = df.reset_index(drop=True).copy()
    work["_original_index"] = np.arange(len(work))
    work["_time"] = pd.to_datetime(work.get("timestamp"), format="mixed", errors="coerce")
    work["_time"] = work["_time"].fillna(pd.Timestamp("1970-01-01"))
    # Reset the pandas index after chronological sorting. Without this, the
    # expanding sender amount statistics aligned against pre-sort row labels,
    # producing incorrect z-scores on campaign-split (nonchronological) frames.
    work = work.sort_values(["_time", "_original_index"], kind="stable").reset_index(drop=True)
    field_defaults = {
        "sender_id": "", "sender_account": "", "sender_device_fingerprint": "",
        "sender_ip": "", "receiver_id": "", "auth_method": "NONE",
    }
    for field, default in field_defaults.items():
        if field not in work:
            work[field] = default
        work[field] = work[field].fillna(default).astype(str)
    for field, default in CONTEXT_DEFAULTS.items():
        if field not in work:
            work[field] = default
        work[field] = pd.to_numeric(work[field], errors="coerce").fillna(default)
    amount = pd.to_numeric(work.get("amount", 0), errors="coerce").fillna(0.0)
    time_ns = work["_time"].astype("int64").to_numpy()

    def prior_velocity(group_column: str, seconds: int) -> np.ndarray:
        result = np.zeros(len(work), dtype=float)
        positions = work.groupby(group_column, sort=False, dropna=False).indices
        window_ns = int(seconds * 1_000_000_000)
        for indices in positions.values():
            indices = np.asarray(indices, dtype=int)
            times = time_ns[indices]
            result[indices] = np.arange(len(indices)) - np.searchsorted(
                times, times - window_ns, side="left"
            )
        return result

    def prior_diversity(entity: str, related: str) -> np.ndarray:
        prior_count = work.groupby(entity, sort=False).cumcount().to_numpy()
        is_new_pair = (~work.duplicated([entity, related])).astype(int)
        prior_unique = (
            is_new_pair.groupby(work[entity], sort=False).cumsum() - is_new_pair
        ).to_numpy()
        return prior_unique / np.maximum(1, prior_count)

    def prior_count(group_column: str) -> np.ndarray:
        return work.groupby(group_column, sort=False).cumcount().to_numpy(dtype=float)

    def entity_age(group_column: str) -> np.ndarray:
        first = work.groupby(group_column, sort=False)["_time"].transform("min")
        return (work["_time"] - first).dt.total_seconds().clip(lower=0, upper=31_536_000).to_numpy()

    sender_group = work.groupby("sender_id", sort=False)["_time"]
    seconds_since = sender_group.diff().dt.total_seconds().clip(lower=0, upper=86400).fillna(86400)
    amount_group = amount.groupby(work["sender_id"], sort=False)
    prior_mean = amount_group.expanding().mean().groupby(level=0).shift().reset_index(level=0, drop=True)
    prior_std = amount_group.expanding().std().groupby(level=0).shift().reset_index(level=0, drop=True)
    sender_prior_count = work.groupby("sender_id", sort=False).cumcount()
    amount_zscore = (amount - prior_mean).abs() / prior_std.fillna(0).clip(lower=1.0)
    amount_zscore = amount_zscore.where(sender_prior_count > 0, 0.0).fillna(0.0)

    risk_features = context_risk_frame(work)
    features = pd.DataFrame({
        "_original_index": work["_original_index"].to_numpy(),
        "amount_log": np.log1p(amount.clip(lower=0)).to_numpy(),
        "auth_risk": work["auth_method"].str.upper().map({
            "MFA": 0, "BIOMETRIC": 0, "OTP": 1, "PASSWORD": 1,
            "PIN": 2, "NONE": 3,
        }).fillna(1).to_numpy(),
        "rail_risk": work.get("payment_rail", pd.Series("ACH", index=work.index)).fillna("ACH").astype(str).str.upper().map({
            "CRYPTO": 3, "P2P": 2, "RTP": 2, "CARD_CNP": 2, "WIRE": 1,
            "CARD_CP": 0, "CARD_PRESENT": 0, "ACH": 0,
        }).fillna(1).to_numpy(),
        "channel_risk": work.get("channel", pd.Series("ONLINE", index=work.index)).fillna("ONLINE").astype(str).str.upper().map({
            "ONLINE": 2, "MOBILE": 2, "API": 2, "ATM": 1, "POS": 0, "BRANCH": 0,
        }).fillna(1).to_numpy(),
        "status_risk": work.get("status", pd.Series("APPROVED", index=work.index)).fillna("APPROVED").astype(str).str.upper().map({
            "DECLINED": 2, "REVERSED": 1, "PENDING": 1, "APPROVED": 0,
        }).fillna(0).to_numpy(),
        "seconds_since_sender_txn": seconds_since.to_numpy(),
        "sender_age_seconds": entity_age("sender_id"),
        "device_age_seconds": entity_age("sender_device_fingerprint"),
        "ip_age_seconds": entity_age("sender_ip"),
        "receiver_age_seconds": entity_age("receiver_id"),
        "sender_prior_txn_count": prior_count("sender_id"),
        "device_prior_txn_count": prior_count("sender_device_fingerprint"),
        "ip_prior_txn_count": prior_count("sender_ip"),
        "receiver_prior_txn_count": prior_count("receiver_id"),
        "sender_velocity_1m": prior_velocity("sender_id", 60),
        "sender_velocity_10m": prior_velocity("sender_id", 600),
        "device_velocity_10m": prior_velocity("sender_device_fingerprint", 600),
        "ip_velocity_10m": prior_velocity("sender_ip", 600),
        "receiver_velocity_10m": prior_velocity("receiver_id", 600),
        "receiver_velocity_1h": prior_velocity("receiver_id", 3600),
        "device_account_diversity": prior_diversity("sender_device_fingerprint", "sender_account"),
        "ip_account_diversity": prior_diversity("sender_ip", "sender_account"),
        "receiver_sender_diversity": prior_diversity("receiver_id", "sender_id"),
        "sender_receiver_diversity": prior_diversity("sender_id", "receiver_id"),
        "amount_sender_zscore": amount_zscore.to_numpy(),
        **{name: work[name].to_numpy(dtype=float) for name in CONTEXT_FEATURES},
        **{name: risk_features[name].to_numpy(dtype=float)
           for name in CONTEXT_RISK_FEATURES},
    })
    selected_features = list(BEHAVIORAL_FEATURES)
    if include_legacy_status:
        selected_features.append("status_risk")
    return (features.sort_values("_original_index").set_index("_original_index")
            .reindex(range(len(df)))[selected_features].reset_index(drop=True)
            .fillna(0.0))


def _metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    p, r, _ = precision_recall_curve(labels, scores)
    return {
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "pr_auc": float(auc(r, p)), "roc_auc": float(roc_auc_score(labels, scores)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "n_samples": len(labels), "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
    }


class BehavioralDetector:
    CATEGORIES_COVERED = ["All categories (history and entity-graph signals)"]

    def __init__(self):
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[HistGradientBoostingClassifier] = None
        self.threshold = .5
        self.score_low = 0.0
        self.score_high = 1.0
        self.feature_provenance = list(BEHAVIORAL_FEATURES)
        self.trained = False
        self._load()

    def _load(self):
        model_path = active_model_dir() / "behavioral_model.pkl"
        if model_path.exists():
            bundle = joblib.load(model_path)
            self.scaler = bundle.get("scaler")
            self.model = bundle.get("classifier", bundle.get("isolation_forest"))
            self.threshold = float(bundle.get("threshold", .5))
            self.score_low = float(bundle.get("score_low", 0)); self.score_high = float(bundle.get("score_high", 1))
            self.feature_provenance = list(bundle.get(
                "feature_provenance", getattr(self.scaler, "feature_names_in_", BEHAVIORAL_FEATURES)
            ))
            self.trained = self.scaler is not None and self.model is not None

    def is_loaded(self):
        return self.trained

    def fit_deployment(self, train_df: pd.DataFrame,
                       calibration_df: pd.DataFrame) -> dict:
        """Fit and calibrate without consuming a test/audit cohort.

        Closed-loop candidates use this entry point so the behavioral model and
        its threshold are rebuilt on training/calibration only. A final audit is
        intentionally not accepted by this method.
        """
        train_scope = train_df.reset_index(drop=True)
        train_labels = train_scope["is_fraud"].astype(int).to_numpy()
        if np.unique(train_labels).size < 2:
            raise ValueError("Behavioral training scope requires both classes")
        X_train = _history_features(train_scope)
        self.scaler = StandardScaler().fit(X_train)
        self.model = HistGradientBoostingClassifier(
            learning_rate=.06, max_iter=220, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=2.0,
            class_weight="balanced", early_stopping=True,
            validation_fraction=.15, n_iter_no_change=20, random_state=42,
        ).fit(self.scaler.transform(X_train), train_labels)
        self.score_low, self.score_high = 0.0, 1.0
        self.trained = True

        calibration_scope = calibration_df.reset_index(drop=True)
        calibration_labels = calibration_scope["is_fraud"].astype(int).to_numpy()
        calibration_scores = self.score_stream(calibration_scope)
        p, r, thresholds = precision_recall_curve(calibration_labels, calibration_scores)
        f1s = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
        self.threshold = float(thresholds[int(np.argmax(f1s))]) if len(thresholds) else .5

        model_path = active_model_dir() / "behavioral_model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_joblib_dump({
            "scaler": self.scaler, "classifier": self.model,
            "threshold": self.threshold, "score_low": self.score_low,
            "score_high": self.score_high,
            "feature_provenance": list(BEHAVIORAL_FEATURES),
        }, model_path)
        calibration_metrics = _metrics(
            calibration_labels, calibration_scores, self.threshold
        )
        return {
            "threshold": self.threshold,
            "calibration_metrics": calibration_metrics,
            "n_train_scope_samples": len(X_train),
            "n_train_positive_samples": int(train_labels.sum()),
            "n_train_normal_samples": int((train_labels == 0).sum()),
            "n_calibration_scope_samples": len(calibration_scope),
            "evaluation_mode": "chronological one-event streaming replay",
            "final_test_consumed": False,
        }

    def fit(self, train_df, calibration_df=None, test_df=None):
        if calibration_df is None or test_df is None:
            tr, cal, te, split_audit = group_train_calibration_test_indices(
                train_df.reset_index(drop=True), .65, .15, .20, seed=42)
            calibration_df, test_df, train_df = train_df.iloc[cal], train_df.iloc[te], train_df.iloc[tr]
        else:
            split_audit = {"strategy": "shared campaign-disjoint outer split",
                           "final_test_untouched_during_selection": True}

        deployment = self.fit_deployment(train_df, calibration_df)
        train_labels = train_df["is_fraud"].astype(int).to_numpy()
        X_train = _history_features(train_df.reset_index(drop=True))
        cal_scope = calibration_df.reset_index(drop=True)

        test_scope = test_df.reset_index(drop=True)
        scores = self.score_stream(test_scope); labels = test_scope["is_fraud"].astype(int).to_numpy()
        result = _metrics(labels, scores, self.threshold)
        result["confidence_intervals_95"] = bootstrap_metric_confidence_intervals(
            labels, scores, self.threshold,
            groups=build_evaluation_groups(test_scope),
            n_bootstrap=300, confidence=.95, seed=44,
        )
        result.update({
            "detector": "BehavioralDetector", "threshold": self.threshold,
            "evaluation_scope": "all payment rows; history/graph features are vector-agnostic",
            "n_train_scope_samples": len(X_train),
            "n_train_positive_samples": int(train_labels.sum()),
            "n_train_normal_samples": int((train_labels == 0).sum()),
            "n_calibration_scope_samples": len(cal_scope), "n_test_scope_samples": len(test_scope),
            "confusion_matrix": [[result["true_negatives"], result["false_positives"]],
                                 [result["false_negatives"], result["true_positives"]]],
            "split_audit": split_audit,
            "threshold_source": "campaign-disjoint behavioral calibration cohort",
            "final_test_touched_during_selection": False,
            "evaluation_mode": "chronological one-event streaming replay",
            "batch_stream_feature_parity_required": True,
            "feature_provenance": list(BEHAVIORAL_FEATURES),
            "estimator": "HistGradientBoostingClassifier(history-derived behavioral scoring)",
        })
        return result

    def score(self, df):
        if not self.is_loaded():
            return np.zeros(len(df), dtype=float)
        return self.score_features(_history_features(df))

    def score_features(self, history: pd.DataFrame) -> np.ndarray:
        """Score already-derived point-in-time features from batch or online state."""
        if not self.is_loaded():
            return np.zeros(len(history), dtype=float)
        expected = list(getattr(self.scaler, "feature_names_in_", self.feature_provenance))
        if "status_risk" in expected and "status_risk" not in history:
            raise ValueError("legacy behavioral model requires status_risk")
        features = self.scaler.transform(history[expected])
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(features)[:, 1]
        # Backward compatibility for archived IsolationForest bundles only.
        raw = -self.model.score_samples(features)
        normalized = (raw - self.score_low) / max(1e-6, self.score_high - self.score_low)
        return 0.5 + 0.5 * normalized / (1 + np.abs(normalized))

    def score_stream(self, df: pd.DataFrame) -> np.ndarray:
        """Replay transactions through the deployable online feature contract."""
        return self.score_features(streaming_history_features(df))

    def predict(self, df):
        return (self.score(df) >= self.threshold).astype(int)
