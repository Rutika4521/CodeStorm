"""
Fraud Detection — Training Pipeline
Trains an XGBoost classifier on synthetic fraud data with robust feature engineering.

Anti-overfitting measures:
  1. Strict column drops — no simulation labels, IDs, or metadata leak into features
  2. Regularisation — gamma, reg_alpha, reg_lambda, min_child_weight, max_depth cap
  3. Early stopping — monitors validation loss; stops if no improvement for 20 rounds
  4. Stratified Group K-Fold — campaigns/customers never cross evaluation folds
  5. Train-vs-test gap check — flags if the model memorises the training set
  6. Subsampling — row (subsample) and column (colsample_bytree) randomisation
"""
import os
import sys
import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, auc, roc_auc_score,
    f1_score, precision_score, recall_score
)
from sklearn.preprocessing import TargetEncoder
import xgboost as xgb

from fraud_detection.splitting import (
    build_evaluation_groups,
    group_train_calibration_test_indices,
    make_stratified_group_kfold,
    split_overlap_audit,
)
from fraud_detection.evaluation import bootstrap_metric_confidence_intervals
from fraud_detection.run_registry import active_model_dir, atomic_joblib_dump, atomic_write_json
from fraud_detection.independent_context import (
    CONTEXT_DEFAULTS, CONTEXT_FEATURES, CONTEXT_RISK_FEATURES,
    context_risk_frame,
)

# ── Paths (relative to project root) ──────────────────────────────
DEFAULT_DATA_PATH = PROJECT_ROOT / "output_real_world.csv"
MODEL_DIR = active_model_dir()
MODEL_PATH = MODEL_DIR / "fraud_model.pkl"
RESULTS_PATH = MODEL_DIR / "eval_results.json"

# ── Anti-Cheating: columns to DROP ────────────────────────────────
# These would not exist in a real payment stream at scoring time.
CHEAT_COLS = [
    'fraud_type', 'fraud_family', 'fraud_stage', 'fraud_campaign_id', 'metadata'
]
ID_COLS = [
    'txn_id', 'sender_id', 'sender_name', 'sender_account',
    'sender_device_fingerprint', 'sender_ip', 'sender_geo',
    'receiver_id', 'receiver_name', 'receiver_account'
]

# ── Feature column groups ─────────────────────────────────────────
NUMERIC_FEATURES = [
    'amount', 'log_amount',
    'hour_of_day', 'day_of_week',
    'hour_sin', 'hour_cos',          # cyclical time encoding
    'is_night_txn',                  # 23:00-05:00 high-risk window
    'is_weekend',                    # weekends have different fraud patterns
    'is_micro_amount',               # < $2 card-testing probe
    'is_round_amount',               # round numbers signal structuring
    'is_high_value',                 # > $10,000 wire-level risk
    'amount_bucket',                 # 0=micro,1=low,2=mid,3=high,4=wire
    'auth_risk_score',               # NONE=3, PIN=2, PASSWORD=1, MFA=0
    'rail_risk_score',               # CRYPTO=3, P2P=2, RTP=1, ACH/WIRE=0
] + list(CONTEXT_FEATURES) + list(CONTEXT_RISK_FEATURES)
CATEGORICAL_FEATURES = ['payment_rail', 'channel', 'auth_method', 'currency']
TARGET_ENCODED_FEATURES = ['receiver_mcc']


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model feature frame from raw transaction rows.

    This is deliberately shared by batch training and real-time inference.  Keeping
    the transformation in one place prevents a particularly dangerous failure mode:
    a valid model being loaded while inference silently supplies a different set of
    columns (and therefore returns fallback scores).
    """
    df = df.copy()

    # Inference requests may omit optional fields; use the same deterministic
    # defaults as the training data rather than letting ColumnTransformer fail.
    defaults = {
        'timestamp': pd.NaT, 'amount': 0.0, 'auth_method': 'NONE',
        'payment_rail': 'ACH', 'channel': 'MOBILE', 'currency': 'USD',
        'receiver_mcc': 'MISSING',
        **CONTEXT_DEFAULTS,
    }
    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    # ── Temporal ─────────────────────────────────────────────────────
    # Simulator and live feeds legitimately mix second and fractional-second
    # ISO timestamps. Format inference can coerce one format to NaT and turn
    # parse success into a hidden class proxy.
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', errors='coerce')
    df['hour_of_day'] = df['timestamp'].dt.hour.fillna(12).astype(int)
    df['day_of_week'] = df['timestamp'].dt.dayofweek.fillna(3).astype(int)

    # Cyclical encoding avoids the 23→0 discontinuity
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)

    df['is_night_txn'] = ((df['hour_of_day'] >= 23) | (df['hour_of_day'] < 5)).astype(int)
    df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)

    # ── Amount features ───────────────────────────────────────────────
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0.0)
    df['log_amount'] = np.log1p(df['amount'])

    df['is_micro_amount'] = (df['amount'] < 2.0).astype(int)      # card-testing probe
    df['is_round_amount'] = ((df['amount'] % 10 < 0.01) & (df['amount'] > 0)).astype(int)
    df['is_high_value']   = (df['amount'] > 10_000).astype(int)

    # Amount bucket: 0=micro(<$2), 1=low($2-$500), 2=mid($500-$5K), 3=high($5K-$50K), 4=wire(>$50K)
    df['amount_bucket'] = pd.cut(
        df['amount'],
        bins=[-1, 2, 500, 5_000, 50_000, float('inf')],
        labels=[0, 1, 2, 3, 4]
    ).astype(float).fillna(1)

    # ── Authentication risk ───────────────────────────────────────────
    auth_risk = {'NONE': 3, 'PIN': 2, 'PASSWORD': 1, 'OTP': 1, 'BIOMETRIC': 0, 'MFA': 0}
    df['auth_risk_score'] = df['auth_method'].fillna('NONE').astype(str).str.upper().map(
        lambda x: auth_risk.get(x, 1)
    ).astype(int)

    # ── Payment rail risk ─────────────────────────────────────────────
    rail_risk = {'CRYPTO': 3, 'P2P': 2, 'RTP': 1, 'ACH': 0, 'WIRE': 0, 'CARD': 0}
    df['rail_risk_score'] = df['payment_rail'].fillna('ACH').astype(str).str.upper().map(
        lambda x: rail_risk.get(x, 1)
    ).astype(int)

    # Optional institution context. Missing values remain neutral rather than
    # being interpreted as suspicious, preserving backwards-compatible live
    # scoring for clients that have not integrated these enrichments yet.
    for column, default in CONTEXT_DEFAULTS.items():
        df[column] = pd.to_numeric(df[column], errors='coerce').fillna(default)
    risk_features = context_risk_frame(df)
    for column in CONTEXT_RISK_FEATURES:
        df[column] = risk_features[column]

    # CSV inference can infer an all-numeric MCC as int64.  Normalize every
    # categorical field before the string-valued imputers/encoders see it.
    for column in CATEGORICAL_FEATURES + TARGET_ENCODED_FEATURES:
        df[column] = df[column].fillna('MISSING').astype(str)

    # ── Target ────────────────────────────────────────────────────────
    if 'is_fraud' in df.columns:
        df['is_fraud'] = pd.to_numeric(df['is_fraud'], errors='coerce').fillna(0).astype(int)

    # Drop leaking columns
    cols_to_drop = [c for c in CHEAT_COLS + ID_COLS + ['timestamp', 'status']
                    if c in df.columns]

    return df.drop(columns=cols_to_drop + ['is_fraud'], errors='ignore')


def load_and_engineer_features(filepath: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load CSV and engineer rich behavioral features without leaking target info."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, low_memory=False)
    if 'is_fraud' not in df.columns:
        raise ValueError(f"Dataset {filepath} is missing required 'is_fraud' column")
    y = pd.to_numeric(df['is_fraud'], errors='coerce').fillna(0).astype(int)
    X = engineer_features(df)

    return X, y


def build_pipeline(scale_pos_weight: float = 1.0) -> Pipeline:
    """
    Build a scikit-learn Pipeline with ColumnTransformer + XGBoost.
    Anti-overfitting hyperparameters are set conservatively.
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    target_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
        ('target_enc', TargetEncoder(
            smooth='auto', target_type='continuous', random_state=42,
        ))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, NUMERIC_FEATURES),
        ('cat', categorical_transformer, CATEGORICAL_FEATURES),
        ('tgt', target_transformer, TARGET_ENCODED_FEATURES),
    ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            use_label_encoder=False,
            eval_metric='aucpr',
            n_estimators=500,             # high, but early stopping will cut it
            max_depth=4,                  # shallow trees reduce memorisation
            learning_rate=0.05,           # slower learning = better generalisation
            subsample=0.7,               # row subsampling
            colsample_bytree=0.7,        # column subsampling
            min_child_weight=10,          # require more samples per leaf
            gamma=2,                      # minimum loss reduction to split
            reg_alpha=0.5,                # L1 regularisation
            reg_lambda=2.0,               # L2 regularisation
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            # Single-threaded fitting is deliberate: parallel histogram building
            # can select different early-stopping rounds on identical data.
            n_jobs=1,
            early_stopping_rounds=20,     # stop if val loss plateaus
        ))
    ])
    return pipeline


def find_best_threshold(y_true, y_proba) -> tuple[float, float]:
    """Find the probability threshold that maximises F1-score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5, float(f1_score(y_true, (y_proba >= 0.5).astype(int), zero_division=0))
    # precision_recall_curve returns one extra endpoint without a threshold;
    # never select that endpoint and then silently fall back to 0.5.
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])
    return best_threshold, best_f1


def evaluate_at_threshold(y_true, y_proba, threshold: float) -> dict:
    """Evaluate model at a specific probability threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_proba)
    pr_auc_val = auc(rec_curve, prec_curve)
    roc_auc_val = roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.5

    return {
        'threshold': threshold,
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_val),
        'pr_auc': float(pr_auc_val),
        'fpr': float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
    }


def print_results(results: dict):
    print("\n" + "=" * 55)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 55)
    print(f"\n  Optimal Threshold: {results['threshold']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives  (Legit allowed):  {results['true_negatives']:>6,}")
    print(f"    False Positives (Legit blocked):   {results['false_positives']:>6,}")
    print(f"    False Negatives (Fraud missed):    {results['false_negatives']:>6,}")
    print(f"    True Positives  (Fraud caught):    {results['true_positives']:>6,}")
    print(f"\n  Precision:  {results['precision']:.4f}")
    print(f"  Recall:     {results['recall']:.4f}")
    print(f"  F1-Score:   {results['f1']:.4f}")
    print(f"  FPR:        {results['fpr']:.4f}  (false positive rate)")
    print(f"\n  ROC-AUC:    {results['roc_auc']:.4f}")
    print(f"  PR-AUC:     {results['pr_auc']:.4f}  <- primary metric")

    if 'overfit_gap' in results:
        gap = results['overfit_gap']
        status = "OK" if gap < 0.05 else "WARNING"
        print(f"\n  Overfit Check:  train_f1={results['train_f1']:.4f}  "
              f"test_f1={results['f1']:.4f}  gap={gap:.4f}  [{status}]")
    if 'cv_f1_mean' in results:
        print(f"  5-Fold CV F1:   {results['cv_f1_mean']:.4f} +/- {results['cv_f1_std']:.4f}")
    if 'confidence_intervals_95' in results:
        print("  Final-test 95% group-bootstrap confidence intervals:")
        for metric in ('f1', 'precision', 'recall', 'pr_auc', 'roc_auc', 'fpr'):
            ci = results['confidence_intervals_95'][metric]
            print(f"    {metric:<10} [{ci['lower']:.4f}, {ci['upper']:.4f}]")

    print("=" * 55 + "\n")


def train(data_path: Path = None, save_model: bool = True) -> dict:
    """
    Full training pipeline with anti-overfitting safeguards.
    Can be called programmatically by the closed-loop engine or CLI.
    """
    data_path = data_path or DEFAULT_DATA_PATH

    if not data_path.exists():
        print(f"Error: Dataset not found at {data_path}")
        sys.exit(1)

    df_raw = pd.read_csv(data_path, low_memory=False).reset_index(drop=True)
    if 'is_fraud' not in df_raw.columns:
        raise ValueError(f"Dataset {data_path} is missing required 'is_fraud' column")
    y = pd.to_numeric(df_raw['is_fraud'], errors='coerce').fillna(0).astype(int)
    timestamp_source = df_raw.get('timestamp', pd.Series([''] * len(df_raw))).fillna('').astype(str)
    timestamp_parsed = pd.to_datetime(timestamp_source, format='mixed', errors='coerce')
    timestamp_nonempty = timestamp_source.str.strip().ne('')
    timestamp_parse_failures = int((timestamp_nonempty & timestamp_parsed.isna()).sum())
    X = engineer_features(df_raw)

    fraud_count = int(y.sum())

    print(f"Dataset: {X.shape[0]:,} transactions, {X.shape[1]} features")
    print(f"Fraud: {fraud_count:,} ({fraud_count / len(y) * 100:.2f}%)")

    # ── Campaign/customer-disjoint 65/15/20 split ──
    train_idx, calibration_idx, test_idx, three_way_audit = (
        group_train_calibration_test_indices(
            df_raw,
            train_size=0.65,
            calibration_size=0.15,
            test_size=0.20,
            seed=42,
        )
    )
    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_calibration = X.iloc[calibration_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_calibration = y.iloc[calibration_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    train_raw = df_raw.iloc[train_idx].reset_index(drop=True)
    test_raw = df_raw.iloc[test_idx].reset_index(drop=True)
    train_fraud_count = int(y_train.sum())
    train_legit_count = len(y_train) - train_fraud_count
    scale_pos_weight = (
        train_legit_count / train_fraud_count if train_fraud_count > 0 else 1.0
    )
    print(
        "Leakage audit: "
        f"groups={three_way_audit['group_overlap_count']} overlap, "
        f"campaigns={three_way_audit['fraud_campaign_overlap_count']} overlap"
    )
    print(
        f"Split rows: train={len(train_idx):,}, "
        f"calibration={len(calibration_idx):,}, final_test={len(test_idx):,}"
    )

    pipeline = build_pipeline(scale_pos_weight=scale_pos_weight)

    print("Training XGBoost with early stopping...")

    # Calibration data may guide early stopping and threshold selection, but is
    # never used to fit the final pipeline. The final test remains untouched.
    preprocessor = pipeline.named_steps['preprocessor']
    preprocessor.fit(X_train, y_train)
    X_train_processed = preprocessor.transform(X_train)
    X_calibration_processed = preprocessor.transform(X_calibration)

    # Train the classifier directly with eval_set for early stopping
    classifier = pipeline.named_steps['classifier']
    classifier.fit(
        X_train_processed, y_train,
        eval_set=[(X_calibration_processed, y_calibration)],
        verbose=False
    )

    # Now fit the full pipeline on X_train (without early stopping eval_set, 
    # using the best n_estimators found)
    best_n = classifier.best_iteration + 1 if hasattr(classifier, 'best_iteration') else 200
    print(f"  Early stopping selected {best_n} trees (out of 500 max)")

    # Rebuild pipeline with the optimal n_estimators
    final_pipeline = build_pipeline(scale_pos_weight=scale_pos_weight)
    final_pipeline.set_params(
        classifier__n_estimators=best_n,
        classifier__early_stopping_rounds=None  # No early stopping on final fit
    )
    final_pipeline.fit(X_train, y_train)

    # ── Calibrate threshold, then lock it before final-test evaluation ──
    y_proba_calibration = final_pipeline.predict_proba(X_calibration)[:, 1]
    best_threshold, best_f1 = find_best_threshold(
        y_calibration, y_proba_calibration
    )
    calibration_metrics = evaluate_at_threshold(
        y_calibration, y_proba_calibration, best_threshold
    )
    print(
        f"Locked calibration threshold: {best_threshold:.4f} "
        f"(calibration F1={best_f1:.4f})"
    )

    # Score the untouched final test exactly once at the locked threshold.
    y_proba_test = final_pipeline.predict_proba(X_test)[:, 1]
    results = evaluate_at_threshold(y_test, y_proba_test, best_threshold)
    results['timestamp_parse_audit'] = {
        'nonempty_timestamps': int(timestamp_nonempty.sum()),
        'parse_failures': timestamp_parse_failures,
        'passed': timestamp_parse_failures == 0,
        'parser': "pandas mixed ISO-8601",
    }
    results['calibration_metrics'] = calibration_metrics
    results['threshold_source'] = 'campaign-disjoint calibration set'
    results['final_test_touched_during_selection'] = False
    results['confidence_intervals_95'] = bootstrap_metric_confidence_intervals(
        y_test,
        y_proba_test,
        best_threshold,
        groups=build_evaluation_groups(test_raw),
        n_bootstrap=500,
        confidence=0.95,
        seed=42,
    )

    # ── OVERFIT CHECK: compare train vs test performance ──
    y_proba_train = final_pipeline.predict_proba(X_train)[:, 1]
    y_pred_train = (y_proba_train >= best_threshold).astype(int)
    train_f1 = float(f1_score(y_train, y_pred_train, zero_division=0))
    overfit_gap = train_f1 - results['f1']

    results['train_f1'] = train_f1
    results['overfit_gap'] = round(overfit_gap, 4)
    results['best_n_estimators'] = best_n

    # ── Group CV on TRAINING DATA ONLY; calibration and test stay excluded ──
    print("Running 5-fold stratified group cross-validation on training only...")
    cv = make_stratified_group_kfold(n_splits=5, seed=42)
    cv_groups = build_evaluation_groups(train_raw)
    cv_f1_scores = []
    cv_audits = []

    for fold, (cv_train_idx, cv_val_idx) in enumerate(
        cv.split(X_train, y_train, groups=cv_groups), 1
    ):
        X_cv_train, X_cv_val = X_train.iloc[cv_train_idx], X_train.iloc[cv_val_idx]
        y_cv_train, y_cv_val = y_train.iloc[cv_train_idx], y_train.iloc[cv_val_idx]
        cv_audits.append(split_overlap_audit(train_raw, cv_train_idx, cv_val_idx))

        cv_pipeline = build_pipeline(scale_pos_weight=scale_pos_weight)
        cv_pipeline.set_params(
            classifier__n_estimators=best_n,
            classifier__early_stopping_rounds=None
        )
        cv_pipeline.fit(X_cv_train, y_cv_train)

        y_cv_proba = cv_pipeline.predict_proba(X_cv_val)[:, 1]
        y_cv_pred = (y_cv_proba >= best_threshold).astype(int)
        fold_f1 = f1_score(y_cv_val, y_cv_pred, zero_division=0)
        cv_f1_scores.append(fold_f1)
        print(f"  Fold {fold}: F1 = {fold_f1:.4f}")

    results['cv_f1_mean'] = round(float(np.mean(cv_f1_scores)), 4)
    results['cv_f1_std'] = round(float(np.std(cv_f1_scores)), 4)
    results['cv_f1_scores'] = [round(f, 4) for f in cv_f1_scores]
    results['split_audit'] = {
        'final_test': three_way_audit,
        'cross_validation': {
            'folds': len(cv_audits),
            'max_group_overlap_count': max(a['group_overlap_count'] for a in cv_audits),
            'max_fraud_campaign_overlap_count': max(
                a['fraud_campaign_overlap_count'] for a in cv_audits
            ),
            'zero_group_leakage_all_folds': all(
                a['zero_group_leakage'] for a in cv_audits
            ),
            'zero_campaign_leakage_all_folds': all(
                a['zero_campaign_leakage'] for a in cv_audits
            ),
        },
    }

    # ── Feature importance ──
    booster = final_pipeline.named_steps['classifier']
    importances = booster.feature_importances_

    # Get feature names from the preprocessor
    preprocessor_fitted = final_pipeline.named_steps['preprocessor']
    feature_names = []
    for name, transformer, columns in preprocessor_fitted.transformers_:
        if name == 'cat':
            ohe = transformer.named_steps['onehot']
            feature_names.extend(ohe.get_feature_names_out(columns))
        else:
            feature_names.extend(columns)

    if len(feature_names) == len(importances):
        feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        results['feature_importance'] = {str(k): round(float(v), 4) for k, v in feat_imp}
    else:
        results['feature_importance'] = {}

    print_results(results)

    # ── Save ──
    if save_model:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_bundle = {
            'pipeline': final_pipeline,
            'threshold': best_threshold,
            'threshold_source': 'campaign-disjoint calibration set',
            'training_protocol': '65/15/20 group-disjoint train/calibration/final-test',
        }
        atomic_joblib_dump(model_bundle, MODEL_PATH)
        # The ensemble's TransactionDetector prefers this explicit name. Keep the
        # two artifacts synchronized when this standalone/closed-loop trainer runs.
        atomic_joblib_dump(model_bundle, MODEL_DIR / "transaction_model.pkl")
        print(f"Model saved to: {MODEL_PATH}")

        atomic_write_json(RESULTS_PATH, results)
        print(f"Results saved to: {RESULTS_PATH}")

    return results


if __name__ == "__main__":
    train()
