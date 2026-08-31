"""Model-faithful global SHAP explanations for the transaction detector."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.train import load_and_engineer_features


def transaction_shap_importance(
    model_path: Path,
    data_path: Path,
    *,
    fraud_samples: int = 100,
    legitimate_samples: int = 100,
    seed: int = 42,
    top_n: int = 12,
) -> pd.DataFrame:
    """Explain the saved detector itself, without fitting a substitute model."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - installation-specific
        raise RuntimeError(
            "SHAP is not installed. Install the pinned project requirements."
        ) from exc

    artifact = joblib.load(Path(model_path))
    pipeline = artifact.get("pipeline") if isinstance(artifact, dict) else artifact
    if not hasattr(pipeline, "named_steps"):
        raise ValueError("Transaction artifact does not contain an explainable pipeline")
    preprocessor = pipeline.named_steps.get("preprocessor")
    classifier = pipeline.named_steps.get("classifier")
    if preprocessor is None or classifier is None:
        raise ValueError("Transaction pipeline is missing preprocessor/classifier steps")

    features, labels = load_and_engineer_features(Path(data_path))
    fraud_index = labels[labels == 1].index[:fraud_samples]
    legitimate_pool = labels[labels == 0]
    legitimate_index = legitimate_pool.sample(
        min(legitimate_samples, len(legitimate_pool)), random_state=seed
    ).index
    sample_index = fraud_index.tolist() + legitimate_index.tolist()
    if not sample_index:
        raise ValueError("No rows are available for explainability")
    sample = features.loc[sample_index]
    transformed = preprocessor.transform(sample)
    feature_names = preprocessor.get_feature_names_out()

    explanation = shap.TreeExplainer(classifier).shap_values(transformed)
    if isinstance(explanation, list):
        explanation = explanation[-1]
    values = np.asarray(explanation)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.shape[1] != len(feature_names):
        raise ValueError("SHAP output and transformed feature names do not align")
    return (
        pd.DataFrame({
            "Feature": feature_names,
            "SHAP Importance": np.abs(values).mean(axis=0),
        })
        .sort_values("SHAP Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
