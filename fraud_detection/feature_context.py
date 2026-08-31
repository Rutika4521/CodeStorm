"""Shared, vectorized parsing for live detector inference."""
from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd


def parse_artifact(value) -> dict:
    if value is None or isinstance(value, float):
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class FeatureContext:
    """Artifact fields parsed once and shared by every specialist."""

    artifacts: tuple[dict, ...]
    modalities: np.ndarray
    texts: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "FeatureContext":
        values = frame.get("genai_artifact", pd.Series([{}] * len(frame), index=frame.index))
        artifacts = tuple(values.map(parse_artifact).tolist())
        modalities = np.fromiter(
            (str(item.get("modality", "")) for item in artifacts),
            dtype=object, count=len(artifacts),
        )
        texts = np.fromiter(
            (
                " ".join(str(item.get(key, "")) for key in ("subject", "content")).strip()
                for item in artifacts
            ),
            dtype=object, count=len(artifacts),
        )
        return cls(artifacts=artifacts, modalities=modalities, texts=texts)

