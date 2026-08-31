"""Build a redistributable aggregate profile from a locally obtained BankSim CSV.

The raw third-party CSV is intentionally never copied into this repository.
Only empirical quantile samples and non-identifying aggregate counts are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _quantile_sample(values, points: int = 10_001) -> list[float]:
    clean = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return []
    return np.quantile(clean, np.linspace(0, 1, min(points, len(clean)))).round(8).tolist()


def _lorenz_curve(frequencies, points: int = 1_001) -> list[float]:
    values = np.sort(np.asarray(frequencies, dtype=float))
    if not len(values) or values.sum() <= 0:
        return []
    cumulative = np.concatenate([[0.0], np.cumsum(values) / values.sum()])
    population = np.linspace(0, 1, len(cumulative))
    return np.interp(np.linspace(0, 1, points), population, cumulative).round(8).tolist()


def build_profile(csv_path: Path) -> dict:
    required = {"step", "customer", "merchant", "amount", "fraud"}
    frame = pd.read_csv(csv_path, low_memory=False)
    missing = required - set(frame)
    if missing:
        raise ValueError(f"BankSim source missing columns: {sorted(missing)}")
    frame["fraud"] = pd.to_numeric(frame["fraud"], errors="raise").astype(int)
    legitimate = frame.loc[frame["fraud"].eq(0)].copy()
    legitimate["step"] = pd.to_numeric(legitimate["step"], errors="raise")
    observation_days = int(frame["step"].max() - frame["step"].min() + 1)
    customer_frequency = legitimate.groupby("customer").size().to_numpy(float)
    receiver_frequency = legitimate.groupby("merchant").size().to_numpy(float)
    interarrival = (
        legitimate.sort_values(["customer", "step"], kind="stable")
        .groupby("customer")["step"].diff().dropna().to_numpy(float) * 86_400
    )
    source_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "reference_id": "banksim-v1-aggregate-profile",
        "reference_type": "external_synthetic_structural_reference",
        "label": "BankSim public synthetic bank-payment reference",
        "source": {
            "paper_url": "https://www.msc-les.org/proceedings/emss/2014/EMSS2014.pdf",
            "dataset_page_url": "https://www.kaggle.com/datasets/ealaxi/banksim1",
            "temporary_analysis_copy_url": "https://github.com/niravdedhiya/Fraud-Detection-BankSim/raw/main/data/bs140513_032310.csv",
            "temporary_analysis_copy_sha256": source_hash,
            "license_or_access_terms": "Dataset-host access terms apply; raw CSV is not redistributed by this project",
            "created_from_raw_at_build_time": True,
        },
        "limitations": [
            "BankSim is synthetic data informed by aggregate bank-payment patterns, not raw production transactions.",
            "The profile contains aggregate empirical quantiles only; no raw transaction or customer identifiers are bundled.",
            "BankSim step values represent synthetic days, so hour-of-day and calendar weekday are unavailable.",
            "BankSim does not expose device, account-status, campaign, or interoperable payment-rail fields.",
        ],
        "rows": int(len(frame)),
        "legitimate_rows": int(len(legitimate)),
        "fraud_rows": int(frame["fraud"].sum()),
        "fraud_rate": float(frame["fraud"].mean()),
        "observation_days": observation_days,
        "entities": {
            "customers": int(frame["customer"].nunique()),
            "merchants": int(frame["merchant"].nunique()),
        },
        "legitimate_distribution_samples": {
            "customer_transaction_frequency_per_day": _quantile_sample(
                customer_frequency / observation_days
            ),
            "merchant_concentration_lorenz_curve": _lorenz_curve(receiver_frequency),
            "customer_interarrival_seconds": _quantile_sample(interarrival),
            "receiver_account_reuse_frequency_per_day": _quantile_sample(
                receiver_frequency / observation_days
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    profile = build_profile(args.source_csv)
    args.output_json.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
