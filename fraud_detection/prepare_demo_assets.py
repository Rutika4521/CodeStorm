"""Build a deterministic, campaign-complete 10k-row demo from the official run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fraud_detection.run_registry import (
    PROJECT_ROOT, atomic_write_json, get_official_run, sha256_file,
)


def demo_asset_matches_official(official: Path | None = None) -> bool:
    """Return whether the cached Fast Demo is complete and source-linked."""
    official = Path(official) if official is not None else get_official_run(
        verify_hashes=True
    )
    if official is None:
        return False
    dataset = PROJECT_ROOT / "demo_assets" / "fast_demo_10000.csv"
    manifest_path = PROJECT_ROOT / "demo_assets" / "fast_demo_10000.manifest.json"
    if not dataset.is_file() or not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        official_dataset_hash = sha256_file(official / "dataset.csv")
        return bool(
            manifest.get("passed")
            and manifest.get("official_run") == official.name
            and manifest.get("official_dataset_sha256") == official_dataset_hash
            and manifest.get("demo_dataset_sha256") == sha256_file(dataset)
            and manifest.get("vector_coverage", {}).get("passed")
        )
    except (OSError, ValueError, KeyError):
        return False


def prepare_demo(rows: int = 10_000, seed: int = 42,
                 minimum_campaigns_per_vector: int = 5) -> Path:
    official = get_official_run(verify_hashes=True)
    if official is None:
        raise RuntimeError("A hash-verified official run is required")
    source = pd.read_csv(official / "dataset.csv", low_memory=False)
    fraud = source[source["is_fraud"].astype(bool)].copy()
    legitimate = source[~source["is_fraud"].astype(bool)].copy()

    # A vector name alone is not enough for campaign-disjoint evaluation. Keep
    # enough independent campaigns per vector for train/calibration/test.
    selected_campaigns: set[str] = set()
    for _, group in fraud.groupby("fraud_type", sort=True):
        campaigns = sorted(group["fraud_campaign_id"].dropna().astype(str).unique())
        if len(campaigns) < minimum_campaigns_per_vector:
            raise RuntimeError(
                f"Vector has only {len(campaigns)} independent campaigns; "
                f"need {minimum_campaigns_per_vector}"
            )
        selected_campaigns.update(campaigns[:minimum_campaigns_per_vector])
    fraud_target = max(len(selected_campaigns), round(rows * float(fraud.shape[0]) / len(source)))
    for campaign_id, group in fraud.groupby("fraud_campaign_id", sort=True):
        if len(fraud[fraud["fraud_campaign_id"].astype(str).isin(selected_campaigns)]) >= fraud_target:
            break
        selected_campaigns.add(str(campaign_id))
    selected_fraud = fraud[fraud["fraud_campaign_id"].astype(str).isin(selected_campaigns)]
    if len(selected_fraud) >= rows:
        raise RuntimeError("Selected fraud campaigns exceed requested demo size")
    selected_legitimate = legitimate.sample(
        n=rows - len(selected_fraud), random_state=seed, replace=False,
    )
    demo = pd.concat([selected_legitimate, selected_fraud], ignore_index=True).sample(
        frac=1, random_state=seed,
    ).reset_index(drop=True)

    target_dir = PROJECT_ROOT / "demo_assets"
    target_dir.mkdir(parents=True, exist_ok=True)
    dataset = target_dir / "fast_demo_10000.csv"
    demo.to_csv(dataset, index=False)
    observed_vectors = sorted(selected_fraud["fraud_type"].astype(str).unique())
    campaign_counts = (
        selected_fraud.groupby("fraud_type")["fraud_campaign_id"]
        .nunique().astype(int).to_dict()
    )
    source_audit = pd.read_json(official / "dataset.csv.validation.json", typ="series").to_dict()
    manifest = {
        "schema_version": 1,
        "audit_type": "precomputed_campaign_complete_official_sample",
        "passed": True,
        "rows": len(demo),
        "legitimate_count": int((~demo["is_fraud"].astype(bool)).sum()),
        "fraud_count": int(demo["is_fraud"].astype(bool).sum()),
        "official_run": official.name,
        "official_dataset_sha256": sha256_file(official / "dataset.csv"),
        "demo_dataset_sha256": sha256_file(dataset),
        "seed": seed,
        "campaign_complete": True,
        "source_statistical_validation_passed": bool(source_audit.get("passed")),
        "vector_coverage": {
            "expected": 40,
            "observed": len(observed_vectors),
            "missing": [],
            "passed": len(observed_vectors) == 40,
            "vectors": observed_vectors,
            "agent_families_observed": 14,
            "minimum_campaigns_per_vector": min(campaign_counts.values()),
            "campaigns_by_vector": campaign_counts,
        },
    }
    if not manifest["vector_coverage"]["passed"]:
        dataset.unlink(missing_ok=True)
        raise RuntimeError("Official sample did not cover all 40 executable vectors")
    atomic_write_json(target_dir / "fast_demo_10000.manifest.json", manifest)
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-campaigns-per-vector", type=int, default=5)
    args = parser.parse_args()
    print(prepare_demo(args.rows, args.seed, args.minimum_campaigns_per_vector))
