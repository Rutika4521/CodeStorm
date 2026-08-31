"""Aggregate five or more immutable, source-identical official-seed candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fraud_detection.run_registry import RUNS_DIR, atomic_write_json


METRICS = ("f1", "precision", "recall", "pr_auc", "roc_auc", "fpr")


def aggregate_runs(run_dirs: list[Path]) -> dict:
    if len(run_dirs) < 5:
        raise ValueError("generalization summary requires at least five independent runs")
    records = []
    source_hashes = set()
    seeds = set()
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"run is not complete: {run_dir}")
        source_hashes.add(manifest["source_manifest_sha256"])
        if manifest["seed"] in seeds:
            raise ValueError(f"duplicate seed: {manifest['seed']}")
        seeds.add(manifest["seed"])
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        ensemble = metrics["ensemble"]
        vectors = ensemble["vector_evaluation"]
        records.append({
            "run_id": manifest["run_id"], "seed": manifest["seed"],
            "dataset_sha256": manifest["dataset_sha256"],
            **{metric: float(ensemble[metric]) for metric in METRICS},
            "macro_vector_recall": float(vectors["macro_recall"]),
            "worst_vector_recall": float(vectors["worst_vector_recall"]),
        })
    if len(source_hashes) != 1:
        raise ValueError("all seed runs must have the exact same source manifest")
    aggregate = {}
    for metric in (*METRICS, "macro_vector_recall", "worst_vector_recall"):
        values = np.asarray([row[metric] for row in records], dtype=float)
        aggregate[metric] = {
            "mean": float(values.mean()),
            "standard_deviation": float(values.std(ddof=1)),
            "worst": float(values.max() if metric == "fpr" else values.min()),
        }
    return {
        "schema_version": 1,
        "claim": "same-simulator campaign-disjoint performance across independent seeds",
        "run_count": len(records),
        "source_manifest_sha256": next(iter(source_hashes)),
        "selection_policy": "descriptive aggregation only; no best-seed selection",
        "runs": sorted(records, key=lambda row: row["seed"]),
        "aggregate": aggregate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_dirs = [RUNS_DIR / run_id for run_id in args.run_ids]
    report = aggregate_runs(run_dirs)
    output = args.output or RUNS_DIR / "evaluations" / (
        f"{report['source_manifest_sha256'][:12]}-five-seed-summary.json"
    )
    atomic_write_json(output, report)
    print(output)


if __name__ == "__main__":
    main()
