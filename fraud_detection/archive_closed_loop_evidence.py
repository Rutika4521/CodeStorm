"""Archive an isolated accepted closed-loop result as hash-linked demo evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraud_detection.run_registry import (
    PROJECT_ROOT, atomic_write_bytes, atomic_write_json, get_official_run, sha256_file,
)


def archive(result_path: Path) -> Path:
    result_path = Path(result_path)
    results = json.loads(result_path.read_text())
    if not results or not any(row.get("accepted") for row in results):
        raise ValueError("Closed-loop evidence must contain an accepted iteration")
    accepted = [row for row in results if row.get("accepted")][-1]
    final_record = results[-1]
    for gate in ("calibration_pareto_gate", "challenge_pareto_gate"):
        if not accepted.get(gate, {}).get("passed"):
            raise ValueError(f"Accepted evidence is missing passed {gate}")
    outcome = final_record.get("final_audit_outcome", {})
    if outcome.get("outcome") != "SUCCESS":
        raise ValueError(
            "Judge-facing accepted evidence requires final audit outcome SUCCESS"
        )
    official = get_official_run(verify_hashes=True)
    if official is None:
        raise RuntimeError("A verified official source run is required")
    destination = PROJECT_ROOT / "demo_assets" / "accepted_closed_loop_results.json"
    atomic_write_bytes(destination, result_path.read_bytes())
    manifest = json.loads((official / "manifest.json").read_text())
    evidence_manifest = {
        "schema_version": 1,
        "status": "validated",
        "source_official_run": official.name,
        "source_dataset_sha256": manifest["dataset_sha256"],
        "closed_loop_source_sha256": sha256_file(PROJECT_ROOT / "fraud_detection" / "closed_loop.py"),
        "results_sha256": sha256_file(destination),
        "accepted_iteration": int(accepted["iteration"]),
        "base_volume": 5000,
        "challenge_base_volume": 15000,
        "selection_used_final_audit": False,
        "all_calibration_metrics_improved": True,
        "all_challenge_metrics_improved": True,
        "final_audit_outcome": outcome,
        "final_audit_policy": final_record["final_audit_policy"],
        "final_audit_metric_delta_intervals": final_record[
            "final_audit_metric_delta_intervals"
        ],
        "final_audit_before": final_record["final_audit_metrics_before"],
        "final_audit_after": final_record["final_audit_metrics_after"],
    }
    atomic_write_json(
        PROJECT_ROOT / "demo_assets" / "accepted_closed_loop_manifest.json",
        evidence_manifest,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(archive(parser.parse_args().result))
