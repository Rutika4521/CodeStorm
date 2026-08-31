"""Rehearse the judge-facing fast demo without mutating official artifacts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import pandas as pd

from fraud_detection.job_manager import cancel_job, get_job, start_job
from fraud_detection.run_registry import (
    OFFICIAL_POINTER, PROJECT_ROOT, get_official_run, sha256_file,
)


def rehearse(timeout_seconds: int = 120) -> dict:
    official = get_official_run(verify_hashes=True)
    if official is None:
        raise RuntimeError("Official run is missing or failed hash verification")
    pointer_before = sha256_file(OFFICIAL_POINTER)

    demo_path = PROJECT_ROOT / "demo_assets" / "fast_demo_10000.csv"
    demo_manifest_path = PROJECT_ROOT / "demo_assets" / "fast_demo_10000.manifest.json"
    demo_manifest = json.loads(demo_manifest_path.read_text(encoding="utf-8"))
    if sha256_file(demo_path) != demo_manifest["demo_dataset_sha256"]:
        raise RuntimeError("Precomputed demo hash mismatch")
    demo = pd.read_csv(demo_path, low_memory=False)
    if len(demo) != 10_000 or demo["fraud_type"].nunique() < 40:
        raise RuntimeError("Precomputed demo does not contain 10,000 rows and all 40 vectors")

    os.environ["FRAUD_MODEL_DIR"] = str(official / "models")
    from fraud_detection.inference import FraudDetector
    detector = FraudDetector(model_version=official.name)
    decision = detector.score_transaction({
        "txn_id": "demo-rehearsal-1", "sender_id": "DEMO-CUSTOMER",
        "sender_account": "DEMO-ACCOUNT", "receiver_id": "DEMO-MERCHANT",
        "sender_device_fingerprint": "DEMO-DEVICE", "sender_ip": "192.0.2.20",
        "amount": 250.0, "payment_rail": "CARD_CNP", "channel": "ONLINE",
        "auth_method": "PASSWORD", "currency": "USD", "receiver_mcc": "5411",
        "timestamp": "2026-01-15T14:30:00", "genai_artifact": {},
    })

    job_id = start_job("simulation", {
        "scenario": "full_spectrum", "seed": 42, "duration_days": 30,
        "base_txn_volume": 9_500, "fraud_rate": .015,
        "execution_mode": "fast_demo",
    })
    deadline = time.monotonic() + timeout_seconds
    while True:
        job = get_job(job_id)
        if job["status"] in {"complete", "failed", "cancelled"}:
            break
        if time.monotonic() >= deadline:
            cancel_job(job_id)
            raise TimeoutError(f"Fast demo job exceeded {timeout_seconds} seconds")
        time.sleep(.25)
    if job["status"] != "complete":
        raise RuntimeError(f"Fast demo job ended as {job['status']}: {job.get('error')}")
    result = job["result"]
    if not 5_000 <= result["rows"] <= 10_000:
        raise RuntimeError(f"Fast demo row count outside 5k–10k: {result['rows']}")
    if not result["statistical_audit_passed"]:
        raise RuntimeError("Fast demo statistical audit failed")
    if sha256_file(OFFICIAL_POINTER) != pointer_before:
        raise RuntimeError("Fast demo changed the official-run pointer")
    if get_official_run(verify_hashes=True) != official:
        raise RuntimeError("Fast demo changed or damaged official artifacts")
    return {
        "status": "PASS", "official_run": official.name,
        "precomputed_demo_rows": len(demo),
        "precomputed_vectors": int(demo["fraud_type"].nunique()),
        "live_background_job_id": job_id,
        "live_background_rows": result["rows"],
        "live_background_fraud_rows": result["fraud_rows"],
        "model_decision": decision.get("action"),
        "official_pointer_unchanged": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    print(json.dumps(rehearse(args.timeout), indent=2))
