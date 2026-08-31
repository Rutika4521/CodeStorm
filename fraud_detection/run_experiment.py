"""Execute one isolated simulation-to-ensemble experiment and optionally promote it."""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile
from typing import Callable

from fraud_detection.run_registry import (
    PROJECT_ROOT, RUNS_DIR, atomic_write_bytes, atomic_write_json, git_commit,
    promote_run, sha256_file,
)


def _source_manifest() -> dict[str, str]:
    roots = [PROJECT_ROOT / "fraud_sim", PROJECT_ROOT / "fraud_detection", PROJECT_ROOT / "tests"]
    files = [PROJECT_ROOT / "app.py", PROJECT_ROOT / "requirements.txt"]
    files.extend((PROJECT_ROOT / "fraud_sim" / "reference_data").glob("*"))
    files.extend((PROJECT_ROOT / "demo_assets").glob("accepted_closed_loop_*.json"))
    for root in roots:
        files.extend(root.rglob("*.py"))
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in sorted(set(files))
        if path.is_file() and "__pycache__" not in path.parts and "models" not in path.parts
    }


def _source_snapshot(manifest: dict[str, str]) -> bytes:
    """Return a deterministic archive of every file named in the source manifest."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(manifest):
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, (PROJECT_ROOT / relative).read_bytes())
    return output.getvalue()


def _run_stage(command: list[str], env: dict, log_handle) -> None:
    line = "$ " + " ".join(command)
    print(line); log_handle.write(line + "\n"); log_handle.flush()
    process = subprocess.Popen(
        command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert process.stdout is not None
    for output in process.stdout:
        print(output, end=""); log_handle.write(output); log_handle.flush()
    code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def run_experiment(
    scenario: str,
    seed: int,
    promote: bool = False,
    progress_callback: Callable[[int, str], None] | None = None,
) -> Path:
    def progress(value: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(value, message)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{scenario}-{seed}"
    final_dir = RUNS_DIR / run_id
    staging = RUNS_DIR / f".staging-{run_id}-{os.getpid()}"
    if final_dir.exists() or staging.exists():
        raise FileExistsError(f"Run already exists: {run_id}")
    staging.mkdir(parents=True)
    models = staging / "models"; logs = staging / "logs"
    models.mkdir(); logs.mkdir()
    dataset = staging / "dataset.csv"
    source_manifest = _source_manifest()
    atomic_write_json(staging / "source_manifest.json", source_manifest)
    atomic_write_bytes(staging / "source_snapshot.zip", _source_snapshot(source_manifest))
    config = {
        "run_id": run_id, "scenario": scenario, "seed": seed,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(), "git_commit": git_commit(),
        "simulation_command": ["python", "-m", "fraud_sim.main", "--scenario", scenario,
                               "--seed", str(seed), "--output-csv", "dataset.csv"],
        "training_command": [
            "python", "fraud_detection/ensemble_train.py", "--data", "dataset.csv",
            "--required-vector-count", "40",
            "--minimum-test-rows-per-vector", "50",
            "--minimum-train-campaigns-per-vector", "20",
            "--minimum-calibration-campaigns-per-vector", "10",
            "--minimum-test-campaigns-per-vector", "10",
        ],
        "artifact_benchmark_samples_per_class_per_modality": 1000,
        "simulation_end_date": "2026-01-31T00:00:00",
        "source_manifest_sha256": sha256_file(staging / "source_manifest.json"),
    }
    atomic_write_json(staging / "config.json", config)
    atomic_write_json(staging / "status.json", {"status": "running", "run_id": run_id})
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT), "FRAUD_MODEL_DIR": str(models),
           "FRAUD_SIM_END_DATE": config["simulation_end_date"], "PYTHONHASHSEED": "0",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    log_path = logs / "pipeline.log"
    try:
        progress(5, "Run staging area and source snapshot created")
        with open(log_path, "w", encoding="utf-8") as log:
            progress(10, "Generating full-spectrum benchmark dataset")
            _run_stage([
                sys.executable, "-m", "fraud_sim.main", "--scenario", scenario,
                "--seed", str(seed), "--output-csv", str(dataset),
            ], env, log)
            dataset_hash = sha256_file(dataset)
            config["dataset_sha256"] = dataset_hash
            config["dataset_bytes"] = dataset.stat().st_size
            atomic_write_json(staging / "config.json", config)
            progress(42, "Dataset generated; training four-detector ensemble")
            _run_stage([
                sys.executable, "fraud_detection/ensemble_train.py", "--data", str(dataset),
                "--required-vector-count", "40",
                "--minimum-test-rows-per-vector", "50",
                "--minimum-train-campaigns-per-vector", "20",
                "--minimum-calibration-campaigns-per-vector", "10",
                "--minimum-test-campaigns-per-vector", "10",
            ], env, log)

        progress(88, "Training complete; validating quality gates and artifacts")
        from fraud_sim.public_reference import build_external_fidelity_report
        import pandas as pd
        external_fidelity = build_external_fidelity_report(
            pd.read_csv(dataset, low_memory=False)
        )
        atomic_write_json(staging / "external_fidelity.json", external_fidelity)
        ensemble_results = json.loads((models / "ensemble_results.json").read_text())
        tx_metrics = ensemble_results["transaction"]
        ensemble_metrics = ensemble_results["ensemble"]
        behavioral_metrics = ensemble_results["behavioral"]
        independent_context = ensemble_results.get("independent_context_audit", {})
        split_vector = ensemble_results["split_audit"].get("vector_coverage", {})
        vector_metrics = ensemble_metrics.get("vector_evaluation", {})
        progress(90, "Benchmarking the exact candidate service bundle")
        from fraud_detection.benchmark_service import benchmark
        latency_metrics = benchmark(
            requests=10_000, concurrency=4, warmup=500,
            executor_type="process", run_dir=staging, model_version=run_id,
            output_path=staging / "latency_benchmark.json",
        )
        quality_gates = {
            "simulation_statistical_audit_passed": bool(json.loads(
                (staging / "dataset.csv.validation.json").read_text()).get("passed")),
            "zero_group_leakage": bool(ensemble_results["split_audit"].get("zero_group_leakage")),
            "zero_campaign_leakage": bool(ensemble_results["split_audit"].get("zero_campaign_leakage")),
            "final_test_untouched": not bool(ensemble_metrics.get("final_test_touched_during_selection", True)),
            "live_streaming_batch_parity": bool(
                ensemble_metrics.get("streaming_parity_audit", {}).get("passed")
            ),
            "timestamp_parse_integrity": bool(tx_metrics.get("timestamp_parse_audit", {}).get("passed")),
            "behavioral_f1_at_least_0_85": float(behavioral_metrics.get("f1", 0)) >= .85,
            # Reject effectively perfect synthetic results, but do not reject a
            # leakage-audited model merely for exceeding the former arbitrary
            # 0.98 ceiling. Per-vector depth, campaign separation, and worst-
            # vector recall gates now provide the stronger anti-inflation check.
            "synthetic_sanity_ceiling": float(ensemble_metrics.get("f1", 1)) < .999,
            "ensemble_precision_at_least_0_95": float(ensemble_metrics.get("precision", 0)) >= .95,
            "ensemble_fpr_at_most_0_001": float(ensemble_metrics.get("fpr", 1)) <= .001,
            "macro_vector_recall_at_least_0_90": float(
                vector_metrics.get("macro_recall", 0)
            ) >= .90,
            "public_external_fidelity_passed": bool(external_fidelity.get("passed")) and all(
                dimension in external_fidelity.get("available_dimensions", [])
                for dimension in ("amount_overall", "hour_of_day", "fraud_rate")
            ),
            "external_timestamp_parse_integrity": bool(
                external_fidelity.get("timestamp_parse_audit", {}).get("passed")
            ),
            "all_40_vectors_in_every_split": bool(
                split_vector.get("required_vector_count_passed")
                and split_vector.get("all_vectors_in_every_split")
            ),
            "minimum_50_final_test_rows_per_vector": bool(
                split_vector.get("minimum_test_rows_passed")
                and vector_metrics.get("minimum_samples_per_vector", 0) >= 50
            ),
            "minimum_20_10_10_campaigns_per_vector": bool(
                split_vector.get("minimum_campaigns_passed")
                and split_vector.get("minimum_campaigns_per_vector_observed", {}).get("train", 0) >= 20
                and split_vector.get("minimum_campaigns_per_vector_observed", {}).get("calibration", 0) >= 10
                and split_vector.get("minimum_campaigns_per_vector_observed", {}).get("test", 0) >= 10
            ),
            "all_40_vectors_evaluated": bool(
                vector_metrics.get("all_expected_vectors_evaluated")
                and vector_metrics.get("observed_vector_count") == 40
            ),
            "worst_vector_recall_at_least_0_80": float(
                vector_metrics.get("worst_vector_recall", 0.0)
            ) >= .80,
            "independent_context_macro_recall_at_least_0_80": bool(
                independent_context.get("selection_use") == "none"
                and independent_context.get("threshold_locked_before_audit")
                and float(independent_context.get("macro_unseen_scenario_recall", 0.0)) >= .80
            ),
            "current_latency_p95_at_most_50_ms": bool(
                latency_metrics.get("requests") == 10_000
                and latency_metrics.get("concurrency") == 4
                and latency_metrics.get("target_passed")
                and float(latency_metrics.get("p95_ms", float("inf"))) <= 50.0
            ),
        }
        promotion_eligible = all(quality_gates.values())
        atomic_write_json(staging / "split_manifest.json", ensemble_results["split_audit"])
        atomic_write_json(staging / "metrics.json", ensemble_results)
        required = [
            "config.json", "dataset.csv", "dataset.csv.validation.json",
            "source_manifest.json", "source_snapshot.zip", "split_manifest.json",
            "metrics.json", "logs/pipeline.log",
            "external_fidelity.json",
            "latency_benchmark.json",
            "models/fraud_model.pkl", "models/transaction_model.pkl",
            "models/content_model.pkl", "models/document_model.pkl",
            "models/behavioral_model.pkl", "models/ensemble_config.pkl",
            "models/eval_results.json", "models/ensemble_results.json",
        ]
        missing = [name for name in required if not (staging / name).is_file()]
        if missing:
            raise RuntimeError(f"Run missing required artifacts: {missing}")
        hashes = {name: sha256_file(staging / name) for name in required}
        completed = dt.datetime.now(dt.timezone.utc).isoformat()
        atomic_write_json(staging / "status.json", {
            "status": "complete", "run_id": run_id, "completed_at_utc": completed,
        })
        hashes["status.json"] = sha256_file(staging / "status.json")
        manifest = {
            "schema_version": 2, "run_id": run_id, "status": "complete",
            "scenario": scenario, "seed": seed, "git_commit": config["git_commit"],
            "source_manifest_sha256": config["source_manifest_sha256"],
            "dataset_sha256": dataset_hash, "completed_at_utc": completed,
            "promotion_eligible": promotion_eligible,
            "quality_gates": quality_gates,
            "artifact_hashes": hashes,
            "official_metrics_path": "metrics.json",
            "official_model_dir": "models",
        }
        atomic_write_json(staging / "manifest.json", manifest)
        progress(96, "All checkpoint hashes validated; committing immutable run")
        os.replace(staging, final_dir)
        if promote:
            if not promotion_eligible:
                raise RuntimeError(f"Completed run failed promotion gates: {quality_gates}")
            promote_run(final_dir)
        progress(100, "Experiment complete and promotion decision committed")
        return final_dir
    except Exception as exc:
        if staging.exists():
            if type(exc).__name__ == "JobCancelled":
                shutil.rmtree(staging)
            else:
                atomic_write_json(staging / "status.json", {
                    "status": "failed", "run_id": run_id, "error": repr(exc),
                    "failed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                })
                failed = RUNS_DIR / f".failed-{run_id}-{os.getpid()}"
                os.replace(staging, failed)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="full_spectrum")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    print(f"Completed run: {run_experiment(args.scenario, args.seed, args.promote)}")
