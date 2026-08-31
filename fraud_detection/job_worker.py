"""Worker entry point for persistent background jobs."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import traceback

from fraud_detection.job_manager import JOBS_DIR, _job_dir
from fraud_detection.run_registry import atomic_write_json, get_official_run, sha256_file


class JobCancelled(RuntimeError):
    pass


_cancelled = False


def _handle_cancel(_signum, _frame) -> None:
    global _cancelled
    _cancelled = True
    raise JobCancelled("Cancellation requested")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _update(job_dir: Path, request: dict, status: str, progress: int, message: str,
            **extra) -> None:
    atomic_write_json(job_dir / "status.json", {
        "job_id": request["job_id"],
        "job_type": request["job_type"],
        "status": status,
        "progress": max(0, min(100, int(progress))),
        "message": message,
        "updated_at_utc": _now(),
        **extra,
    })


def _check_cancel(job_dir: Path) -> None:
    if _cancelled or (job_dir / "cancel_requested.json").exists():
        raise JobCancelled("Cancellation requested")


def _validate_dataset(path: Path, audit_path: Path) -> dict:
    import pandas as pd
    if not path.is_file() or not audit_path.is_file():
        raise RuntimeError("Simulation did not produce both dataset and validation report")
    df = pd.read_csv(path, nrows=5)
    required = {"txn_id", "timestamp", "amount", "is_fraud", "fraud_type"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(f"Generated dataset is missing required columns: {missing}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if "passed" not in audit:
        raise RuntimeError("Statistical validation report has no pass/fail result")
    if not audit["passed"]:
        raise RuntimeError(
            "Generated dataset failed its declared statistical profile validation; "
            "checkpoint was not committed"
        )
    return audit


def _simulation(job_dir: Path, request: dict, work: Path) -> dict:
    params = request["parameters"]
    _update(job_dir, request, "running", 5, "Initializing deterministic simulation")
    import fraud_sim.config as config
    from fraud_sim.scenarios.presets import PRESETS
    from fraud_sim.scenarios.runner import ScenarioRunner
    from fraud_sim.output.formatter import export_to_csv

    seed = int(params.get("seed", 42))
    scenario_name = str(params.get("scenario", "full_spectrum"))
    config.set_seed(seed)
    preset = PRESETS.get(scenario_name, PRESETS["real_world"])
    runner = ScenarioRunner(
        name=scenario_name,
        duration_days=int(params.get("duration_days", preset["duration_days"])),
        base_txn_volume=int(params.get("base_txn_volume", preset["base_txn_volume"])),
        fraud_mix=(params.get("fraud_mix") or preset["fraud_mix"]),
        fraud_rate=float(params.get("fraud_rate", preset["fraud_rate"])),
    )
    _update(job_dir, request, "running", 15, "Generating legitimate and fraud campaigns")
    dataset = runner.run()
    _check_cancel(job_dir)
    draft = work / "dataset.csv"
    export_to_csv(dataset, str(draft))
    draft_audit = work / "dataset.csv.validation.json"
    atomic_write_json(draft_audit, runner.statistical_audit)
    _update(job_dir, request, "running", 85, "Validating generated checkpoint")
    audit = _validate_dataset(draft, draft_audit)
    artifacts = job_dir / "artifacts"
    artifacts.mkdir()
    os.replace(draft, artifacts / "dataset.csv")
    os.replace(draft_audit, artifacts / "dataset.csv.validation.json")
    fraud_rows = sum(1 for transaction in dataset if transaction.is_fraud)
    return {
        "dataset_path": str(artifacts / "dataset.csv"),
        "audit_path": str(artifacts / "dataset.csv.validation.json"),
        "rows": len(dataset), "fraud_rows": fraud_rows,
        "statistical_audit_passed": bool(audit["passed"]),
    }


def _experiment(job_dir: Path, request: dict, _work: Path) -> dict:
    from fraud_detection.run_experiment import run_experiment
    params = request["parameters"]

    def progress(value: int, message: str) -> None:
        _check_cancel(job_dir)
        _update(job_dir, request, "running", value, message)

    run_dir = run_experiment(
        str(params.get("scenario", "full_spectrum")),
        int(params.get("seed", 42)),
        bool(params.get("promote", False)),
        progress_callback=progress,
    )
    return {"run_id": run_dir.name, "run_dir": str(run_dir),
            "promoted": bool(params.get("promote", False))}


def _closed_loop(job_dir: Path, request: dict, work: Path) -> dict:
    params = request["parameters"]
    official = get_official_run(verify_hashes=True)
    if official is None:
        raise RuntimeError("No complete, hash-verified official run is available")
    isolated_models = work / "models"
    shutil.copytree(official / "models", isolated_models)
    os.environ["FRAUD_MODEL_DIR"] = str(isolated_models)
    from fraud_detection.closed_loop import run_closed_loop

    execution_mode = str(params.get("execution_mode", "fast_demo"))
    demo_dataset = official.parent.parent / "demo_assets" / "fast_demo_10000.csv"
    from fraud_detection.prepare_demo_assets import demo_asset_matches_official
    demo_is_current = demo_asset_matches_official(official)
    source_dataset = (
        demo_dataset if execution_mode == "fast_demo" and demo_is_current
        else official / "dataset.csv"
    )

    _update(job_dir, request, "running", 10, "Carving isolated frozen holdout")
    results = run_closed_loop(
        source_dataset,
        n_iterations=int(params.get("n_iterations", 1)),
        base_volume=int(params.get("base_volume", 5_000)),
        mutation_policy=params.get("mutation_policy"),
        work_dir=work / "closed_loop",
        reuse_active_baseline=execution_mode == "fast_demo",
        progress_callback=lambda value, message: _update(
            job_dir, request, "running", value, message
        ),
    )
    _check_cancel(job_dir)
    if not results or not all("holdout_metrics" in item for item in results):
        raise RuntimeError("Closed loop finished without validated iteration metrics")
    artifacts = job_dir / "artifacts"
    artifacts.mkdir()
    results_path = artifacts / "closed_loop_results.json"
    atomic_write_json(results_path, results)
    official_manifest = json.loads((official / "manifest.json").read_text())
    final_record = results[-1]
    bundle_source = work / "closed_loop" / "selected_service_bundle.zip"
    if not bundle_source.is_file():
        raise RuntimeError("Closed loop did not seal a complete service bundle")
    bundle_target = artifacts / "selected_service_bundle.zip"
    shutil.copy2(bundle_source, bundle_target)
    promotion_eligible = bool(final_record.get("promotion_eligible", False))
    report_path = artifacts / "closed_loop_report.json"
    atomic_write_json(report_path, {
        "schema_version": 2,
        "status": "complete",
        "source_official_run": official.name,
        "source_dataset_sha256": sha256_file(source_dataset),
        "official_dataset_sha256": official_manifest["dataset_sha256"],
        "source_dataset_kind": (
            "precomputed fast demo" if source_dataset == demo_dataset
            else "official full-spectrum dataset"
        ),
        "source_manifest_sha256": official_manifest["source_manifest_sha256"],
        "closed_loop_source_sha256": sha256_file(
            Path(__file__).resolve().parent / "closed_loop.py"
        ),
        "results_sha256": sha256_file(results_path),
        "iterations": len(results),
        "served_system_hardening": True,
        "retrained_components": [
            "transaction", "behavioral", "ensemble_weights", "service_threshold"
        ],
        "evaluation_semantics": "chronological one-event streaming replay",
        "selected_service_bundle": {
            "path": bundle_target.name,
            "sha256": sha256_file(bundle_target),
        },
        "promotion_policy": "only final-audit SUCCESS is eligible",
        "promotion_eligible": promotion_eligible,
        "accepted_iterations": [
            int(row["iteration"]) for row in results if row.get("accepted")
        ],
        "final_audit_outcome": final_record.get("final_audit_outcome"),
        "final_audit_policy": final_record.get("final_audit_policy"),
        "final_audit_metric_delta_intervals": final_record.get(
            "final_audit_metric_delta_intervals"
        ),
        "final_audit_used_for_selection": False,
        "model_selection_locked_before_final_audit": bool(
            final_record.get("model_selection_locked_before_final_audit")
        ),
        "no_post_audit_retuning": bool(final_record.get("no_post_audit_retuning")),
    })
    return {"results_path": str(artifacts / "closed_loop_results.json"),
            "report_path": str(report_path),
            "service_bundle_path": str(bundle_target),
            "promotion_eligible": promotion_eligible,
            "iterations": len(results), "official_run": official.name,
            "source_dataset": str(source_dataset), "execution_mode": execution_mode}


def _benchmark(job_dir: Path, request: dict, _work: Path) -> dict:
    from fraud_detection.benchmark_service import benchmark
    params = request["parameters"]
    _update(job_dir, request, "running", 10, "Warming isolated scoring workers")
    result = benchmark(
        requests=int(params.get("requests", 10_000)),
        concurrency=int(params.get("concurrency", 4)),
        warmup=int(params.get("warmup", 500)),
        executor_type=str(params.get("executor_type", "process")),
    )
    artifacts = job_dir / "artifacts"
    artifacts.mkdir()
    atomic_write_json(artifacts / "benchmark.json", result)
    return {"results_path": str(artifacts / "benchmark.json"), **result}


TASKS = {
    "simulation": _simulation,
    "experiment": _experiment,
    "closed_loop": _closed_loop,
    "benchmark": _benchmark,
}


def run_job(job_id: str) -> None:
    signal.signal(signal.SIGTERM, _handle_cancel)
    signal.signal(signal.SIGINT, _handle_cancel)
    job_dir = _job_dir(job_id)
    request = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
    work = job_dir / "work"
    work.mkdir()
    try:
        _update(job_dir, request, "running", 1, "Worker started", pid=os.getpid())
        result = TASKS[request["job_type"]](job_dir, request, work)
        _check_cancel(job_dir)
        atomic_write_json(job_dir / "result.json", result)
        _update(job_dir, request, "complete", 100, "Validated artifacts committed",
                result=result, completed_at_utc=_now())
    except JobCancelled as exc:
        _update(job_dir, request, "cancelled", 0, str(exc), cancelled_at_utc=_now())
    except BaseException as exc:
        traceback.print_exc()
        _update(job_dir, request, "failed", 0, "Background job failed",
                error=f"{type(exc).__name__}: {exc}", failed_at_utc=_now(),
                recovery=(
                    "The official model was not changed. Inspect worker.log, verify the official "
                    "run, then retry Fast Demo mode. Failed work files were removed."
                ))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    run_job(args.job_id)
