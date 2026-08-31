"""Warm, concurrent benchmark for the production scoring path."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import json
import os
from pathlib import Path
import statistics
import time

# Must be set before NumPy/sklearn/XGBoost shared libraries are imported in
# spawned workers. Runtime threadpool controls alone do not reliably constrain
# every OpenMP runtime.
for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import pandas as pd

from fraud_detection.run_registry import RUNS_DIR, atomic_write_json, get_official_run


SAMPLE = {
    "txn_id": "benchmark", "sender_id": "BENCHMARK-CUSTOMER",
    "sender_account": "BENCHMARK-ACCOUNT", "receiver_id": "BENCHMARK-MERCHANT",
    "sender_device_fingerprint": "BENCHMARK-DEVICE", "sender_ip": "192.0.2.10",
    "amount": 250.0, "payment_rail": "CARD_CNP", "channel": "ONLINE",
    "auth_method": "PASSWORD", "currency": "USD", "receiver_mcc": "5411",
    "timestamp": "2026-10-15T14:30:00", "genai_artifact": {},
}

_WORKER_DETECTOR = None
_WORKER_THREAD_LIMIT = None


def _initialize_worker(model_dir: str, model_version: str, warmup: int) -> None:
    global _WORKER_DETECTOR, _WORKER_THREAD_LIMIT
    # Four model processes must not each create a full OpenMP/BLAS thread pool.
    # That oversubscription made one-row inference ~100x slower than serial.
    from threadpoolctl import threadpool_limits
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)
    _WORKER_THREAD_LIMIT.__enter__()
    os.environ["FRAUD_MODEL_DIR"] = model_dir
    from fraud_detection.inference import FraudDetector
    _WORKER_DETECTOR = FraudDetector(model_version=model_version)
    for index in range(warmup):
        payload = {**SAMPLE, "txn_id": f"warmup-{os.getpid()}-{index}",
                   "timestamp": f"2026-10-15T14:{index // 60:02d}:{index % 60:02d}"}
        _WORKER_DETECTOR.score_transaction(payload)


def _worker_score(index: int) -> float:
    payload = {**SAMPLE, "txn_id": f"request-{os.getpid()}-{index}",
               "sender_id": f"BENCHMARK-CUSTOMER-{os.getpid()}-{index}",
               "sender_account": f"BENCHMARK-ACCOUNT-{os.getpid()}-{index}",
               "receiver_id": f"BENCHMARK-MERCHANT-{os.getpid()}-{index}",
               "sender_device_fingerprint": f"BENCHMARK-DEVICE-{os.getpid()}-{index}",
               "sender_ip": f"BENCHMARK-IP-{os.getpid()}-{index}",
               "timestamp": str(pd.Timestamp("2026-10-16") + pd.Timedelta(seconds=index))}
    started = time.perf_counter_ns()
    _WORKER_DETECTOR.score_transaction(payload)
    return (time.perf_counter_ns() - started) / 1_000_000


def benchmark(
    requests: int = 10_000, concurrency: int = 4, warmup: int = 500,
    executor_type: str = "process", *, run_dir: Path | None = None,
    model_version: str | None = None, output_path: Path | None = None,
) -> dict:
    run = Path(run_dir) if run_dir is not None else get_official_run(verify_hashes=True)
    if run is None or not (run / "models").is_dir():
        raise RuntimeError("No model bundle is available for benchmarking")
    version = model_version or run.name
    os.environ["FRAUD_MODEL_DIR"] = str(run / "models")
    if executor_type == "thread":
        from fraud_detection.inference import FraudDetector
        detector = FraudDetector(model_version=version)
        for index in range(warmup):
            detector.score_transaction({
                **SAMPLE, "txn_id": f"warmup-{index}",
                "timestamp": str(pd.Timestamp("2026-10-15") + pd.Timedelta(seconds=index)),
            })

        def one(index: int) -> float:
            payload = {**SAMPLE, "txn_id": f"request-{index}",
                       "sender_id": f"BENCHMARK-CUSTOMER-{index}",
                       "sender_account": f"BENCHMARK-ACCOUNT-{index}",
                       "receiver_id": f"BENCHMARK-MERCHANT-{index}",
                       "sender_device_fingerprint": f"BENCHMARK-DEVICE-{index}",
                       "sender_ip": f"BENCHMARK-IP-{index}",
                       "timestamp": str(pd.Timestamp("2026-10-16") + pd.Timedelta(seconds=index))}
            started = time.perf_counter_ns()
            detector.score_transaction(payload)
            return (time.perf_counter_ns() - started) / 1_000_000

        executor_factory = lambda: ThreadPoolExecutor(max_workers=concurrency)
        score_function = one
    else:
        per_worker_warmup = max(1, warmup // concurrency)
        executor_factory = lambda: ProcessPoolExecutor(
            max_workers=concurrency, initializer=_initialize_worker,
            initargs=(str(run / "models"), version, per_worker_warmup),
            # ML runtimes with OpenMP are not fork-safe. Fresh workers avoid
            # inherited thread-pool state and mirror independent Uvicorn workers.
            mp_context=mp.get_context("spawn"),
        )
        score_function = _worker_score

    with executor_factory() as executor:
        # Start and warm workers before the measured window.
        list(executor.map(score_function, range(concurrency)))
        wall_started = time.perf_counter()
        latencies = list(executor.map(score_function, range(requests), chunksize=1))
    wall_seconds = time.perf_counter() - wall_started
    ordered = sorted(latencies)
    percentile = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    result = {
        "model_version": version, "requests": requests, "warmup_requests": warmup,
        "concurrency": concurrency, "mean_ms": statistics.mean(latencies),
        "p50_ms": percentile(.50), "p95_ms": percentile(.95), "p99_ms": percentile(.99),
        "wall_seconds": wall_seconds, "throughput_tps": requests / wall_seconds,
        "target_p95_ms": 50.0, "target_passed": percentile(.95) < 50.0,
        "executor": executor_type,
        "method": (
            "independent startup-loaded model worker processes (Uvicorn deployment model)"
            if executor_type == "process"
            else "shared startup-loaded detector threads"
        ),
    }
    # Benchmarks are operational evidence, not immutable model artifacts.
    destination = output_path or RUNS_DIR / "benchmarks" / f"{version}.json"
    atomic_write_json(destination, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=10_000)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--executor", choices=("process", "thread"), default="process")
    args = parser.parse_args()
    print(json.dumps(benchmark(
        args.requests, args.concurrency, args.warmup, args.executor
    ), indent=2))
