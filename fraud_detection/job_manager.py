"""Persistent background jobs for Streamlit-safe simulations and training.

The web process only creates/read job records. Heavy work runs in an isolated
process group so a Streamlit restart cannot interrupt it, and cancellation can
terminate the worker and any child training processes together.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import uuid
from typing import Any

from fraud_detection.run_registry import PROJECT_ROOT, RUNS_DIR, atomic_write_json


JOBS_DIR = RUNS_DIR / "jobs"
TERMINAL_STATUSES = {"complete", "failed", "cancelled"}
JOB_TYPES = {"simulation", "experiment", "closed_loop", "benchmark"}
_SAFE_JOB_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[a-z_]+-[0-9a-f]{8}$")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _job_dir(job_id: str) -> Path:
    if not _SAFE_JOB_ID.fullmatch(job_id):
        raise ValueError("Invalid job ID")
    path = (JOBS_DIR / job_id).resolve()
    if path.parent != JOBS_DIR.resolve():
        raise ValueError("Job must be a direct child of the jobs directory")
    return path


def start_job(job_type: str, parameters: dict[str, Any]) -> str:
    """Persist a queued job and launch its detached worker process."""
    if job_type not in JOB_TYPES:
        raise ValueError(f"Unsupported job type: {job_type}")
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    job_id = f"{stamp}-{job_type}-{uuid.uuid4().hex[:8]}"
    job_dir = _job_dir(job_id)
    job_dir.mkdir()
    atomic_write_json(job_dir / "request.json", {
        "schema_version": 1,
        "job_id": job_id,
        "job_type": job_type,
        "parameters": parameters,
        "created_at_utc": _utc_now(),
    })
    atomic_write_json(job_dir / "status.json", {
        "job_id": job_id,
        "job_type": job_type,
        "status": "queued",
        "progress": 0,
        "message": "Waiting for worker",
        "created_at_utc": _utc_now(),
    })
    log_handle = open(job_dir / "worker.log", "a", encoding="utf-8")
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "fraud_detection.job_worker", "--job-id", job_id],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_handle.close()
    atomic_write_json(job_dir / "process.json", {
        "pid": process.pid,
        "process_group": process.pid,
        "launched_at_utc": _utc_now(),
    })
    return job_id


def get_job(job_id: str) -> dict[str, Any]:
    job_dir = _job_dir(job_id)
    status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("status") not in TERMINAL_STATUSES and (job_dir / "process.json").exists():
        process = json.loads((job_dir / "process.json").read_text(encoding="utf-8"))
        pid = int(process.get("pid", 0))
        alive = pid > 1
        if alive:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
        # PID reuse must not make an orphaned record look alive. On Linux the
        # worker command line contains its immutable job ID.
        cmdline = Path(f"/proc/{pid}/cmdline")
        if alive and cmdline.exists():
            try:
                alive = job_id.encode() in cmdline.read_bytes()
            except OSError:
                pass
        launched = dt.datetime.fromisoformat(process["launched_at_utc"])
        stale = (dt.datetime.now(dt.timezone.utc) - launched).total_seconds() > 2
        if not alive and stale:
            cancelled = (job_dir / "cancel_requested.json").exists()
            shutil.rmtree(job_dir / "work", ignore_errors=True)
            status = {
                "job_id": job_id, "job_type": status["job_type"],
                "status": "cancelled" if cancelled else "failed", "progress": 0,
                "message": ("Cancellation completed" if cancelled
                            else "Worker exited before committing a result"),
                "error": None if cancelled else "Background worker exited unexpectedly",
                "recovery": (
                    "No result was committed and temporary work was removed. The official "
                    "model is unchanged; retry Fast Demo mode and inspect worker.log."
                ),
                "updated_at_utc": _utc_now(),
            }
            atomic_write_json(job_dir / "status.json", status)
    status["job_dir"] = str(job_dir)
    status["log_tail"] = tail_log(job_id)
    return status


def tail_log(job_id: str, max_bytes: int = 12_000) -> str:
    path = _job_dir(job_id) / "worker.log"
    if not path.exists():
        return ""
    with open(path, "rb") as handle:
        size = path.stat().st_size
        handle.seek(max(0, size - max_bytes))
        return handle.read().decode("utf-8", errors="replace")


def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    if not JOBS_DIR.exists():
        return []
    records = []
    for path in sorted(JOBS_DIR.iterdir(), reverse=True):
        if not path.is_dir() or not _SAFE_JOB_ID.fullmatch(path.name):
            continue
        try:
            records.append(get_job(path.name))
        except (OSError, KeyError, json.JSONDecodeError):
            continue
        if len(records) >= limit:
            break
    return records


def cancel_job(job_id: str) -> dict[str, Any]:
    """Request cancellation and terminate the worker's isolated process group."""
    job_dir = _job_dir(job_id)
    status = get_job(job_id)
    if status["status"] in TERMINAL_STATUSES:
        return status
    atomic_write_json(job_dir / "cancel_requested.json", {
        "job_id": job_id, "requested_at_utc": _utc_now(),
    })
    atomic_write_json(job_dir / "status.json", {
        "job_id": job_id, "job_type": status["job_type"],
        "status": "cancelling", "progress": status.get("progress", 0),
        "message": "Cancellation requested; removing temporary outputs",
        "updated_at_utc": _utc_now(),
    })
    try:
        process = json.loads((job_dir / "process.json").read_text(encoding="utf-8"))
        process_group = int(process["process_group"])
        if process_group <= 1:
            raise ValueError("Unsafe process group")
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        pass
    return get_job(job_id)
