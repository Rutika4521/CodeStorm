"""Immutable experiment runs, atomic persistence, and explicit promotion."""
from __future__ import annotations

import hashlib
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
OFFICIAL_POINTER = RUNS_DIR / "official.json"
WINNER_PROMOTION_GATES = (
    "ensemble_precision_at_least_0_95",
    "ensemble_fpr_at_most_0_001",
    "macro_vector_recall_at_least_0_90",
    "worst_vector_recall_at_least_0_80",
    "behavioral_f1_at_least_0_85",
    "live_streaming_batch_parity",
    "minimum_20_10_10_campaigns_per_vector",
    "current_latency_p95_at_most_50_ms",
)
SCHEMA_V2_PROMOTION_GATES = (
    "independent_context_macro_recall_at_least_0_80",
)


def winner_gates_pass(manifest: dict) -> bool:
    gates = manifest.get("quality_gates", {})
    required = list(WINNER_PROMOTION_GATES)
    if int(manifest.get("schema_version", 1)) >= 2:
        required.extend(SCHEMA_V2_PROMOTION_GATES)
    return all(gates.get(name) is True for name in required)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try: os.unlink(temp_name)
        except FileNotFoundError: pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(Path(path), (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def atomic_joblib_dump(value: Any, path: Path) -> None:
    import joblib
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(value, temp_name)
        with open(temp_name, "rb") as handle: os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try: os.unlink(temp_name)
        except FileNotFoundError: pass
        raise


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except Exception:
        return "unavailable"


def _materialize_packaged_artifact(run_dir: Path, relative: str,
                                   expected_sha256: str) -> Path:
    """Restore a GitHub-safe compressed official dataset on first checkout."""
    target = run_dir / relative
    if target.is_file():
        return target
    packaged = run_dir / f"{relative}.gz"
    if relative != "dataset.csv" or not packaged.is_file():
        return target
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with gzip.open(packaged, "rb") as source, os.fdopen(fd, "wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        temp_path = Path(temp_name)
        if sha256_file(temp_path) != expected_sha256:
            raise ValueError("Packaged official dataset hash mismatch")
        os.replace(temp_path, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return target


def active_model_dir() -> Path:
    override = os.environ.get("FRAUD_MODEL_DIR")
    return Path(override).resolve() if override else PROJECT_ROOT / "fraud_detection" / "models"


def get_official_run(verify_hashes: bool = False) -> Path | None:
    if not OFFICIAL_POINTER.exists():
        return None
    try:
        pointer = json.loads(OFFICIAL_POINTER.read_text())
        run_dir = (RUNS_DIR / pointer["run_id"]).resolve()
        if run_dir.parent != RUNS_DIR.resolve() or not run_dir.is_dir():
            return None
        manifest_path = run_dir / "manifest.json"
        expected_manifest_hash = pointer.get("manifest_sha256")
        if (not expected_manifest_hash
                or sha256_file(manifest_path) != expected_manifest_hash):
            return None
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("status") != "complete"
                or not manifest.get("promotion_eligible", False)
                or not winner_gates_pass(manifest)
                or manifest.get("run_id") != run_dir.name):
            return None
        if verify_hashes:
            for relative, expected in manifest.get("artifact_hashes", {}).items():
                path = _materialize_packaged_artifact(run_dir, relative, expected)
                if not path.is_file() or sha256_file(path) != expected:
                    raise ValueError(f"Official run artifact hash mismatch: {relative}")
        return run_dir
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None


def promote_run(run: str | Path) -> Path:
    run_dir = Path(run)
    if not run_dir.is_absolute():
        run_dir = RUNS_DIR / run_dir
    run_dir = run_dir.resolve()
    if run_dir.parent != RUNS_DIR.resolve():
        raise ValueError("Only a direct child of runs/ can be promoted")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("Run has no manifest")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Only complete runs can be promoted")
    if not manifest.get("promotion_eligible", False):
        raise ValueError("Run failed promotion quality gates")
    if not winner_gates_pass(manifest):
        raise ValueError("Run does not satisfy the current winner-level promotion policy")
    for relative, expected in manifest.get("artifact_hashes", {}).items():
        artifact = run_dir / relative
        if not artifact.is_file() or sha256_file(artifact) != expected:
            raise ValueError(f"Cannot promote: hash mismatch for {relative}")
    latency = run_dir / "latency_benchmark.json"
    if not latency.is_file():
        raise ValueError("Cannot promote: current-run latency benchmark is missing")
    benchmark_dir = RUNS_DIR / "benchmarks"
    atomic_write_bytes(benchmark_dir / f"{run_dir.name}.json", latency.read_bytes())
    atomic_write_json(OFFICIAL_POINTER, {
        "run_id": run_dir.name,
        "manifest_sha256": sha256_file(manifest_path),
    })
    return run_dir
