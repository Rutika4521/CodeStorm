import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from io import BytesIO

from fraud_detection import run_registry
from fraud_detection.run_experiment import _source_manifest, _source_snapshot
import fraud_sim.config as sim_config
from fraud_sim.scenarios.runner import ScenarioRunner


class RunRegistryTests(unittest.TestCase):
    def test_atomic_json_and_explicit_complete_run_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"; runs.mkdir()
            pointer = runs / "official.json"
            run = runs / "20260101T000000Z-full_spectrum-42"; run.mkdir()
            artifact = run / "metrics.json"
            run_registry.atomic_write_json(artifact, {"f1": .5})
            latency = run / "latency_benchmark.json"
            run_registry.atomic_write_json(latency, {
                "requests": 10_000, "concurrency": 4,
                "p95_ms": 20.0, "target_passed": True,
            })
            manifest = {
                "run_id": run.name, "status": "complete",
                "promotion_eligible": True,
                "quality_gates": {
                    name: True for name in run_registry.WINNER_PROMOTION_GATES
                },
                "artifact_hashes": {
                    "metrics.json": run_registry.sha256_file(artifact),
                    "latency_benchmark.json": run_registry.sha256_file(latency),
                },
            }
            run_registry.atomic_write_json(run / "manifest.json", manifest)
            with patch.object(run_registry, "RUNS_DIR", runs), \
                 patch.object(run_registry, "OFFICIAL_POINTER", pointer):
                promoted = run_registry.promote_run(run.name)
                self.assertEqual(promoted, run)
                self.assertEqual(run_registry.get_official_run(verify_hashes=True), run)

                manifest["status"] = "tampered"
                run_registry.atomic_write_json(run / "manifest.json", manifest)
                self.assertIsNone(run_registry.get_official_run())

    def test_incomplete_or_tampered_run_cannot_be_promoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"; runs.mkdir()
            pointer = runs / "official.json"
            run = runs / "incomplete"; run.mkdir()
            run_registry.atomic_write_json(run / "manifest.json", {
                "run_id": run.name, "status": "running", "artifact_hashes": {},
            })
            with patch.object(run_registry, "RUNS_DIR", runs), \
                 patch.object(run_registry, "OFFICIAL_POINTER", pointer):
                with self.assertRaises(ValueError):
                    run_registry.promote_run(run)
                self.assertFalse(pointer.exists())

    def test_model_output_directory_is_environment_scoped(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {"FRAUD_MODEL_DIR": tmp}):
            self.assertEqual(run_registry.active_model_dir(), Path(tmp).resolve())

    def test_source_snapshot_contains_every_hashed_source_file(self):
        manifest = _source_manifest()
        payload = _source_snapshot(manifest)
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            self.assertEqual(sorted(archive.namelist()), sorted(manifest))
            for relative, expected in manifest.items():
                import hashlib
                self.assertEqual(hashlib.sha256(archive.read(relative)).hexdigest(), expected)

    def test_seed_and_fixed_end_date_reproduce_transaction_bytes(self):
        def generate():
            sim_config.set_seed(77)
            runner = ScenarioRunner(
                "repro", duration_days=3, base_txn_volume=200,
                fraud_mix={"AI_CARD_TESTING_BINS": 1.0}, fraud_rate=.02,
            )
            return json.dumps([txn.to_dict() for txn in runner.run()], sort_keys=True)
        with patch.dict(os.environ, {"FRAUD_SIM_END_DATE": "2026-01-31T00:00:00"}):
            self.assertEqual(generate(), generate())


if __name__ == "__main__":
    unittest.main()
