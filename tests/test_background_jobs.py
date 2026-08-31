import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from fraud_detection import job_manager, job_worker


class BackgroundJobTests(unittest.TestCase):
    def _request(self, root: Path, job_id: str, job_type: str, parameters: dict) -> Path:
        job_dir = root / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "request.json").write_text(json.dumps({
            "schema_version": 1, "job_id": job_id,
            "job_type": job_type, "parameters": parameters,
        }))
        return job_dir

    def test_start_job_persists_id_status_and_detached_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "jobs"
            process = Mock(pid=43210)
            with patch.object(job_manager, "JOBS_DIR", jobs), patch(
                "fraud_detection.job_manager.subprocess.Popen", return_value=process,
            ) as popen:
                job_id = job_manager.start_job("simulation", {"seed": 42})
                status = json.loads((jobs / job_id / "status.json").read_text())
                launch = json.loads((jobs / job_id / "process.json").read_text())
            self.assertEqual(status["status"], "queued")
            self.assertEqual(launch["process_group"], 43210)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_small_simulation_commits_only_validated_artifacts_and_cleans_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "jobs"
            job_id = "20260101T000000Z-simulation-1234abcd"
            job_dir = self._request(jobs, job_id, "simulation", {
                "scenario": "real_world", "seed": 42, "duration_days": 7,
                "base_txn_volume": 5_000, "fraud_rate": .02,
            })
            with patch.object(job_manager, "JOBS_DIR", jobs), patch.object(
                job_worker, "JOBS_DIR", jobs,
            ), patch("fraud_detection.job_worker._job_dir", return_value=job_dir):
                job_worker.run_job(job_id)
            status = json.loads((job_dir / "status.json").read_text())
            self.assertEqual(status["status"], "complete")
            self.assertEqual(status["progress"], 100)
            self.assertFalse((job_dir / "work").exists())
            dataset = pd.read_csv(job_dir / "artifacts" / "dataset.csv")
            self.assertTrue({"txn_id", "is_fraud", "fraud_type"}.issubset(dataset.columns))
            self.assertTrue((job_dir / "artifacts" / "dataset.csv.validation.json").exists())

    def test_cancelled_worker_removes_unvalidated_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "jobs"
            job_id = "20260101T000000Z-simulation-abcdef12"
            job_dir = self._request(jobs, job_id, "simulation", {})

            def cancelled(*_args):
                (job_dir / "work" / "partial.csv").write_text("partial")
                raise job_worker.JobCancelled("Cancellation requested")

            with patch("fraud_detection.job_worker._job_dir", return_value=job_dir), patch.dict(
                job_worker.TASKS, {"simulation": cancelled}
            ):
                job_worker.run_job(job_id)
            status = json.loads((job_dir / "status.json").read_text())
            self.assertEqual(status["status"], "cancelled")
            self.assertFalse((job_dir / "work").exists())
            self.assertFalse((job_dir / "result.json").exists())

    def test_precomputed_demo_is_exact_and_covers_all_vectors(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "demo_assets" / "fast_demo_10000.manifest.json").read_text())
        self.assertEqual(manifest["rows"], 10_000)
        self.assertTrue(manifest["campaign_complete"])
        self.assertTrue(manifest["source_statistical_validation_passed"])
        self.assertEqual(manifest["vector_coverage"]["observed"], 40)
        self.assertTrue(manifest["vector_coverage"]["passed"])
        self.assertGreaterEqual(
            manifest["vector_coverage"]["minimum_campaigns_per_vector"], 5
        )

    def test_streamlit_does_not_execute_heavy_pipeline_inline(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text()
        self.assertNotIn("subprocess.run(", source)
        self.assertNotIn("loop_results = run_closed_loop(", source)
        self.assertIn('start_job("simulation"', source)
        self.assertIn('start_job("experiment"', source)
        self.assertIn('start_job("closed_loop"', source)

    def test_orphaned_worker_is_reconciled_and_work_is_cleaned(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "jobs"
            job_id = "20260101T000000Z-simulation-deadbeef"
            job_dir = self._request(jobs, job_id, "simulation", {})
            (job_dir / "work").mkdir()
            (job_dir / "work" / "partial.csv").write_text("partial")
            (job_dir / "status.json").write_text(json.dumps({
                "job_id": job_id, "job_type": "simulation", "status": "running",
                "progress": 10, "message": "working",
            }))
            (job_dir / "process.json").write_text(json.dumps({
                "pid": 999_999_999, "process_group": 999_999_999,
                "launched_at_utc": "2026-01-01T00:00:00+00:00",
            }))
            with patch.object(job_manager, "JOBS_DIR", jobs):
                status = job_manager.get_job(job_id)
            self.assertEqual(status["status"], "failed")
            self.assertFalse((job_dir / "work").exists())


if __name__ == "__main__":
    unittest.main()
