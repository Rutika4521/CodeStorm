import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fraud_detection.aggregate_seed_runs import aggregate_runs


class AggregateSeedRunTests(unittest.TestCase):
    def _run(self, root: Path, seed: int, source="same") -> Path:
        path = root / f"run-{seed}"
        path.mkdir()
        (path / "manifest.json").write_text(json.dumps({
            "status": "complete", "run_id": path.name, "seed": seed,
            "source_manifest_sha256": source, "dataset_sha256": f"data-{seed}",
        }))
        ensemble = {key: .9 for key in ("f1", "precision", "recall", "pr_auc", "roc_auc")}
        ensemble["fpr"] = .001
        ensemble["vector_evaluation"] = {"macro_recall": .88, "worst_vector_recall": .70}
        (path / "metrics.json").write_text(json.dumps({"ensemble": ensemble}))
        return path

    def test_requires_five_distinct_source_identical_seeds(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [self._run(root, seed) for seed in range(5)]
            report = aggregate_runs(runs)
            self.assertEqual(report["run_count"], 5)
            self.assertEqual(report["aggregate"]["recall"]["mean"], .9)
            with self.assertRaisesRegex(ValueError, "at least five"):
                aggregate_runs(runs[:4])
            runs[-1] = self._run(root, 9, source="different")
            with self.assertRaisesRegex(ValueError, "same source"):
                aggregate_runs(runs)


if __name__ == "__main__":
    unittest.main()
