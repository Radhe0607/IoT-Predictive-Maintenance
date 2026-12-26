import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TrainDemoCliTests(unittest.TestCase):
    def test_sample_training_exports_predictions(self):
        notebook_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "models"
            predictions = Path(temp) / "reports" / "predictions.json"
            subprocess.run(
                [sys.executable, "train_demo.py", "--model-dir", str(model_dir),
                 "--predictions-json", str(predictions)],
                cwd=notebook_dir,
                check=True,
                timeout=120,
            )
            self.assertTrue((model_dir / "baseline_failure.pkl").is_file())
            payload = json.loads(predictions.read_text(encoding="utf-8"))
            with (notebook_dir / "data/raw/sensor_data.csv").open(newline="") as source:
                expected_rows = sum(1 for _ in csv.DictReader(source))
            self.assertEqual(payload["n_samples"], expected_rows)
            self.assertEqual(len(payload["predictions"]), expected_rows)
            self.assertIn("confidence", payload["predictions"][0])
