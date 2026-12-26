import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.configs.inference.inference_pipeline import InferencePipeline, InferenceResult


class InferenceExportTests(unittest.TestCase):
    def test_csv_and_json_exports_return_saved_paths(self):
        pipeline = object.__new__(InferencePipeline)
        result = InferenceResult(
            predictions=np.array([1]),
            probabilities=None,
            feature_matrix=pd.DataFrame({"temperature": [80.0]}),
            label_map={1: {"urgency": "MAINTENANCE REQUIRED", "action": "Inspect"}},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            for fmt in ("csv", "json"):
                with self.subTest(fmt=fmt):
                    path = Path(temp_dir) / f"predictions.{fmt}"
                    saved = pipeline.save_results(
                        result, path, fmt=fmt, include_features=True
                    )
                    self.assertEqual(saved, path.resolve())
                    if fmt == "csv":
                        records = pd.read_csv(saved).to_dict(orient="records")
                    else:
                        records = json.loads(saved.read_text(encoding="utf-8"))["predictions"]
                    self.assertEqual(records[0]["prediction"], 1)
                    self.assertEqual(records[0]["temperature"], 80.0)


if __name__ == "__main__":
    unittest.main()
