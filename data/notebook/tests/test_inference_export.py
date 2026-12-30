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

    def test_json_exports_non_finite_and_missing_features_as_null(self):
        pipeline = object.__new__(InferencePipeline)
        result = InferenceResult(
            predictions=np.array([0, 0, 0, 0]),
            probabilities=None,
            feature_matrix=pd.DataFrame({
                "temperature": [np.nan, np.inf, -np.inf, 80.0],
                "pressure": pd.Series([pd.NA, 1, 2, 3], dtype="Int64"),
            }),
            label_map={},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = pipeline.save_results(
                result, Path(temp_dir) / "predictions.json",
                fmt="json", include_features=True,
            )
            payload = json.loads(path.read_text(encoding="utf-8"))

        records = payload["predictions"]
        self.assertEqual([row["temperature"] for row in records], [None, None, None, 80.0])
        self.assertEqual([row["pressure"] for row in records], [None, 1, 2, 3])

    def test_conflicting_feature_names_do_not_overwrite_existing_exports(self):
        pipeline = object.__new__(InferencePipeline)
        result = InferenceResult(
            predictions=np.array([1]),
            probabilities=None,
            feature_matrix=pd.DataFrame({"prediction": [80.0]}),
            label_map={},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            for fmt in ("csv", "json"):
                with self.subTest(fmt=fmt):
                    path = Path(temp_dir) / f"predictions.{fmt}"
                    path.write_text("previous export", encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError, "Feature names conflict with prediction columns: prediction"
                    ):
                        pipeline.save_results(result, path, fmt=fmt, include_features=True)
                    self.assertEqual(path.read_text(encoding="utf-8"), "previous export")


if __name__ == "__main__":
    unittest.main()
