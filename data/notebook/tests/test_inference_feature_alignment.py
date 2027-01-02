import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.configs.inference.inference_pipeline import InferencePipeline, InferenceResult


class InferenceFeatureAlignmentTests(unittest.TestCase):
    def test_to_dict_preserves_json_types_in_inference_metadata(self):
        result = InferenceResult(
            predictions=np.array([1]),
            probabilities=None,
            feature_matrix=pd.DataFrame({"temperature": [80.0]}),
            label_map={1: {"urgency": "MAINTENANCE REQUIRED", "action": "Inspect", "colour": "yellow"}},
            metadata={
                "zero_imputed_features": ["pressure"],
                "confidence_threshold": 0.5,
                "has_preprocessor": False,
                "n_features": np.int64(1),
                "model_path": Path("baseline.joblib"),
            },
        )

        payload = result.to_dict()

        self.assertEqual(payload["metadata"]["zero_imputed_features"], ["pressure"])
        self.assertIsInstance(payload["metadata"]["zero_imputed_features"], list)
        self.assertEqual(payload["metadata"]["confidence_threshold"], 0.5)
        self.assertIs(payload["metadata"]["has_preprocessor"], False)
        self.assertEqual(payload["metadata"]["n_features"], 1)
        self.assertEqual(payload["metadata"]["model_path"], "baseline.joblib")
        json.dumps(payload, allow_nan=False)

    def test_predict_from_csv_rejects_a_zero_byte_file_with_actionable_error(self):
        pipeline = object.__new__(InferencePipeline)
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "empty.csv"
            csv_path.write_text("", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "contains no header or data"):
                pipeline.predict_from_csv(csv_path)

    def test_run_rejects_empty_dataframe_with_actionable_error(self):
        pipeline = object.__new__(InferencePipeline)

        with self.assertRaisesRegex(ValueError, "no samples.*sensor row"):
            pipeline.run(pd.DataFrame({"temperature": pd.Series(dtype=float)}))

    def test_predict_rejects_empty_dataframe_with_actionable_error(self):
        pipeline = object.__new__(InferencePipeline)

        with self.assertRaisesRegex(ValueError, "no samples.*sensor row"):
            pipeline.predict(pd.DataFrame({"temperature": pd.Series(dtype=float)}))

    def test_predict_rejects_duplicate_feature_names_before_model_call(self):
        pipeline = object.__new__(InferencePipeline)
        pipeline.target_col = "failure"
        pipeline.feature_names = ["temperature"]
        frame = pd.DataFrame([[80.0, 81.0]], columns=["temperature", "temperature"])

        with self.assertRaisesRegex(ValueError, "Duplicate feature names.*temperature"):
            pipeline.predict(frame)

    def test_alignment_records_zero_imputed_feature_names_in_metadata(self):
        pipeline = object.__new__(InferencePipeline)
        pipeline.feature_names = ["temperature", "pressure"]
        pipeline._last_missing_features = []

        aligned = pipeline._align_features(pd.DataFrame({"temperature": [80.0]}))
        stub = SimpleNamespace(
            model_path=Path("baseline.joblib"),
            model=object(),
            feature_names=pipeline.feature_names,
            preprocessor=None,
            feature_engineer=None,
            confidence_threshold=0.5,
            _last_missing_features=pipeline._last_missing_features,
        )
        metadata = InferencePipeline._build_metadata(stub)

        self.assertEqual(aligned["pressure"].tolist(), [0.0])
        self.assertEqual(metadata["zero_imputed_features"], ["pressure"])

    def test_complete_input_clears_missing_feature_metadata(self):
        pipeline = object.__new__(InferencePipeline)
        pipeline.feature_names = ["temperature", "pressure"]
        pipeline._last_missing_features = ["pressure"]

        pipeline._align_features(pd.DataFrame({
            "temperature": [80.0],
            "pressure": [2.0],
        }))

        self.assertEqual(pipeline._last_missing_features, [])


if __name__ == "__main__":
    unittest.main()
