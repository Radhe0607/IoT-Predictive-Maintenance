import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.configs.inference.inference_pipeline import InferencePipeline


class InferenceFeatureAlignmentTests(unittest.TestCase):
    def test_run_rejects_empty_dataframe_with_actionable_error(self):
        pipeline = object.__new__(InferencePipeline)

        with self.assertRaisesRegex(ValueError, "no samples.*sensor row"):
            pipeline.run(pd.DataFrame({"temperature": pd.Series(dtype=float)}))

    def test_predict_rejects_empty_dataframe_with_actionable_error(self):
        pipeline = object.__new__(InferencePipeline)

        with self.assertRaisesRegex(ValueError, "no samples.*sensor row"):
            pipeline.predict(pd.DataFrame({"temperature": pd.Series(dtype=float)}))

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
