"""Run from repository root: python -m unittest discover -s tests -v."""
import json
import unittest
import sys
from pathlib import Path

# VS Code Run Python File executes this file directly, putting tests/ rather
# than the repository root on sys.path. Resolve from this file so imports also
# work when the terminal is inside scripts/ or another directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from src.data.clinical import encode_clinical, ClinicalPreprocessor, CLINICAL_FIELDS
from src.eval.metrics import compute_metrics


def frame(ages):
    return pd.DataFrame({"age": ages, "gender": ["female"] * len(ages),
                         "respiratory_condition": [False] * len(ages),
                         "fever_muscle_pain": [1.0] * len(ages)})


class ClinicalTests(unittest.TestCase):
    def test_missing_is_not_false_and_input_unchanged(self):
        df = pd.DataFrame([[None, None, None, None], [20, "male", False, "True"],
                           [30, "new-category", "0.0", 1]], columns=CLINICAL_FIELDS)
        original = df.copy(deep=True)
        values, mask = encode_clinical(df)
        self.assertEqual(values.dtype, np.float32)
        self.assertTrue(mask[0].all())
        self.assertFalse(mask[1].any())
        self.assertEqual(values[1, 2], 0)
        self.assertEqual(values[2, 1], 3)
        pd.testing.assert_frame_equal(df, original)

    def test_training_only_scaling_and_serialization(self):
        pre = ClinicalPreprocessor().fit(frame([20, 40]))
        values, mask = pre.transform(frame([100, None]))
        np.testing.assert_allclose(values[:, 0], [7, 0])
        self.assertTrue(mask[1, 0])
        self.assertEqual(pre.age_mean, 30)
        state = json.loads(json.dumps(pre.state_dict(), allow_nan=False))
        restored = ClinicalPreprocessor.from_state_dict(state)
        np.testing.assert_equal(restored.transform(frame([100, None]))[0], values)

    def test_all_missing_constant_and_empty_transform(self):
        for ages in [[None, None], [20, 20]]:
            pre = ClinicalPreprocessor().fit(frame(ages))
            self.assertEqual(pre.age_scale, 1)
            self.assertTrue(np.isfinite(pre.transform(frame([None]))[0]).all())
        self.assertEqual(encode_clinical(frame([]))[0].shape, (0, 4))

    def test_bad_values_and_unfitted(self):
        with self.assertRaises(RuntimeError):
            ClinicalPreprocessor().transform(frame([10]))
        for age in ["oops", np.inf, -1]:
            with self.assertRaises(ValueError):
                encode_clinical(frame([age]))
        df = frame([20]); df["respiratory_condition"] = "maybe"
        with self.assertRaises(ValueError):
            encode_clinical(df)
        with self.assertRaises(ValueError):
            encode_clinical(df.drop(columns="age"))


class MetricsTests(unittest.TestCase):
    def test_perfect_and_json(self):
        m = compute_metrics([0, 1, 2], np.eye(3), ["a", "b", "c"])
        for key in ["macro_f1", "macro_auroc", "accuracy", "balanced_accuracy"]:
            self.assertEqual(m[key], 1)
        self.assertEqual(m["brier_multiclass"], 0)
        self.assertEqual(m["confusion_matrix"], np.eye(3, dtype=int).tolist())
        json.dumps(m, allow_nan=False)

    def test_known_confusion_and_order(self):
        m = compute_metrics(["b", "b", "a", "a"], [[.8,.2],[.8,.2],[.8,.2],[.2,.8]], ["b", "a"])
        self.assertEqual(m["confusion_matrix"], [[2,0],[1,1]])
        self.assertAlmostEqual(m["macro_f1"], (0.8 + 2/3)/2)
        self.assertAlmostEqual(m["balanced_accuracy"], .75)

    def test_absent_class_and_single_class(self):
        m = compute_metrics([0,1], [[1,0,0],[0,1,0]], ["a","b","c"])
        self.assertIsNone(m["macro_auroc"])
        self.assertEqual(m["available_class_macro_auroc"], 1)
        self.assertEqual(m["undefined_ranking_classes"], ["c"])
        self.assertAlmostEqual(m["macro_f1"], 2/3)
        m = compute_metrics([0], [[1,0]], ["a","b"])
        self.assertIsNone(m["available_class_macro_auroc"])
        json.dumps(m, allow_nan=False)

    def test_invalid_probabilities_and_labels(self):
        for p in [[[2,-1]], [[.2,.2]], [[np.nan,0]], [[1]], [[np.inf,0]]]:
            with self.assertRaises(ValueError):
                compute_metrics([0], p, ["a","b"])
        with self.assertRaises(ValueError):
            compute_metrics(["unknown"], [[1,0]], ["a","b"])
        with self.assertRaises(ValueError):
            compute_metrics([], np.zeros((0,2)), ["a","b"])


if __name__ == "__main__":
    unittest.main()
