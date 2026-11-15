"""Fusion baselines: ablation columns, weight selection and split alignment."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from baselines.tabular import CLASSES, FEATURES
from src.models.fusion_baselines import (CLINICAL_COLUMNS, TO_CLASSES, TRAIN_CLASSES,
                                         choose_weight, read_run)


class FusionTests(unittest.TestCase):
    def test_ablation_columns_partition_the_design_matrix(self):
        names = lambda key: [FEATURES[j] for j in CLINICAL_COLUMNS[key]]
        self.assertEqual(names("values") + names("missing"), FEATURES)
        self.assertTrue(all(n.startswith("missing_") for n in names("missing")))
        self.assertFalse(any(n.startswith("missing_") for n in names("values")))
        self.assertEqual(CLINICAL_COLUMNS["none"], [])

    def test_training_order_maps_back_to_classes(self):
        self.assertEqual([TRAIN_CLASSES[j] for j in TO_CLASSES], CLASSES)

    def test_weight_selection_prefers_informative_model(self):
        y = np.array([0, 1, 2, 3] * 10)
        good = np.full((40, 4), .1); good[np.arange(40), y] = .7
        flat = np.full((40, 4), .25)
        self.assertEqual(choose_weight(y, good, flat)[0], 1.0)
        self.assertEqual(choose_weight(y, flat, good)[0], 0.0)
        # Identical inputs: tie keeps the audio model.
        self.assertEqual(choose_weight(y, flat, flat)[0], 1.0)

    def test_read_run_reorders_and_rejects_other_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = pd.DataFrame({"uuid": ["b", "a"], "y_true": [1, 0],
                                  **{f"prob_{c}": [.25] * 2 for c in CLASSES}})
            frame.loc[0, "prob_healthy"], frame.loc[0, "prob_lower"] = .1, .4
            frame.to_csv(Path(tmp)/"predictions.csv", index=False)
            prob = read_run(Path(tmp), np.array(["a", "b"]), "predictions.csv")
            np.testing.assert_allclose(prob[1], [.1, .4, .25, .25])
            with self.assertRaises(ValueError):
                read_run(Path(tmp), np.array(["a", "c"]), "predictions.csv")


if __name__ == "__main__":
    unittest.main()
