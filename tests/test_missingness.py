"""Masking must be reproducible, model-independent and encoded as real missingness."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from src.data.clinical import ClinicalPreprocessor
from src.eval.missingness import make_mask, masked_frame
from src.models.fusion_baselines import FIELD_COLUMNS
from baselines.tabular import FEATURES, design_matrix


class MissingnessTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.observed = rng.random((4000, 4)) > .15

    def test_masks_are_reproducible_and_only_remove_observed_cells(self):
        for kind in ["field", "record"]:
            a = make_mask(self.observed, kind, .3, 4)
            np.testing.assert_array_equal(a, make_mask(self.observed, kind, .3, 4))
            self.assertFalse((a & ~self.observed).any())
            self.assertFalse((a == make_mask(self.observed, kind, .3, 5)).all())
            self.assertFalse(make_mask(self.observed, kind, 0.0, 0).any())

    def test_mask_rates(self):
        field = make_mask(self.observed, "field", .4, 0)
        self.assertAlmostEqual(field.sum() / self.observed.sum(), .4, delta=.02)
        record = make_mask(self.observed, "record", .4, 0)
        hit = record.any(1)
        self.assertAlmostEqual(hit.mean(), .4 * self.observed.any(1).mean(), delta=.03)
        # Record masking removes every observed field of a hit record.
        np.testing.assert_array_equal(record[hit], self.observed[hit])

    def test_masked_cells_encode_like_natural_missingness(self):
        df = pd.DataFrame({"age": [30., 50.], "gender": ["male", "female"],
                           "respiratory_condition": [1., 0.], "fever_muscle_pain": [0., 1.]})
        pre = ClinicalPreprocessor().fit(df)
        mask = np.array([[True, True, True, True], [False, False, False, False]])
        x_masked, missing = design_matrix(pre, masked_frame(df, mask))
        natural = pd.DataFrame({"age": [np.nan], "gender": [np.nan],
                                "respiratory_condition": [np.nan], "fever_muscle_pain": [np.nan]})
        np.testing.assert_array_equal(x_masked[0], design_matrix(pre, natural)[0][0])
        np.testing.assert_array_equal(x_masked[1], design_matrix(pre, df)[0][1])
        self.assertTrue(missing[0].all() and not missing[1].any())

    def test_field_column_groups(self):
        self.assertEqual([FEATURES[j] for j in FIELD_COLUMNS["gender"]],
                         ["gender_female", "gender_male", "gender_other", "gender_unknown", "missing_gender"])
        self.assertEqual([FEATURES[j] for j in FIELD_COLUMNS["age"]], ["age_scaled", "missing_age"])


if __name__ == "__main__":
    unittest.main()
