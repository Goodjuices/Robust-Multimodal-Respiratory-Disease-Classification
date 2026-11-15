"""Aggregation must align predictions by UUID and class name, and reject gaps."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from src.eval.aggregate import CLASSES, align


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.truth = pd.DataFrame({"uuid": ["a", "b", "c"], "fold": [0, 1, 2],
                                   "label_4class": ["healthy", "obstructive", "lower"]}).set_index("uuid")
        # Alphabetical column order and shuffled rows, as in the AST OOF files.
        self.pred = pd.DataFrame({"uuid": ["c", "a", "b"], "fold": [2, 0, 1],
                                  "label": ["lower", "healthy", "obstructive"],
                                  "prob_healthy": [.1, .7, .1], "prob_lower": [.6, .1, .1],
                                  "prob_obstructive": [.1, .1, .6], "prob_other_infection": [.2, .1, .2]})

    def test_reorders_rows_and_columns_by_name(self):
        prob = align(self.pred, self.truth, "test")
        np.testing.assert_allclose(prob, [[.7, .1, .1, .1], [.1, .1, .2, .6], [.1, .6, .2, .1]])
        self.assertEqual(CLASSES[prob[1].argmax()], "obstructive")

    def test_rejects_missing_duplicate_or_mismatched_rows(self):
        with self.assertRaises(ValueError):
            align(self.pred.iloc[:2], self.truth, "missing")
        with self.assertRaises(ValueError):
            align(pd.concat([self.pred, self.pred.iloc[:1]]), self.truth, "duplicate")
        wrong = self.pred.copy(); wrong.loc[0, "fold"] = 4
        with self.assertRaises(ValueError):
            align(wrong, self.truth, "fold")
        wrong = self.pred.copy(); wrong.loc[0, "label"] = "healthy"
        with self.assertRaises(ValueError):
            align(wrong, self.truth, "label")


if __name__ == "__main__":
    unittest.main()
