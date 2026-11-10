"""Regression tests for leakage prevention, schema and class alignment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from baselines.tabular import (CLASSES, balanced_class_weights, design_matrix,
                               split_rows, ordered_probabilities)
from src.data.clinical import ClinicalPreprocessor

class TabularTests(unittest.TestCase):
    def test_fixed_splits_disjoint_and_stratified(self):
        df = pd.DataFrame([{"uuid":f"{f}-{c}-{i}","fold":f,"label_4class":c}
                           for f in range(5) for c in CLASSES for i in range(20)])
        a = split_rows(df, 2)
        b = split_rows(df, 2)
        for x,y in zip(a,b): np.testing.assert_equal(x,y)
        self.assertFalse(set(a[0]) & set(a[1]))
        self.assertFalse((set(a[0])|set(a[1])) & set(a[2]))
        self.assertEqual(len(set(np.concatenate(a))),len(df))
        self.assertTrue((df.iloc[a[2]].fold==2).all())
        for rows in a: self.assertEqual(set(df.iloc[rows].label_4class),set(CLASSES))

    def test_no_test_scaling_and_missing_gender(self):
        tr = pd.DataFrame({"age":[20,40],"gender":["female","male"],
                           "respiratory_condition":[0,1],"fever_muscle_pain":[1,0]})
        pre=ClinicalPreprocessor().fit(tr)
        te=tr.copy(); te.loc[0,"age"]=100; te.loc[0,"gender"]=None
        te["status"]="COVID-19"  # Excluded, even if present.
        x,m=design_matrix(pre,te)
        self.assertEqual(x.shape,(2,11)); self.assertEqual(x[0,0],7)
        self.assertTrue((x[0,1:5]==0).all()); self.assertTrue(m[0,1])
        self.assertEqual(x[0,8],1)
        self.assertEqual(pre.age_mean,30)

    def test_probability_class_reordering(self):
        class Fake:
            classes_ = np.array([2,0,3,1])
            def predict_proba(self,x): return np.tile([.1,.2,.3,.4],(len(x),1))
        np.testing.assert_allclose(ordered_probabilities(Fake(),np.zeros((2,11))),
                                   [[.2,.4,.1,.3],[.2,.4,.1,.3]])
    def test_balanced_class_weights(self):
        y=np.array([0]*2+[1]*2+[2]*4+[3]*8)
        w=balanced_class_weights(y)
        np.testing.assert_allclose(w,[2,2,1,.5])
        # Each class contributes the same total weight.
        np.testing.assert_allclose(np.bincount(y,weights=w[y]),[4,4,4,4])
        with self.assertRaises(ValueError): balanced_class_weights(np.array([0,1,2]))

if __name__ == "__main__": unittest.main()
