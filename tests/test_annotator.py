import unittest

import numpy as np
import pandas as pd

from src.eval.annotator import CLASSES, load_cohort, multi_expert_agreement, prior_correct


def toy(n_per=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for fold in range(5):
        for e in (1, 2):
            for _ in range(n_per):
                # expert 2 says obstructive far more often
                p = [0.4, 0.2, 0.35, 0.05] if e == 1 else [0.1, 0.2, 0.4, 0.3]
                rows.append({"fold": fold, "expert": e, "label_4class": rng.choice(CLASSES, p=p)})
    return pd.DataFrame(rows)


class PriorCorrectTest(unittest.TestCase):
    def test_rows_sum_to_one_and_shift_toward_expert_prior(self):
        data = toy()
        prob = np.full((len(data), 4), 0.25)
        out = prior_correct(prob, data)
        np.testing.assert_allclose(out.sum(axis=1), 1.0)
        obstructive = CLASSES.index("obstructive")
        e1 = out[data.expert == 1, obstructive].mean()
        e2 = out[data.expert == 2, obstructive].mean()
        self.assertGreater(e2, e1)

    def test_test_fold_labels_are_not_used(self):
        data = toy()
        prob = np.random.default_rng(1).dirichlet(np.ones(4), len(data))
        changed = data.copy()
        test = changed.fold == 0
        changed.loc[test, "label_4class"] = "healthy"   # only fold 0 labels change
        a = prior_correct(prob, data)[test.to_numpy()]
        b = prior_correct(prob, changed)[test.to_numpy()]
        np.testing.assert_allclose(a, b)

    def test_multi_expert_rows_unchanged(self):
        data = toy()
        data.loc[:5, "expert"] = 0
        prob = np.random.default_rng(2).dirichlet(np.ones(4), len(data))
        np.testing.assert_allclose(prior_correct(prob, data)[:6], prob[:6])


class AgreementTest(unittest.TestCase):
    def test_perfect_agreement_gives_kappa_one(self):
        labels = ["healthy", "lower", "obstructive", "other_infection"] * 3
        data = pd.DataFrame({"expert": 0, **{f"label_e{e}": labels for e in (1, 2, 3, 4)}})
        out = multi_expert_agreement(data)
        self.assertAlmostEqual(out["fleiss_kappa"], 1.0)
        self.assertEqual(out["unanimous"], 1.0)


class CohortTest(unittest.TestCase):
    def test_expert_column_from_raw_diagnoses(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            ds = pd.DataFrame({"uuid": ["a", "b", "c"], "n_experts": [1, 1, 4]})
            meta = pd.DataFrame({"uuid": ["a", "b", "c"],
                                 "diagnosis_1": [None, "COVID-19", "healthy_cough"],
                                 "diagnosis_2": [None, None, "lower_infection"],
                                 "diagnosis_3": ["obstructive_disease", None, "healthy_cough"],
                                 "diagnosis_4": [None, None, "upper_infection"]})
            ds.to_csv(os.path.join(tmp, "d.csv"), index=False)
            meta.to_csv(os.path.join(tmp, "m.csv"), index=False)
            out = load_cohort(os.path.join(tmp, "d.csv"), os.path.join(tmp, "m.csv"))
        self.assertEqual(out.expert.tolist(), [3, 1, 0])
        self.assertEqual(out.label_e1.tolist()[1], "other_infection")
        self.assertEqual(out.label_e3.tolist()[0], "obstructive")

    def test_n_experts_mismatch_raises(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"uuid": ["a"], "n_experts": [2]}).to_csv(os.path.join(tmp, "d.csv"), index=False)
            pd.DataFrame({"uuid": ["a"], "diagnosis_1": ["COVID-19"], "diagnosis_2": [None],
                          "diagnosis_3": [None], "diagnosis_4": [None]}).to_csv(os.path.join(tmp, "m.csv"), index=False)
            with self.assertRaises(ValueError):
                load_cohort(os.path.join(tmp, "d.csv"), os.path.join(tmp, "m.csv"))


if __name__ == "__main__":
    unittest.main()
