"""The pooled results summary must align by UUID/class name and skip invalid runs."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.main_results import SEEDS, FOLDS, align, fast_scores, load_run

TASK = {"label": "label_covid", "classes": ["covid", "healthy"]}


def truth():
    return pd.DataFrame({"uuid": ["a", "b", "c", "d", "e"], "fold": [0, 1, 2, 3, 4],
                         "label_covid": ["covid", "healthy", "healthy", "covid", "healthy"]}).set_index("uuid")


def pred(t):
    return pd.DataFrame({"uuid": t.index[::-1], "fold": t.fold[::-1].to_numpy(),
                         "label": t.label_covid[::-1].to_numpy(),
                         "prob_healthy": [.6, .2, .7, .9, .3], "prob_covid": [.4, .8, .3, .1, .7]})


def write_run(directory, config):
    t = truth()
    directory.mkdir()
    for seed in SEEDS:
        pred(t).to_csv(directory / f"covid_seed{seed}_oof.csv", index=False)
        for fold in FOLDS:
            (directory / f"covid_seed{seed}_fold{fold}.json").write_text(
                json.dumps({"device": "cpu", "seed": seed, "fold": fold, "config": config}))


class MainResultsTests(unittest.TestCase):
    def test_align_reorders_rows_and_columns(self):
        prob = align(pred(truth()), truth(), TASK, "test")
        np.testing.assert_allclose(prob[:, 0], [.7, .1, .3, .8, .4])   # prob_covid in truth order

    def test_align_rejects_label_mismatch(self):
        p = pred(truth())
        p.loc[0, "label"] = "covid" if p.loc[0, "label"] == "healthy" else "healthy"
        with self.assertRaises(ValueError):
            align(p, truth(), TASK, "test")

    def test_load_run_reads_complete_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp) / "tabm", {"model": "tabm"})
            runs, info = load_run(Path(tmp) / "tabm", "covid", truth(), TASK)
        self.assertEqual(sorted(runs), SEEDS)
        self.assertEqual(info["device"], "cpu")

    def test_load_run_skips_audio_only_runs_and_missing_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp) / "cm_audio_only", {"drop_all_clinical": 1.0})
            runs, why = load_run(Path(tmp) / "cm_audio_only", "covid", truth(), TASK)
            self.assertIsNone(runs)
            self.assertIn("rate 0", why)
            write_run(Path(tmp) / "fixed", {"drop_all_clinical": 1.0})
            for f in (Path(tmp) / "fixed").glob("*.json"):
                record = json.loads(f.read_text()); record["main_mask_rate"] = 1.0
                f.write_text(json.dumps(record))
            runs, _ = load_run(Path(tmp) / "fixed", "covid", truth(), TASK)
            self.assertEqual(sorted(runs), SEEDS)
            runs, why = load_run(Path(tmp) / "absent", "covid", truth(), TASK)
            self.assertIsNone(runs)

    def test_fast_scores_matches_perfect_prediction(self):
        y = np.array([0, 1, 1, 0])
        prob = np.array([[.9, .1], [.2, .8], [.3, .7], [.6, .4]])
        np.testing.assert_allclose(fast_scores(y, prob), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
