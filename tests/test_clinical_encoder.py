"""ClinicalEncoder: agreed interface, missing-field handling and input checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
import torch
from src.data.clinical import ClinicalPreprocessor
from src.models.clinical_encoder import ClinicalEncoder


def batch():
    values = torch.tensor([[0.5, 1, 1, 0], [-1.2, 0, 0, 1], [0.0, 3, 1, 1]], dtype=torch.float32)
    missing = torch.tensor([[False] * 4, [False, True, False, True], [True] * 4])
    return values, missing


class ClinicalEncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = ClinicalEncoder(d_model=32).eval()

    def test_output_shape_and_dtype(self):
        out = self.encoder(*batch())
        self.assertEqual(tuple(out.shape), (3, 4, 32))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

    def test_missing_placeholder_value_is_ignored(self):
        values, missing = batch()
        changed = values.clone()
        changed[missing] = torch.tensor(float("nan"))  # Garbage in missing cells.
        torch.testing.assert_close(self.encoder(values, missing), self.encoder(changed, missing))

    def test_missing_gender_differs_from_observed_female(self):
        values = torch.zeros(2, 4)
        missing = torch.tensor([[False, False, False, False], [False, True, False, False]])
        tokens = self.encoder.tokenize(values, missing)
        self.assertFalse(torch.allclose(tokens[0, 1], tokens[1, 1]))
        torch.testing.assert_close(tokens[1, 1], self.encoder.missing_token[1])
        # Other fields of the two rows are identical.
        torch.testing.assert_close(tokens[0, [0, 2, 3]], tokens[1, [0, 2, 3]])

    def test_each_field_has_its_own_missing_token(self):
        tokens = self.encoder.tokenize(torch.zeros(1, 4), torch.ones(1, 4, dtype=torch.bool))
        self.assertEqual(len({tuple(t.round(decimals=6).tolist()) for t in tokens[0]}), 4)

    def test_rows_are_independent(self):
        values, missing = batch()
        full = self.encoder(values, missing)
        torch.testing.assert_close(full[1:2], self.encoder(values[1:2], missing[1:2]))

    def test_gradients_reach_missing_tokens_and_embeddings(self):
        encoder = ClinicalEncoder(d_model=16, n_heads=2)
        encoder(*batch()).sum().backward()
        for name in ["missing_token", "age_weight", "gender.weight", "fever.weight"]:
            grad = dict(encoder.named_parameters())[name].grad
            self.assertTrue(grad is not None and grad.abs().sum() > 0, name)

    def test_rejects_bad_inputs(self):
        values, missing = batch()
        bad = values.clone(); bad[0, 1] = 4  # Unknown gender code.
        with self.assertRaises(ValueError):
            self.encoder(bad, missing)
        bad = values.clone(); bad[0, 2] = 0.5  # Not a 0/1 answer.
        with self.assertRaises(ValueError):
            self.encoder(bad, missing)
        with self.assertRaises(ValueError):
            self.encoder(values[:, :3], missing[:, :3])
        with self.assertRaises(ValueError):
            self.encoder(values, missing.int())
        with self.assertRaises(ValueError):
            ClinicalEncoder(d_model=30, n_heads=4)

    def test_zero_layers_returns_tokenizer_output(self):
        encoder = ClinicalEncoder(d_model=8, n_layers=0, n_heads=2)
        values, missing = batch()
        torch.testing.assert_close(encoder(values, missing), encoder.tokenize(values, missing))

    def test_accepts_clinical_preprocessor_output(self):
        df = pd.DataFrame({"age": [30, np.nan, 61], "gender": ["female", "male", None],
                           "respiratory_condition": [1, 0, np.nan], "fever_muscle_pain": [0, np.nan, 1]})
        values, missing = ClinicalPreprocessor().fit(df).transform(df)
        out = self.encoder(torch.from_numpy(values), torch.from_numpy(missing))
        self.assertEqual(tuple(out.shape), (3, 4, 32))


if __name__ == "__main__":
    unittest.main()
