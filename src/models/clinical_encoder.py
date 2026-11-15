"""FT-Transformer-style encoder for the four clinical fields.

Interface agreed with Hengyu for src/models/cross_modal.py:

    encoder = ClinicalEncoder(d_model)
    tokens = encoder(values, missing)      # [B, 4, d_model], one token per field

values  float32 [B, 4] from ClinicalPreprocessor.transform, field order
        age (standardized), gender code (0 female, 1 male, 2 other, 3 unknown),
        respiratory_condition (0/1), fever_muscle_pain (0/1).
missing bool [B, 4], True = missing. Missing values hold a placeholder 0, which
        is also a real code (female / "no"), so the mask is the only reliable
        signal and is always applied here.

How it works (Gorishniy et al., 2021, "Revisiting deep learning models for
tabular data"):
1. Feature tokenizer: each field gets its own d_model token.
   - age (numeric):      token = age * w_age + b_age
   - gender (categorical): embedding table with 4 rows (never used as a number)
   - respiratory, fever (binary): embedding table with 2 rows each
   Every field has its own parameters, so tokens already identify their field
   and no extra position embedding is needed.
2. Missing fields: the token is replaced by a learnable missing token, one per
   field ("age missing" differs from "gender missing"). Missing tokens are NOT
   masked out of attention: they carry the information that the answer is absent.
3. Pre-norm Transformer encoder layers (self-attention across the 4 field
   tokens), then a final LayerNorm. n_layers=0 returns the tokenizer output.
"""
import math

import torch
import torch.nn as nn

FIELDS = ("age", "gender", "respiratory_condition", "fever_muscle_pain")
N_GENDER = 4  # female, male, other, observed-unknown (src/data/clinical.py)


class ClinicalEncoder(nn.Module):
    def __init__(self, d_model, n_layers=2, n_heads=4, dropout=0.1, ffn_multiplier=2):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.age_weight = nn.Parameter(torch.empty(d_model))
        self.age_bias = nn.Parameter(torch.empty(d_model))
        self.gender = nn.Embedding(N_GENDER, d_model)
        self.respiratory = nn.Embedding(2, d_model)
        self.fever = nn.Embedding(2, d_model)
        self.missing_token = nn.Parameter(torch.empty(len(FIELDS), d_model))
        # FT-Transformer tokenizer initialisation: uniform(-1/sqrt(d), 1/sqrt(d)).
        bound = 1 / math.sqrt(d_model)
        for tensor in [self.age_weight, self.age_bias, self.gender.weight, self.respiratory.weight,
                       self.fever.weight, self.missing_token]:
            nn.init.uniform_(tensor, -bound, bound)
        if n_layers > 0:
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=ffn_multiplier * d_model,
                                               dropout=dropout, activation="gelu", batch_first=True,
                                               norm_first=True)
            self.layers = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model),
                                                enable_nested_tensor=False)
        else:
            self.layers = nn.Identity()

    @staticmethod
    def _codes(column, observed, n_codes, name):
        """Integer IDs for a categorical column; missing rows get a safe dummy 0."""
        codes = column.round().long()
        bad = observed & ((codes < 0) | (codes >= n_codes) | ((column - codes).abs() > 1e-4))
        if bad.any():
            raise ValueError(f"Observed {name} values must be integers in [0, {n_codes - 1}]")
        return torch.where(observed, codes, torch.zeros_like(codes))

    def tokenize(self, values, missing):
        """Feature tokenizer + missing tokens, before self-attention: [B, 4, d]."""
        if values.dim() != 2 or values.shape[1] != len(FIELDS):
            raise ValueError(f"values must have shape [B, 4], got {tuple(values.shape)}")
        if missing.shape != values.shape or missing.dtype != torch.bool:
            raise ValueError("missing must be a bool tensor with the same shape as values")
        observed = ~missing
        # Zero out placeholders first, so NaN/inf in a missing cell cannot leak.
        values = torch.where(missing, torch.zeros_like(values), values).float()
        if not torch.isfinite(values).all():
            raise ValueError("Observed clinical values must be finite")
        tokens = torch.stack([
            values[:, 0:1] * self.age_weight + self.age_bias,
            self.gender(self._codes(values[:, 1], observed[:, 1], N_GENDER, "gender")),
            self.respiratory(self._codes(values[:, 2], observed[:, 2], 2, "respiratory_condition")),
            self.fever(self._codes(values[:, 3], observed[:, 3], 2, "fever_muscle_pain")),
        ], dim=1)
        return torch.where(missing[..., None], self.missing_token.expand_as(tokens), tokens)

    def forward(self, values, missing):
        return self.layers(self.tokenize(values, missing))
