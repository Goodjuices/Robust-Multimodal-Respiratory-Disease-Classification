# Clinical encoder (November 17)

`src/models/clinical_encoder.py` provides `ClinicalEncoder`, the clinical
branch of Hengyu's cross-modal model. Tests are in `tests/test_clinical_encoder.py`.

## 1. Interface (agreed with Hengyu)

```python
import torch
from src.data.clinical import ClinicalPreprocessor
from src.models.clinical_encoder import ClinicalEncoder

pre = ClinicalPreprocessor().fit(train_df)        # inner-training rows only
values, missing = pre.transform(batch_df)         # numpy float32 [B,4], bool [B,4]

encoder = ClinicalEncoder(d_model=256)            # n_layers=2, n_heads=4, dropout=0.1 by default
tokens = encoder(torch.from_numpy(values), torch.from_numpy(missing))   # [B, 4, d_model]
```

- **Field order:** age (standardized), gender code (0 female, 1 male, 2 other,
  3 observed unknown), respiratory_condition (0/1), fever_muscle_pain (0/1).
- **Missing mask:** `missing` is required and must be `torch.bool`; True means
  missing. A missing value is stored as 0, which is also "female" or "no", so the
  encoder relies only on the mask. Whatever value sits in a missing cell (even
  NaN) is ignored.
- **Output:** one token per field, in the same order. Tokens for missing fields
  are kept: they say "this answer is absent". Do **not** pass them as
  `key_padding_mask` in cross-attention.
- **Batching:** move `values` and `missing` to the model's device together.
  Clinical rows must be aligned with audio rows by UUID before batching (see
  `docs/Step_two_Nov9.md`).

## 2. Architecture (FT-Transformer)

1. **Feature tokenizer.** Each field has its own parameters, so a token also
   identifies its field and no position embedding is needed.
   - Age: `age * w_age + b_age`.
   - Gender: an embedding with 4 rows. Gender is a category and is never treated
     as a number.
   - Respiratory condition and fever: an embedding with 2 rows each.

   Initialization follows the FT-Transformer paper: uniform(±1/√d).
2. **Missing tokens.** Each field has its own learnable missing token, which
   replaces that field's token whenever `missing` is True. A record with no
   clinical answers becomes four missing tokens.
3. **Self-attention.** `n_layers` pre-norm Transformer encoder layers (GELU
   activation, feed-forward width `ffn_multiplier × d_model`) run across the 4
   field tokens, followed by a final LayerNorm. `n_layers=0` returns the raw
   tokenizer output, which is useful as an ablation.

With `d_model=64` and the defaults, the encoder has about 68k parameters.

## 3. Input checks

The encoder raises `ValueError` in these cases:

- `values` is not `[B, 4]`.
- `missing` has a different shape or is not bool.
- An observed gender is not one of 0–3.
- An observed respiratory or fever value is not 0 or 1.
- An observed value is not finite.
- `d_model` is not divisible by `n_heads`.

These checks are there so a misaligned or unencoded batch fails loudly instead
of training on garbage.

## 4. Tests

Run:

```bash
.venv/bin/python -B -m unittest tests.test_clinical_encoder -v
```

The tests cover:

- output shape;
- missing placeholders being ignored;
- a missing gender giving a different token from an observed female;
- a different missing token for each field;
- rows being independent of each other in a batch;
- gradients reaching the missing tokens and embeddings;
- input validation;
- `n_layers=0`;
- direct use of `ClinicalPreprocessor` output.

The encoder was also run on all 2,536 recordings with no errors and finite
outputs.

## 5. Settings to confirm with Hengyu

- `d_model` must match the dimension his cross-attention expects. If the audio
  tokens stay at 768, either project them down or set `d_model=768`.
- `n_layers`, `n_heads` and `dropout`. The defaults (2, 4, 0.1) are a small
  starting point, not tuned.
- Modality dropout during training can be done in the training loop by setting
  entries of `missing` to True. The encoder then uses the missing tokens, exactly
  as at test time. This is the same idea as `field_dropout` in
  `src/models/fusion_baselines.py`.
