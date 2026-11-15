# Step four: early and late fusion baselines (November 15)

## 1. What changed

- `src/models/fusion_baselines.py`: early fusion (with three clinical-input
  ablations), an audio-only control, and late fusion.
- `src/eval/protocol.py`: `inner_split(..., sort=False)` returns rows in the
  order `train_test_split` produced them, which the AST recipe needs to
  reproduce its training order. Same rows either way.
- `src/eval/aggregate.py`: now includes fusion runs. The reference for every
  paired difference is the local audio-only rerun (Section 4).
- `tests/test_fusion.py`: ablation column sets, class-order mapping, weight
  selection, and the split check for saved predictions.

No file owned by Hengyu was edited. `ASTHead` is imported. The training loop
in `src/train_ast_head.py` is copied into `train_mlp` with one change: the input
width is a parameter. Its hyperparameters are unchanged.

## 2. Models

All models use the shared protocol: outer folds from `dataset.csv`, 10%
validation split seeded by the model seed, seeds 0–2, CPU.

| Run name | Input | Purpose |
| --- | --- | --- |
| `early-none` | 768-d pooled AST | Audio-only control: the AST-head recipe on this machine, same code path as fusion |
| `early-all` | AST + 11 clinical columns (values + missing flags) | Early fusion |
| `early-values` | AST + 7 columns (values, missing = 0 placeholder) | Ablation: clinical values without missingness indicators |
| `early-missing` | AST + 4 missing flags | Ablation: missingness pattern only |
| `late-tabm` | w·p(audio) + (1−w)·p(TabM) | Late fusion |

**Early fusion.** Clinical columns come from `baselines/tabular.py`
`design_matrix`, with age statistics fitted on inner-training rows. All input
columns are standardized with inner-training mean and SD, exactly as the AST
head standardizes its audio input. The MLP has hidden size 256, dropout 0.3,
AdamW (lr 1e-3, weight decay 1e-4) and batch size 64. Its loss is class-weighted,
and it early-stops on validation macro-F1 with patience 20. Only the input
differs from the audio control. The model trains with alphabetical class IDs
(as the AST head does) and saves columns in `CLASSES` order.

**Late fusion.** The audio weight w is chosen on a 0.05 grid from 0 to 1 by
validation log loss, using the `early-none` and TabM validation predictions.
Both models use the same validation rows; the code checks this by UUID. Ties
keep the larger audio weight. Outer-test labels are never used. Log loss is used
instead of macro-F1 because macro-F1 on ~200 validation recordings (~14
obstructive) is too coarse to compare 21 weights. Caveat: both models were
early-stopped on these same validation rows, so their validation probabilities
are slightly optimistic. Chosen weights ranged from 0.40 to 1.00 (median 0.65).

## 3. Run

About 15 s per seed and setting on an Apple M-series CPU:

```bash
for s in 0 1 2; do
  for f in none all values missing; do
    .venv/bin/python -m src.models.fusion_baselines --method early --clinical-features $f --seed $s --check-ast
  done
  .venv/bin/python -m src.models.fusion_baselines --method late --clinical-model tabm --seed $s
done
.venv/bin/python -m src.eval.aggregate
```

Late fusion needs the `early-none` runs and the tabular sweep. Outputs go to
`data/processed/fusion/full/<name>_fold<k>_seed<s>_val10-seedsplit/`, which is
Git-ignored. Existing directories are skipped and never overwritten. If you
change the fusion code, delete `data/processed/fusion/full` and rerun
everything: the aggregator rejects a model whose runs have different code hashes.

## 4. Reproducing the saved AST head

`--check-ast` compares `early-none` with `results/ast_head`. In 13 of 15 folds,
every recording gets the same predicted class and the same best epoch.
Probabilities differ by about 1e-5 (median), which is floating-point drift
between machines. In seed 1 fold 0, that drift changed which epoch had the best
validation macro-F1 (40 here vs 25 saved), so 25% of that fold's predictions
differ (fold macro-F1 0.343 vs 0.347). The pooled OOF metrics of the two are
indistinguishable (paired Δ macro-F1 CI [−0.002, +0.003]). Local reruns are
deterministic.

Consequence: fusion is compared with the local rerun, not with the saved files,
so the only difference is the input. It also shows that early stopping on a
small validation set is sensitive to tiny numerical changes, which is part of
why seed SD is about 0.01.

## 5. Results (pooled OOF, `results/baseline_comparison.md`)

| Model | Macro-F1 | Macro AUROC | Δ AUROC vs audio, 95% CI |
| --- | --- | --- | --- |
| Audio only (local) | 0.380 ± 0.011 | 0.646 ± 0.006 | — |
| Early fusion (all 11) | 0.379 ± 0.014 | 0.653 ± 0.011 | [+0.003, +0.013] |
| Early, values only | 0.389 ± 0.015 | 0.660 ± 0.005 | [+0.008, +0.021] |
| Early, flags only | 0.379 ± 0.007 | 0.652 ± 0.009 | [+0.002, +0.012] |
| Late fusion (TabM) | 0.381 ± 0.012 | 0.655 ± 0.006 | [+0.003, +0.014] |

How to read this:

- Adding clinical data **improves ranking slightly** (AUROC +0.007 to +0.014).
  It does **not clearly improve macro-F1**: every macro-F1 CI includes or
  touches zero.
- **Values only does best; adding the missing flags does not help.** Early fusion
  with flags (`early-all`) is no better than flags alone. The 4 flags alone give
  about the same AUROC gain as all 11 columns. So the missingness pattern may
  carry a little label information, or the gain may come from the extra inputs
  changing training. These experiments cannot separate the two.
- **Obstructive disease does not improve.** Obstructive recall is 0.18–0.21 for
  all fusion models vs 0.21 audio-only. AUROC rises a little (0.595 → 0.61) and
  AP stays about 0.11. TabM on clinical data alone has the highest obstructive
  recall (0.33), but late fusion barely uses it.
- **On naturally missing records** (n = 274), fusion is about as good as audio
  only. The fusion models do not break when clinical data are absent, but this is
  descriptive, not a masking experiment.

**Uncertainty caveats.** The CIs resample recordings only. Seed SD (0.005–0.015)
is about the same size as the gains, and five comparisons against one reference
are shown without multiplicity correction. Treat the AUROC gain as
"small and consistent in direction", not as an established effect. The
controlled masking experiments (Nov 21) are what should test robustness.

## 6. Next

- Masking experiments: mask clinical fields at 0–50% in the outer test set only,
  with repeated reproducible masks, for early and late fusion. Late fusion with a
  missing clinical modality falls back to w = 1 or to TabM's all-missing output;
  decide which and document it. Also train early fusion with and without
  modality dropout.
- `ClinicalEncoder` (`[batch, 4, d]` tokens) for Hengyu's cross-modal model,
  once the interface is agreed.
- TabPFN, once a checkpoint is available; late fusion can then use
  `--clinical-model tabpfn`.
