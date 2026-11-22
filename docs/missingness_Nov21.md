# Step five: clinical missingness experiments (November 15)

## 1. What changed

- `src/eval/missingness.py`: the masking experiment runner. It writes
  `results/missingness.{md,json,csv}`.
- `src/models/fusion_baselines.py`: `fit_early` returns a predictor that can be
  reused on masked inputs. `train_mlp` has an optional `field_dropout`
  (clinical dropout during training). With dropout off, outputs are unchanged:
  the predictions are bit-identical to the saved fusion runs.
- `tests/test_missingness.py`: mask reproducibility, mask rates, and a check
  that a masked answer is encoded exactly like a naturally missing one.

## 2. What "missing" means here

Three cases are kept separate:

| Case | Where | Status |
| --- | --- | --- |
| **Individual clinical fields** missing | `field` masking | Done |
| **Entire clinical modality** missing | `record` masking | Done |
| **Audio** missing | not tested | Out of scope for these baselines; every recording has audio. Belongs with Hengyu's cross-modal model if needed. |
| **Naturally missing** questionnaires (274 records, 10.8%) | `results/baseline_comparison.md`, subgroup rows | Descriptive only (Section 5) |

**Field masking.** Each observed answer (age, gender, respiratory_condition,
fever_muscle_pain) in the outer test set is removed independently with
probability r.

**Record masking.** A test recording loses its whole questionnaire with
probability r.

Both use r = 0, 0.1, …, 0.5 and 10 masks per (type, rate). Naturally missing
answers stay missing at every rate. The report gives the resulting actual
missingness: at r = 0.5, 56% of cells are missing under either type. Under field
masking only 17% of records are fully empty; under record masking it is 55%.

**Design choices:**

- Masks are seeded by (type, rate, repeat) only, so every model and seed sees
  the same masks. This makes the comparisons paired.
- Only outer-test answers are masked. Training and validation use the real data.
- A masked answer becomes NaN in a copy of `dataset.csv`, so it goes through the
  normal encoding (placeholder + missing flag). A test checks this.
- All models are retrained inside the runner. Unmasked predictions match the
  saved runs to within CSV rounding (≤ 4e-6). The report's Checks section
  lists the differences.

## 3. Models

| Model | Notes |
| --- | --- |
| TabM, XGBoost | Clinical only; the same code path as `baselines/tabular.py` |
| Audio only | Never masked; a flat reference line |
| Early fusion | Audio + 11 clinical columns (values + flags) |
| Early fusion, values only | No flags: a masked field looks like "no" or the mean age |
| Early fusion + dropout | Same as early fusion, trained with clinical dropout. Each training example loses all fields with p = 0.2, otherwise each field with p = 0.2. Fixed in advance, not tuned. Dropped fields get the missing encoding. |
| Late fusion (TabM) | w comes from unmasked validation; TabM sees the masked input. A recording with no clinical data has no fallback to w = 1: TabM's all-missing prediction is still blended in, as for natural missingness. |

## 4. Results (`results/missingness.md`)

> **Update, Nov 22 (team reporting rule).** `results/missingness.md` is now computed
> per outer test fold, averaged over folds and masks, then mean ± SD over seeds
> (np.std, as in `src/eval/summarize_results.py`). The numbers in this section are
> the earlier pooled values. Per-fold values at r = 0.5: fusion models lose at most
> 0.002 AUROC and 0.004 macro-F1 (previously 0.004 / 0.004); TabM and XGBoost lose
> 0.012–0.015 AUROC. At r = 0 the rows match `summarize_results.py` exactly (e.g.
> audio only 0.662, early fusion 0.667, TabM 0.529). Point 5 below no longer holds:
> per fold, XGBoost macro-F1 falls slightly with masking (−0.005 field, −0.024
> record). The conclusions in points 1–4 are unchanged. Quote `results/missingness.md`,
> not this section.

Macro AUROC, mean ± SD over seeds. Δ is the change at r = 0.5 relative to r = 0,
for the same model and seed.

| Model | r = 0 | Field masking, r = 0.5 (Δ) | Record masking, r = 0.5 (Δ) |
| --- | --- | --- | --- |
| Audio only | 0.646 | 0.646 (0) | 0.646 (0) |
| TabM | 0.527 | 0.514 (−0.013) | 0.512 (−0.015) |
| XGBoost | 0.531 | 0.516 (−0.015) | 0.518 (−0.013) |
| Early fusion | 0.653 | 0.650 (−0.003) | 0.650 (−0.003) |
| Early fusion, values only | 0.660 | 0.659 (−0.001) | 0.659 (−0.001) |
| Early fusion + dropout | 0.650 | 0.649 (−0.001) | 0.649 (−0.001) |
| Late fusion (TabM) | 0.655 | 0.654 (−0.000) | 0.654 (−0.001) |

How to read this:

1. **Fusion models barely degrade.** With up to half the clinical data removed,
   every fusion model loses at most 0.004 AUROC and 0.004 macro-F1. All of them
   stay at or above audio-only. The reason matters: the clinical data added
   only 0.007–0.014 AUROC in the first place, so there is little to lose. This
   shows the fusion models do not break when clinical data are missing. It is
   **not** evidence that they cleverly compensate for missing data.
2. **Clinical-only models lose a large share of their small signal.** TabM's
   AUROC drops by 0.013–0.015, from a base of only 0.03 above chance. TabM's
   obstructive recall falls from 0.33 to 0.14–0.16. Obstructive predictions lean
   heavily on the self-reported respiratory-condition answer.
3. **Modality dropout shows no measurable benefit here.** The dropout model
   degrades about as little as the others (−0.001). Its unmasked AUROC
   (0.650) is slightly below early fusion without dropout (0.653), but the
   difference is within seed SD. There is too little clinical signal for
   dropout to matter. Test dropout again on the cross-modal model, where it is
   part of the proposed method.
4. **Values-only is the best and most robust early-fusion variant.** Removing
   the flags means a missing answer looks like "no" or the mean age. The model
   seems to have learned to rely on clinical values only lightly.
5. **XGBoost macro-F1 rises with masking (+0.013).** Its AUROC falls, so its
   ranking gets worse. The macro-F1 rise comes from where predictions cross the
   decision boundary changing, not from better discrimination. Do not report it
   as an improvement.

**Uncertainty.** The ± values are SD over the three seeds, after averaging over
10 masks. They do not include uncertainty from which recordings were
evaluated. The bootstrap CIs in `results/baseline_comparison.md` show that
over-recordings uncertainty (about ±0.015 AUROC) is far larger than these
degradations. Report the degradations as "≤ 0.004", not as precise values.

## 5. Naturally missing records

See the "Natural clinical missingness" table in
`results/baseline_comparison.md`. On the 274 recordings with no clinical data,
the fusion models perform about as well as audio-only. Clinical-only models
fall below chance (AUROC 0.45–0.46). This subgroup can differ from the rest in
more than missingness (who skips the questionnaire, recording conditions), so
report it next to the masking results, not as part of them.

## 6. Run

```bash
.venv/bin/python -m src.eval.missingness                       # ~2 min, 3 seeds × 10 masks
.venv/bin/python -m src.eval.missingness --seeds 0 --repeats 2 --output /tmp/check   # quick check
```

It needs the saved tabular and fusion runs only for the r = 0 check. Training
uses `dataset.csv` and the cached AST features.

## 7. Open points

- Figures (degradation curves) belong to Nov 24. `results/missingness.csv`
  has one row per (model, seed, type, rate, mask) for plotting.
- Hengyu's cross-modal model can be added to this runner once `src/train.py`
  exists. It needs a way to predict from a masked DataFrame, which is the same
  interface as `predict_rows(frame, rows)` here.
- A late-fusion variant with an explicit w = 1 fallback for records with no
  clinical data is a cheap addition if you want that comparison.
