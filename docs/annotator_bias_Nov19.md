# Annotator bias analysis (November 19)

`src/eval/annotator.py` measures how much the 4-class labels depend on which
physician labeled each recording. Tables: `results/annotator.md` (and `.json`).
Tests: `tests/test_annotator.py`. Nothing is retrained except four small
logistic regressions in Section 3; all model numbers use the saved out-of-fold
(OOF) files in `results/<model>/4class_seed<s>_oof.csv`.

```bash
.venv/bin/python -m src.eval.annotator      # about 1 min
```

## 1. Why this matters

2,445 of 2,536 recordings (96%) have **one** expert label; the other 91 have
four. No recording has two or three. So for almost every recording, the label is
one physician's opinion, and the "majority vote" in `build_dataset.py` changes
nothing. Expert identity comes from which `diagnosis_<k>` column is filled in
`metadata_compiled.csv` (COUGHVID keeps each physician in the same column).

## 2. Findings

1. **Experts use the classes very differently.** Among single-expert
   recordings, expert 2 labels 5% healthy and 14% obstructive; expert 1 labels
   27% healthy and 2% obstructive. χ² = 211, p ≈ 1e-40, Cramér's V = 0.17.
   Expert 2 supplies 82 of the 173 obstructive labels.
2. **It is labeling habit, not case mix.** On the 91 recordings all four
   heard, the same pattern appears (expert 2: 2% healthy, 19% obstructive;
   others: 22–28% healthy, 3% obstructive). Fleiss' κ = 0.18, and all four
   agree on only 18% of recordings.
3. **Assignment to experts looks random.** A linear model predicts the expert
   only slightly above chance from audio (AUROC 0.54), clinical answers (0.53)
   or recording length and cough score (0.52). So different experts heard
   similar recordings, and the label differences come from the experts.
4. **Every audio model scores lower against experts 1 and 2 than against
   experts 3 and 4.** For example, cross-modal macro AUROC is 0.59 / 0.64 / 0.67
   / 0.69 across experts 1–4. This affects all models the same way, so it does
   not change the model ranking.
5. **Higher-agreement labels are much easier to predict.** On the 91 recordings
   with four experts (majority label), the audio models reach macro AUROC about
   0.81 (seed-averaged). Random sets of 91 single-expert recordings with the
   same class counts give 0.66 (95% range 0.56–0.77), so p ≤ 0.004 for every
   audio and fusion model. Clinical-only models show no such gain. This
   suggests label noise, not just model capacity, limits the main-task scores.
6. **Knowing the expert would help a lot (oracle bound).** If each prediction
   is reweighted by the labeling expert's class prior (estimated on the other
   folds), macro-F1 on single-expert recordings rises by 0.01–0.04 for the
   audio and fusion models (cross-modal: 0.373 → 0.414), and obstructive recall rises from about 0.20 to
   0.25–0.38. The expert is unknown at test time, so this is a measure of the
   cost of annotator disagreement, not a model to report as a result.
   Use macro-F1 here, not AUROC: the corrected AUROC also includes the expert
   signal itself (the dummy model goes from 0.50 to 0.60 AUROC from the
   expert alone).

## 3. What to write in the paper

- **Data section:** a table of label mix per expert (Section 1 of
  `results/annotator.md`), the κ = 0.18 on the 91 shared recordings, and the
  statement that 96% of labels come from one physician.
- **Results:** report the multi-expert subset as a secondary, higher-agreement
  test set (n = 91, only 3 obstructive). Give the random-subset comparison so
  readers can see it is not small-sample luck.
- **Limitations:** performance is bounded by label agreement; the
  obstructive class depends heavily on one physician; the expert-prior oracle
  shows how much of the gap is due to annotator habit.

## 4. Caveats

- The multi-expert majority labels exclude 4-way ties (dropped in
  `build_dataset.py`), so the 91 kept recordings are ones with some consensus.
  That is part of why they are easier.
- The 91 recordings were chosen by the COUGHVID authors for their agreement
  study; we do not know exactly how they were sampled.
- Expert 1 has 9 obstructive labels and the multi-expert subset has 3;
  per-group obstructive recall is not reliable there.
- Section 3 uses a strongly regularized linear model. A more flexible model
  might predict the expert a little better, but the point is that the
  expert is not knowable at test time.

## 5. Possible next steps (not done)

- **Annotator-aware training:** one output head per expert (or an expert
  embedding used only in training), predicting with the average of the heads at
  test time. This is cheap to try with the early-fusion MLP in
  `src/models/fusion_baselines.py` and would be a small extra contribution.
- **Expert-stratified folds:** folds are already balanced by expert (110–145
  per expert per fold), so re-splitting is not needed.
- **Add the per-expert table for `cross_modal_ft`** once Hengyu's FT-Transformer
  runs exist; it picks up new runs automatically if they are added to `MODELS`
  at the top of `annotator.py`.
