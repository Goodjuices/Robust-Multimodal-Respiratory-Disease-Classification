| Model | Input | Macro-F1 | Macro AUROC | Balanced acc | Recall: healthy / lower / obstructive / other_inf |
| --- | --- | --- | --- | --- | --- |
| AST head (MLP) | Audio (pooled) | 0.376 ± 0.009 | 0.662 ± 0.004 | 0.393 ± 0.007 | 0.541 / 0.341 / 0.210 / 0.481 |
| XGBoost (balanced) | Clinical (11 columns) | 0.215 ± 0.006 | 0.531 ± 0.006 | 0.258 ± 0.010 | 0.393 / 0.217 / 0.268 / 0.154 |
| TabM (balanced) | Clinical (11 columns) | 0.248 ± 0.001 | 0.527 ± 0.005 | 0.282 ± 0.003 | 0.255 / 0.246 / 0.329 / 0.298 |
| TabPFN v2 (balanced) | Clinical (11 columns) | 0.213 ± 0.013 | 0.528 ± 0.004 | 0.254 ± 0.005 | 0.052 / 0.058 / 0.037 / 0.868 |
| Dummy (class prior) | — | 0.165 ± 0.000 | 0.498 ± 0.000 | 0.250 ± 0.000 | 0 / 0 / 0 / 1 |

AST row: mean over folds, then mean ± SD over seeds (from `src/train_ast_head.py`).
Clinical rows: pooled out-of-fold metrics, mean ± SD over seeds, same folds and the
same inner validation rule (`src/eval/protocol.py`). The fully consistent table,
with bootstrap CIs and paired differences, is `results/baseline_comparison.md`
(regenerate with `python -m src.eval.aggregate`).

Fusion baselines (Nov 15, `docs/fusion_baselines_Nov17.md`): early fusion and late fusion (AST + TabM)
raise macro AUROC by about 0.007–0.014 over an audio-only rerun, with no clear macro-F1 gain.
Full table with ablations and paired bootstrap differences: `results/baseline_comparison.md`.

Clinical missingness (Nov 15, `docs/missingness_Nov21.md`): masking up to 50% of clinical answers
(per field or whole questionnaire) lowers fusion AUROC by at most 0.002, and fusion stays at or
above audio-only; clinical-only models lose 0.012–0.015 AUROC (per-fold values, Nov 22). Adding modality dropout to early
fusion showed no measurable benefit on the 4-class task. Full tables: `results/missingness.md`.

**Modality dropout (cross-modal model).** Mean over folds, then mean ± SD over seeds (np.std, as in
`summarize_results.py`); "100% hidden"
means every clinical field is hidden at test time (`metrics_by_mask_rate["1.0"]`).
- COVID task: dropout is essential for robustness. With every clinical field hidden, macro-F1 falls
  from 0.588 to 0.157 ± 0.051 without dropout (below the dummy baseline, 0.483) but stays at
  0.510 ± 0.013 with the default setting (each field hidden with probability 0.3, all fields hidden
  for 10% of samples), close to the audio-only models (cross-modal audio only 0.527, AST head 0.524).
  Dropout 0.1 and 0.5 behave like the default (0.513 and 0.491).
- What fails without dropout is the decision, not the ranking: with all fields hidden, AUROC is about
  0.61 for every setting (0.608 without dropout, 0.610 default), but the no-dropout model labels 88%
  of recordings as COVID (prevalence 6.6%), against 6% for the default. Dropout teaches the model what
  an empty questionnaire means, so the audio signal it still has stays usable.
- 4-class task: clinical fields carry almost no signal (clinical-only AUROC ≈ 0.53), so hiding all of
  them barely matters with or without dropout. Macro-F1 from 0% to 100% hidden: no dropout
  0.369 → 0.349, dropout 0.1 0.372 → 0.364, default 0.371 → 0.367, dropout 0.5 0.361 → 0.358;
  AUROC changes by at most 0.004 in every setting. Without clinical signal there is nothing for
  dropout to protect, which is the contrast with the COVID task.
- Runs: `results/{cm_no_dropout, cm_dropout0.1, cross_modal, cm_dropout0.5}` and the same names with
  a `covid_` prefix. Figure: `results/figures/robustness_summary.png` (both tasks, shared scale).

| Model | Input | Macro-F1 | Macro AUROC | Balanced acc | Recall: healthy / lower / obstructive / other_inf |
| --- | --- | --- | --- | --- | --- |
| AST head (MLP) | Audio (pooled) | 0.376 ± 0.009 | 0.662 ± 0.004 | 0.393 ± 0.007 | 0.541 / 0.341 / 0.210 / 0.481 |
| ResNet-50 | Audio (spectrogram) | 0.339 ± 0.007 | 0.639 ± 0.006 | 0.371 ± 0.012 | – |
| Cross-modal, audio only | Audio (tokens) | 0.356 ± 0.011 | 0.677 | 0.392 | 0.540 / 0.489 / 0.193 / 0.347 |
| Cross-modal | Audio + clinical | 0.371 ± 0.015 | 0.677 ± 0.012 | 0.405 ± 0.016 | 0.620 / 0.423 / 0.200 / 0.375 |
| Clinical-only logistic regression (sanity check) | Clinical | 0.221 | 0.534 | – | – |
