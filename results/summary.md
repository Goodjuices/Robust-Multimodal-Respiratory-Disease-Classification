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
(per field or whole questionnaire) lowers fusion AUROC by at most 0.004, and fusion stays at or
above audio-only; clinical-only models lose 0.013–0.015 AUROC. Modality dropout showed no
measurable benefit. Full tables: `results/missingness.md`.

| Model | Input | Macro-F1 | Macro AUROC | Balanced acc | Recall: healthy / lower / obstructive / other_inf |
| --- | --- | --- | --- | --- | --- |
| AST head (MLP) | Audio (pooled) | 0.376 ± 0.009 | 0.662 ± 0.004 | 0.393 ± 0.007 | 0.541 / 0.341 / 0.210 / 0.481 |
| ResNet-50 | Audio (spectrogram) | 0.339 ± 0.007 | 0.639 ± 0.006 | 0.371 ± 0.012 | – |
| Cross-modal, audio only | Audio (tokens) | 0.356 ± 0.011 | 0.677 | 0.392 | 0.540 / 0.489 / 0.193 / 0.347 |
| Cross-modal | Audio + clinical | 0.371 ± 0.015 | 0.677 ± 0.012 | 0.405 ± 0.016 | 0.620 / 0.423 / 0.200 / 0.375 |
| Clinical-only logistic regression (sanity check) | Clinical | 0.221 | 0.534 | – | – |
