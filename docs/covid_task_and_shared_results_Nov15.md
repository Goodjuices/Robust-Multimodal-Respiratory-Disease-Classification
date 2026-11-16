# COVID task, shared results layout, figures (November 15)

This covers Hengyu's step list (steps 1–9) as run on Mira's machine.

## 1. Steps run and their checks

| Step | What | Result |
| --- | --- | --- |
| 1 | Sync and environment | Up to date with GitHub; torch 2.8.0. `torchvision==0.23.0` is installed but still missing from `requirements.txt`. |
| 2 | `build_dataset_covid.py` | 10,852 recordings (10,132 healthy, 720 COVID-19), 144 COVID per fold. MD5 `7f098acea04fcf705fb30a0260ee04b6`. |
| 3 | COVID preprocessing + AST features | 10,852 clips decoded, 0 failures. Clips longer than 10.24 s (max 19.7 s) are cut to 10.24 s by AST. |
| 4 | `feature_fingerprint.py --task covid` | Identical to Hengyu's on every line (sum of valid_steps 878,927). |
| 5 | Tabular baselines, both tasks | `results/{dummy,xgboost,tabm,tabpfn}/` (see Section 2) |
| 6 | `ClinicalEncoder` in `src/train.py` | `--clinical_encoder ft` trains without errors (3-epoch test; test output deleted). |
| 7 | COVID dropout runs | Done (15/15 each): `covid_cm_no_dropout`, `covid_cm_dropout0.1`, `covid_cm_dropout0.5`. With every clinical field hidden, macro-F1 is 0.157 without dropout and 0.49–0.51 with any dropout. AUROC is about 0.61 for all four settings. |
| 8 | Early/late fusion, both tasks | `results/early_fusion/`, `results/late_fusion/` |
| 9 | Figures | `src/eval/plots.py` → `results/figures/` |

## 2. Code changes

- **`baselines/tabular.py`, `baselines/run_tabular_sweep.py`:** new `--task covid` option, using `label_covid` with classes covid and healthy. Main-task results are unchanged; the regression check gave bit-identical predictions. COVID runs are written to `data/processed/covid/tabular/`.
- **`baselines/export_results.py` (new):** copies finished runs into Hengyu's layout without retraining:
  - files: `results/<model>/<scheme>_seed<s>_fold<k>.json` and `<scheme>_seed<s>_oof.csv`;
  - classes are in **alphabetical** order, and metrics are recomputed in that order;
  - it checks that every recording appears exactly once and that labels match `dataset.csv`.
- **`src/models/fusion_baselines.py`:**
  - new `--task covid`; the main task is unchanged (bit-identical);
  - new `--method late-crossfit`, Hengyu's late-fusion rule (Section 4).
- **`src/eval/plots.py` (new):** produces the robustness curves, ROC curves for both tasks and the 4-class confusion matrices. Missing inputs are skipped, so you can rerun it as results arrive.

**Shared encoding.** All tabular models use the same 11 columns: scaled age, one-hot gender, two yes/no fields and four missing flags. Hengyu's note allows XGBoost and TabPFN to take NaN values directly instead. Using one encoding keeps the model comparison controlled.

## 3. Rerun

```bash
.venv/bin/python baselines/run_tabular_sweep.py --task covid --tabpfn-checkpoint data/models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
for s in 0 1 2; do .venv/bin/python -m src.models.fusion_baselines --task covid --method early --clinical-features all --seed $s; done
.venv/bin/python baselines/export_results.py
.venv/bin/python -m src.models.fusion_baselines --method late-crossfit --task main
.venv/bin/python -m src.models.fusion_baselines --method late-crossfit --task covid
.venv/bin/python -m src.eval.plots
```

## 4. Late fusion: two weight rules

| | Cross-fitted (Hengyu's rule, `results/late_fusion`) | Validation (`--method late`, Nov 15 doc) |
| --- | --- | --- |
| w chosen on | the other four folds' OOF predictions | this fold's inner validation set |
| criterion | macro-F1, grid 0, 0.1, …, 1 | log loss, grid 0, 0.05, …, 1 |
| clinical model | best mean **validation** macro-F1 (TabM for both tasks) | TabM |

Neither rule uses the test fold's labels. For the shared tables, use the cross-fitted version so everything matches Hengyu's runs.

Do not read w as how much each modality matters. TabM's main-task probabilities are close to uniform, so even w_audio = 0.1 lets audio decide most predictions.

## 5. Results (pooled OOF, mean ± SD over 3 seeds)

| Model | 4-class macro-F1 | 4-class AUROC | COVID macro-F1 | COVID AUROC | COVID recall |
| --- | --- | --- | --- | --- | --- |
| Dummy | 0.165 | 0.498 | 0.483 | 0.500 | 0.00 |
| AST head (audio) | 0.380 ± 0.010 | 0.646 ± 0.005 | 0.524 ± 0.002 | 0.573 ± 0.006 | 0.14 |
| XGBoost | 0.215 ± 0.006 | 0.531 ± 0.006 | 0.547 ± 0.004 | 0.684 ± 0.007 | 0.54 |
| TabM | 0.248 ± 0.001 | 0.527 ± 0.005 | 0.551 ± 0.001 | 0.696 ± 0.003 | 0.52 |
| TabPFN v2 | 0.213 ± 0.013 | 0.528 ± 0.004 | 0.551 ± 0.000 | 0.690 ± 0.004 | 0.53 |
| Early fusion | 0.379 ± 0.014 | 0.653 ± 0.011 | 0.564 ± 0.006 | 0.639 ± 0.003 | 0.21 |
| Late fusion (cross-fitted) | 0.379 ± 0.008 | 0.644 ± 0.006 | **0.584 ± 0.007** | **0.699 ± 0.004** | 0.33 |
| Cross-modal (Hengyu, default dropout) | 0.377 ± 0.016 | 0.660 ± 0.020 | 0.589 ± 0.001 | 0.711 ± 0.007 | |

How to read this:

- **The two tasks behave in opposite ways.**
  - 4-class: audio carries the signal and clinical-only models are near chance.
  - COVID: the self-reported answers carry most of the signal (AUROC about 0.69). Fever and respiratory condition are much more common among COVID recordings. Audio alone is weak (0.57).
- **COVID early fusion is worse than clinical-only on AUROC** (0.639 vs 0.696). In one MLP, 768 audio inputs outnumber 11 clinical ones, and early stopping on macro-F1 favours fitting the audio. Late fusion keeps the clinical model intact and is the best COVID model.
- **The COVID label is self-reported status, and the predictors are self-reported symptoms from the same questionnaire.** High clinical-only performance partly reflects that shared source, not cough acoustics. State this in the paper.
- COVID is 1 : 14 imbalanced, so prefer macro-F1, balanced accuracy, AUROC and COVID recall over accuracy.

## 6. Pending

- **Hengyu's run names.** `plots.py` assumes his default COVID run is saved as `results/covid_cross_modal/`, and that main-task dropout variants use the `cm_*` names in `ROBUSTNESS_RUNS`. If his names differ, edit `ROBUSTNESS_RUNS` and `COVID_ROC_TAGS` at the top of `plots.py`.
