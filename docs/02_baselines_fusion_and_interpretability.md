# Log 02: Baselines, Fusion, COVID Task and Interpretability

Period: November 2026
Authors: Hengyu Hu, Mira Fan

This log continues `01_data_pipeline_and_ast_baseline.md`. It covers the remaining audio baselines, the cross-modal model, the auxiliary COVID-19 task, the unified results tables, paired tests, and the interpretability analysis.

---

## 1. Summary

| Item | Outcome |
| --- | --- |
| Audio baselines | AST head is the strongest by macro-F1; ResNet-50 is the weakest |
| Cross-modal model, 4-class task | No gain from clinical fields; clinical-only models are near chance |
| Diagnosis of why | Clinical fields barely predict the expert label (clinical-only AUROC ≈ 0.53) |
| Auxiliary COVID-19 task | Added because clinical fields are informative there |
| Cross-modal model, COVID task | Best AUROC and AP; clearly better than early fusion, small but consistent gains over clinical-only and late fusion |
| Modality dropout | Essential on the COVID task (macro-F1 with all clinical fields hidden: 0.157 without dropout vs. 0.510 with it) |
| Interpretability | Model relies on audio for 4-class and on clinical fields for COVID; Grad-CAM passes deletion tests; attention does not match field importance |

---

## 2. New code

| File | Purpose |
| --- | --- |
| `scripts/make_spectrograms.py` | AST-style log-Mel spectrograms for ResNet-50 (`data/processed/spectrograms.npy`, `[N, 1024, 128]`) |
| `scripts/build_dataset_covid.py` | Builds the COVID-19 vs. healthy dataset (`data/processed/covid/dataset.csv`) |
| `scripts/paths.py` | Added `task_paths(task)`; `"main"` keeps the original locations, other tasks use `data/processed/<task>/` |
| `scripts/preprocess_audio.py`, `scripts/extract_features.py`, `scripts/feature_fingerprint.py` | Added `--task` (default `main`, unchanged behavior) |
| `src/models/audio_baselines.py` | `ASTHead` and `ResNetBaseline` (ImageNet ResNet-50) |
| `src/train_resnet.py` | ResNet-50 baseline, resumable, saves per-fold predictions |
| `src/data/dataset.py` | `load_multimodal(scheme, task)`: dataset rows, AST tokens, valid steps, pooled features, labels |
| `src/losses.py` | `FocalLoss`, `SupConLoss` |
| `src/models/cross_modal.py` | Cross-modal model and `SimpleClinicalEncoder` (placeholder with the same interface as the FT-Transformer encoder) |
| `src/train.py` | Cross-modal training: 5-fold CV, modality dropout, test-time masking, subset metrics, resumable |
| `src/eval/summarize_results.py` | Builds results tables from all result files |
| `src/eval/paired_test.py` | Wilcoxon signed-rank test over matching (seed, fold) pairs |
| `src/interpret.py` | Field attention, field deletion, Grad-CAM, audio deletion test |
| `src/plot_gradcam.py` | Grad-CAM curves on spectrograms (4-class task) |

Scripts in `scripts/` run as `python scripts/<name>.py`; modules in `src/` run as `python -m src.<name>` from the repository root.

---

## 3. Audio baselines

### 3.1 ResNet-50

- ImageNet-pretrained ResNet-50, fine-tuned end to end on the same 128-bin log-Mel spectrograms as AST.
- Time axis averaged from 1,024 to 512 frames (20 ms each) to halve the cost; single channel repeated to 3 channels.
- SpecAugment (two frequency masks up to 16 bins, two time masks up to 0.4 s), AdamW lr 1e-4, batch 16, up to 20 epochs, patience 5, class-weighted cross-entropy.
- Same folds, validation split and metrics as the AST head. About 47 s per epoch on Apple MPS.
- Run only on the 4-class task. On the COVID task it would take about 8–17 hours on a MacBook Air, and audio carries little signal there, so it was skipped.

### 3.2 Finding

Fine-tuning an ImageNet CNN on about 1,800 training clips is worse than using frozen AudioSet-pretrained AST features. Audio-domain pretraining matters more than model capacity here.

---

## 4. Cross-modal model

### 4.1 Architecture

- **Audio:** AST tokens `[101, 768]` → LayerNorm → linear projection to 128-d → learned time position embedding. Padded steps (after `valid_steps`) are masked.
- **Clinical:** each of the four fields becomes one token (`[4, 128]`). Missing fields are replaced by a learnable missing token per field. Current encoder: `SimpleClinicalEncoder`; the FT-Transformer encoder (`--clinical_encoder ft`) has the same interface.
- **Fusion:** one bidirectional cross-attention block. Audio steps attend to clinical tokens; clinical tokens attend to real audio steps. Each direction has a residual connection and a feed-forward layer.
- **Head:** masked mean over audio steps and mean over clinical tokens, concatenated, LayerNorm, MLP classifier. A separate projection head feeds the SupCon loss.

### 4.2 Training

| Item | Setting |
| --- | --- |
| Loss | Focal loss (γ = 2, class weights) + 0.1 × supervised contrastive loss (temperature 0.1) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-2, batch 64, gradient clipping 1.0 |
| Schedule | Up to 100 epochs, patience 15, best epoch by validation macro-F1 |
| Modality dropout | Each clinical field hidden with probability 0.3; all clinical fields hidden for 10% of samples |
| Device | CPU (about 1–2 s per epoch on 4-class, about 8 s on COVID) |

### 4.3 Evaluation built into `train.py`

- Every test fold is evaluated with 0, 10, 20, 30, 50 and 100% of observed clinical fields hidden (fixed random seed per seed, fold and rate).
- Metrics are also computed on the real-missing subset (no clinical info) and the observed subset.
- Each fold's JSON stores the metrics at every mask rate (`metrics_by_mask_rate`) and the test probabilities at every rate (`test_prob_by_mask_rate`).
- **Audio-only runs** (`--drop_all_clinical 1.0 --modality_dropout 0`) never see clinical values in training, so only the 100% mask result is valid. `train.py` now uses mask rate 1.0 as the main result for these runs and records it in `main_mask_rate`. The two audio-only runs are being rerun with this logic; their numbers should not change because training is deterministic on CPU.

---

## 5. Why fusion did not help on the 4-class task

1. **Masking curve was flat.** Macro-F1 went from 0.371 (no masking) to 0.367 (all clinical fields hidden). This does not show robustness; it shows the model barely used the clinical fields.
2. **Clinical fields barely differ across classes.**

| Field | healthy | lower | obstructive | other_infection |
| --- | --- | --- | --- | --- |
| Respiratory condition = yes | 25.7% | 29.2% | 32.1% | 23.9% |
| Fever/muscle pain = yes | 17.5% | 22.5% | 23.3% | 18.8% |
| Median age | 30 | 35 | 36 | 33 |

3. **Clinical-only models are near chance.** A quick logistic regression gave macro-F1 0.221 and AUROC 0.534; XGBoost, TabPFN and TabM gave AUROC 0.529–0.534.

Likely reasons: the experts probably labeled by listening only, so the label reflects an audio impression; and the clinical fields are self-reported yes/no answers.

---

## 6. Auxiliary task: COVID-19 vs. healthy

### 6.1 Design

| Item | Setting |
| --- | --- |
| Samples | Recordings with self-reported status `healthy` or `COVID-19` and `cough_detected >= 0.8` |
| Label | Self-reported status. `symptomatic` is excluded because it is defined by symptoms that overlap with the clinical inputs |
| Inputs | Audio + the same four clinical fields (`status` is the label, never an input) |
| Folds | 5 stratified folds, seed 42 |
| Main metrics | AUROC and AP for the COVID class (threshold-free; classes are very imbalanced) |

### 6.2 Dataset

| Item | Value |
| --- | --- |
| Samples | 10,852 (healthy 10,132, COVID-19 720; about 14:1) |
| Per fold | 144 COVID, 2,026–2,027 healthy |
| Missing clinical info | Age missing in 5.4%; no recording lacks all clinical fields, so there is no real-missing subset |
| Overlap with 4-class dataset | 1,168 recordings (tasks are evaluated separately) |
| Audio | 1.08–19.74 s (median 9.72 s); 23 clips longer than 10.24 s were cut |
| `dataset.csv` MD5 | `7f098acea04fcf705fb30a0260ee04b6` |

| Field | COVID-19 | Healthy |
| --- | --- | --- |
| Fever/muscle pain = yes | 27.8% | 6.9% |
| Respiratory condition = yes | 34.0% | 12.2% |

**Limitation:** the label and the clinical fields come from the same user questionnaire, so part of their association may reflect reporting habits rather than medical facts.

---

## 7. Results

All numbers: mean over the 5 folds per seed, then mean ± std over seeds 0, 1, 2. Generated with `python -m src.eval.summarize_results`. Audio-only cross-modal rows use the 100% mask result.

### 7.1 4-class task

| Model | Input | Macro-F1 | Macro AUROC | Balanced acc | Macro AP |
| --- | --- | --- | --- | --- | --- |
| Dummy | – | 0.165 ± 0.000 | 0.500 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 |
| XGBoost | Clinical | 0.209 ± 0.006 | 0.530 ± 0.001 | 0.258 ± 0.008 | 0.266 ± 0.001 |
| TabPFN | Clinical | 0.203 ± 0.013 | 0.534 ± 0.005 | 0.254 ± 0.004 | 0.269 ± 0.004 |
| TabM | Clinical | 0.242 ± 0.002 | 0.529 ± 0.004 | 0.282 ± 0.002 | 0.273 ± 0.001 |
| ResNet-50 | Audio (spectrogram) | 0.339 ± 0.007 | 0.639 ± 0.006 | 0.371 ± 0.012 | 0.361 ± 0.003 |
| AST head | Audio (pooled) | **0.376 ± 0.009** | 0.662 ± 0.004 | 0.393 ± 0.007 | 0.380 ± 0.003 |
| Cross-modal, audio only | Audio (tokens) | 0.356 ± 0.011 | **0.677 ± 0.008** | 0.392 ± 0.010 | **0.393 ± 0.008** |
| Early fusion | Audio + clinical | 0.373 ± 0.012 | 0.667 ± 0.006 | 0.393 ± 0.015 | 0.383 ± 0.006 |
| Late fusion | Audio + clinical | 0.375 ± 0.007 | 0.657 ± 0.006 | 0.391 ± 0.005 | 0.378 ± 0.003 |
| Cross-modal | Audio + clinical | 0.371 ± 0.015 | **0.677 ± 0.012** | **0.405 ± 0.016** | 0.389 ± 0.011 |

Per-class recall (mean over 15 runs):

| Model | healthy | lower | obstructive | other_infection |
| --- | --- | --- | --- | --- |
| AST head | 0.541 | 0.341 | 0.210 | 0.481 |
| Cross-modal, audio only (mask 1.0) | 0.540 | **0.489** | 0.193 | 0.347 |
| Cross-modal (mask 0.0) | **0.620** | 0.423 | 0.200 | 0.375 |
| Cross-modal (mask 1.0) | 0.559 | 0.467 | 0.199 | 0.370 |

**Findings (4-class):**

1. Clinical-only models are near chance, so all fusion methods perform like audio-only models; differences are within noise.
2. Models using time-step tokens have the highest AUROC (0.677 vs. 0.657–0.667 for pooled-feature models). Tokens recover lower respiratory infection much better (recall 0.489 vs. 0.341), consistent with the wet-cough detail being lost when pooling the whole clip.
3. Clinical fields mainly raise healthy recall (0.559 → 0.620 with vs. without clinical input), but overall macro-F1 barely changes.
4. The hypothesis that clinical fields would help obstructive disease most was not supported (recall about 0.20 in all models).

### 7.2 COVID task

| Model | Input | Macro-F1 | Macro AUROC | Balanced acc | AP (COVID) |
| --- | --- | --- | --- | --- | --- |
| Dummy | – | 0.483 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.066 ± 0.000 |
| AST head | Audio (pooled) | 0.524 ± 0.003 | 0.577 ± 0.007 | 0.529 ± 0.001 | 0.094 ± 0.003 |
| Cross-modal, audio only | Audio (tokens) | 0.527 ± 0.009 | 0.599 ± 0.026 | 0.534 ± 0.008 | 0.102 ± 0.008 |
| XGBoost | Clinical | 0.546 ± 0.003 | 0.688 ± 0.004 | 0.659 ± 0.004 | 0.186 ± 0.001 |
| TabPFN | Clinical | 0.551 ± 0.000 | 0.696 ± 0.001 | 0.659 ± 0.001 | 0.191 ± 0.001 |
| TabM | Clinical | 0.551 ± 0.001 | 0.699 ± 0.001 | 0.657 ± 0.004 | 0.193 ± 0.003 |
| Early fusion | Audio + clinical | 0.564 ± 0.005 | 0.641 ± 0.005 | 0.569 ± 0.006 | 0.138 ± 0.003 |
| Late fusion | Audio + clinical | 0.585 ± 0.006 | 0.702 ± 0.001 | 0.616 ± 0.005 | 0.186 ± 0.008 |
| Cross-modal | Audio + clinical | **0.589 ± 0.001** | **0.711 ± 0.007** | 0.609 ± 0.006 | **0.198 ± 0.006** |

ResNet-50 was not run on this task (Section 3.1).

**Findings (COVID):**

1. Clinical fields carry most of the signal (clinical-only AUROC about 0.70 vs. audio-only 0.58–0.60). This matches Coppock et al. (2024), who found audio-only COVID-19 classifiers add little over symptoms.
2. Within the same architecture, adding clinical fields doubles AP (0.102 → 0.198) and raises AUROC from 0.599 to 0.711.
3. Early fusion is worse than clinical-only (AUROC 0.641): concatenating a 768-d audio vector with a few clinical features lets audio dominate. Per-field tokens with cross-attention avoid this.
4. Tabular models have higher balanced accuracy (about 0.66) but lower macro-F1, because they predict COVID more often (more true positives and more false alarms). Compare models on threshold-free AUROC and AP.

### 7.3 Masking curves (cross-modal model, macro-F1)

| Mask rate | 0% | 10% | 20% | 30% | 50% | 100% |
| --- | --- | --- | --- | --- | --- | --- |
| 4-class | 0.371 | 0.369 | 0.371 | 0.372 | 0.367 | 0.367 |
| COVID | 0.589 | 0.585 | 0.584 | 0.585 | 0.566 | 0.510 |

On the COVID task, performance is almost unchanged up to 30% masking and falls toward the audio-only level when everything is hidden. With all fields hidden, the model keeps its ranking ability (AUROC 0.610, AP 0.104, close to the audio-only model's 0.599 and 0.102); only macro-F1 drops, because its decision threshold was calibrated with clinical input.

**Modality dropout (from Mira's robustness runs):** on the COVID task, with every clinical field hidden, macro-F1 is **0.157 without dropout** (far below the dummy baseline, 0.483) versus about **0.51 with the default dropout**. Without dropout, the model depends entirely on clinical input and fails when it is missing. Full curves for dropout 0, 0.1, 0.3 and 0.5 are in `results/covid_cm_*`. The 4-class dropout runs are pending.

---

## 8. Paired tests (COVID task)

Wilcoxon signed-rank test over 15 matching (seed, fold) pairs (`python -m src.eval.paired_test`).

| Comparison | Metric | Mean difference | Cross-modal better | p |
| --- | --- | --- | --- | --- |
| vs. early fusion | AUROC | +0.070 | 15/15 | 0.0001 |
| vs. TabM | AUROC | +0.012 | 11/15 | 0.026 |
| vs. TabM | AP (COVID) | +0.006 | 9/15 | 0.277 |
| vs. late fusion | AUROC | +0.010 | 10/15 | 0.073 |
| vs. late fusion | AP (COVID) | +0.012 | 13/15 | 0.035 |

**Interpretation:** five tests were run; with a Bonferroni threshold of 0.01, only the comparison with early fusion remains significant. The same fold is reused across seeds, so the 15 pairs are not fully independent and p-values are optimistic. Safe conclusion: the cross-modal model clearly beats early fusion and shows small but consistent gains (AUROC +0.010–0.012, AP +0.006–0.012) over clinical-only and late fusion.

---

## 9. Interpretability (`src/interpret.py`, seed 0)

For each fold, a model is retrained on the other folds with the `train.py` recipe and analyzed on the held-out fold, so every recording is explained by a model that did not train on it.

Methods:

- **Field attention:** audio-to-clinical attention from the last cross-modal block, averaged over real audio steps.
- **Field deletion:** hide one clinical field (or all) via the missing token and measure the drop in AUROC and macro-F1.
- **Grad-CAM over time:** at the audio tokens output by the last cross-modal block; one value per 0.1 s step, normalized to 0–1, padding set to 0.
- **Audio deletion test:** replace the top 20% of Grad-CAM steps (vs. a random 20%) with the mean training token and measure the drop in true-class probability.

### 9.1 Clinical fields

| Field | COVID attention | COVID AUROC drop | 4-class attention | 4-class AUROC drop |
| --- | --- | --- | --- | --- |
| Age | **0.307** | 0.003 ± 0.004 | 0.253 | 0.002 ± 0.003 |
| Gender | 0.155 | 0.007 ± 0.001 | 0.250 | 0.001 ± 0.001 |
| Respiratory condition | 0.244 | **0.020 ± 0.009** | 0.275 | −0.001 ± 0.003 |
| Fever/muscle pain | 0.295 | **0.023 ± 0.019** | 0.222 | 0.000 ± 0.002 |
| All fields | – | **0.104 ± 0.023** | – | 0.002 ± 0.005 |

**Findings:**

1. **COVID:** fever and respiratory condition are the most important fields, matching their 3–4 times higher prevalence among COVID-positive users. Hiding all fields costs about twice the sum of single-field drops, so the fields partly compensate for each other (consistent with modality dropout training).
2. **Attention is not a reliable explanation:** on COVID, age gets the most attention but has the smallest deletion effect.
3. **4-class:** hiding any field changes nothing measurable, and attention is close to uniform (≈ 0.25), confirming the model ignores clinical input on this task.

### 9.2 Audio

| Task | Drop, top 20% Grad-CAM steps | Drop, random 20% | Ratio | Recordings where top > random |
| --- | --- | --- | --- | --- |
| 4-class | **0.033** | 0.002 | about 20× | **84.8%** |
| COVID | 0.011 | 0.003 | about 4× | 74.8% |

Grad-CAM identifies time steps the model actually relies on in both tasks. The effect is much larger on the 4-class task, where audio is the main signal.

### 9.3 Does Grad-CAM focus on coughs?

The loudest 30% of steps in each recording (by mean log-Mel energy) were treated as cough segments. Without preference, they would receive 30% of the importance.

| Class (4-class) | Share of Grad-CAM on loudest 30% |
| --- | --- |
| lower | **0.520** |
| healthy | 0.460 |
| other_infection | 0.434 |
| obstructive | 0.431 |
| **All** | **0.459** (above 0.30 in 71.2% of recordings) |

**Findings:**

1. Overall, Grad-CAM prefers cough segments (1.5× the no-preference level).
2. The preference is strongest for lower respiratory infection, consistent with the wet-cough pattern.
3. More than half of the importance still falls outside the loudest steps. This may be breathing between coughs (clinically meaningful) or background/recording conditions (a possible shortcut); the analysis cannot tell them apart.
4. Limitations: energy is a rough proxy for cough presence, and AST tokens mix information across the clip through self-attention, so time localization is approximate.
5. Selected examples (`results/interpret/figures/gradcam_examples.png`, highest true-class probability per class) look mixed: some peaks align with coughs, others with silence or gaps. These examples are not representative; the energy analysis above covers all recordings. A visual impression that `other_infection` focused below chance was wrong (actual share 0.434).

---

## 10. Decisions and rules

- **Aggregation:** always mean over folds per seed, then mean ± std over seeds. Pooling out-of-fold predictions across folds gives different (lower) AUROC and must not be mixed into the same table. Use `summarize_results.py` for every table.
- **COVID metrics:** compare models mainly on AUROC and AP (COVID); threshold-based metrics depend on how often a model predicts COVID.
- **Audio-only runs:** only the 100% mask result is valid.
- **Paired tests:** report wins out of 15 and p-values, note the multiple comparisons and the non-independence of folds across seeds.
- **Encoder choice:** choose between the simple and FT-Transformer encoders by mean validation macro-F1 (`best_val_macro_f1`), not by test results; report both.
- **ResNet-50:** 4-class task only.
- **Silence-trimming control experiment:** not run due to time; mention as future work.

---

## 11. Open items

| Item | Owner | Status |
| --- | --- | --- |
| Rerun `cm_audio_only` and `covid_cm_audio_only` with the updated `train.py` | Hengyu | Running |
| 4-class dropout runs: `cm_no_dropout`, `cm_dropout0.1`, `cm_dropout0.5` | Mira | Pending |
| FT-Transformer runs: `cross_modal_ft`, `covid_cross_modal_ft` | Mira | Pending |
| Choose the encoder by validation score; if FT, rerun `src.interpret` with `--clinical_encoder ft` | Both | After FT runs |
| Update the modality-dropout note in `results/summary.md` (task-specific wording) | Mira | Pending |
| Figures: robustness curves, ROC curves, confusion matrices | Mira | In progress |
| Paper (due Nov 30): method, setup, interpretability (Hengyu); introduction, related work, data, robustness (Mira); results and discussion (both) | Both | Pending |