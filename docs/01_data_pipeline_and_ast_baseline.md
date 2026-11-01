# Log 01: Data Pipeline and AST Head Baseline

Period: early November 2026
Author: Hengyu Hu (reproduced by Mira Fan)

This log records what we did, why, and what we found, from downloading COUGHVID to the first audio-only baseline. File formats and column definitions are in `README.md`; this document focuses on decisions and findings.

---

## 1. Summary

| Step | Output | Status |
| --- | --- | --- |
| Download and verify COUGHVID v3 | `data/raw/coughvid_20211012/` (34,434 recordings) | Done |
| Explore metadata and labels | Label scheme decision (4-class) | Done |
| Build dataset | `data/processed/dataset.csv` (2,536 recordings, 5 folds) | Done, reproduced by both members |
| Preprocess audio | `data/processed/audio/` (16 kHz mono, up to 10.24 s) | Done |
| Extract AST features | `data/processed/features/` (tokens and pooled) | Done, fingerprint matches on both machines |
| AST head baseline | `results/ast_head/` | Done: macro-F1 0.376 ± 0.009 |

---

## 2. Data acquisition and setup

- **Dataset:** COUGHVID v3 from Zenodo (https://zenodo.org/records/7024894), file `public_dataset_v3.zip`. MD5 checked against the Zenodo page.
- **Unzipping:** macOS Archive Utility fails with "Error 94", and `unzip` fails with a "central directory" error. The archive holds more than 65,535 files, which needs the zip64 format that these tools do not fully support. `ditto -x -k` works.
- **Contents:** 34,434 JSON files and 34,434 audio files (29,348 `.webm`, 1,777 `.ogg`, 3,309 `.wav`), plus `metadata_compiled.csv`.
- **Location:** `data/raw/coughvid_20211012/` on both machines. All code uses paths from `scripts/paths.py`, so the repository can live anywhere.
- **Environment:** Python virtual environment `.venv`, library versions pinned in `requirements.txt`. ffmpeg comes from the `imageio-ffmpeg` package, so no system install is needed.
- **Git:** data, features, `.venv/` and `.DS_Store` are in `.gitignore`. Only code and small result files are committed.

---

## 3. Data exploration (`scripts/explore_coughvid.py`)

| Item | Finding |
| --- | --- |
| Total recordings | 34,434 |
| `cough_detected >= 0.8` | 18,544 |
| Recordings with at least one expert diagnosis | 2,841 (2,711 by one expert, 3 by two, 1 by three, 126 by all four) |
| Expert diagnosis votes | upper infection 883, healthy 746, lower infection 732, COVID-19 649, obstructive disease 214 |
| Expert quality ratings | good 1,867, ok 1,041, poor 281, no_cough 42 |
| Missing clinical fields (expert-labeled set) | age 17.6%; gender, respiratory condition, fever/muscle pain and status 11.8% each (the same 335 users skipped the questionnaire) |
| `status_SSL` (semi-supervised label) | only healthy (8,046) and COVID-19 (285); not useful for our task |

**Key observations:**

1. **Experts rarely agree.** Among the 130 recordings labeled by two or more experts, only 4.6% received the same diagnosis from everyone.
2. **Self-reported status barely matches the expert diagnosis.** For example, 154 users who reported "healthy" were diagnosed with COVID-19 by an expert, and 197 who reported COVID-19 were judged healthy. This supports excluding `status` from the model inputs (it would also leak label information).
3. **Clinical fields are naturally missing for some users.** This gives a real-missing test subset, which is more convincing than random masking alone.
4. **Clinical fields are self-reported, not health records.** `respiratory_condition` and `fever_muscle_pain` are yes/no answers with no disease name or temperature value. We should call them "self-reported clinical metadata", not EHR.

---

## 4. Choosing the label scheme (`scripts/analyze_labels.py`)

Because expert agreement is so low, we compared four ways of grouping the five diagnoses. Agreement was measured on the 130 multi-expert recordings. "Chance-corrected" is a kappa-like score: (observed − chance) / (1 − chance), where chance agreement comes from the pooled vote distribution.

| Scheme | Classes | Pairwise agreement | Chance agreement | Chance-corrected |
| --- | --- | --- | --- | --- |
| 5-class | healthy / upper / lower / COVID-19 / obstructive | 28.5% | 22.8% | 0.073 |
| **4-class** | **healthy / lower / other infection (upper + COVID-19) / obstructive** | **43.7%** | **35.7%** | **0.125** |
| 3-class | healthy / infection / obstructive | 65.1% | 57.9% | 0.170 |
| Binary | healthy / abnormal | 74.0% | 67.9% | 0.190 |

Raw agreement rises sharply as classes are merged, but much of that rise is chance (fewer, larger classes are easier to agree on by luck). After correcting for chance, 5-class agreement is close to random.

**Do diagnoses match acoustic labels?** Each expert also rated cough type and wheezing. Pairing each expert's diagnosis with their own acoustic ratings:

| Diagnosis | Wet cough | Dry cough | Wheezing |
| --- | --- | --- | --- |
| Lower infection | **54.0%** | 28.2% | 2.9% |
| Obstructive disease | 17.4% | 74.6% | **38.8%** |
| Upper infection | 11.3% | 77.2% | 0.2% |
| Healthy | 6.8% | 56.9% | 0.0% |
| COVID-19 | 5.1% | 87.1% | 7.7% |

**Decision: 4-class is the main task.**

- Lower infection stands out acoustically (mostly wet coughs), obstructive disease has frequent wheezing, and upper infection and COVID-19 are both mostly dry, so merging them is natural.
- Chance-corrected agreement nearly doubles compared with 5-class.
- It keeps a clinically useful distinction: lower respiratory infection (often more serious) versus other infections versus obstructive disease (asthma, COPD).
- 5-class and 3-class are kept as additional experiments.

**Caveat for the paper:** diagnosis and cough type come from the same expert, so the match shows that experts' diagnoses are consistent with what they heard, not that the diagnoses are correct. It does show that the labels are learnable from audio.

---

## 5. Building the dataset (`scripts/build_dataset.py`)

1. Keep the 2,841 expert-labeled recordings.
2. Drop 278 recordings that at least half of their experts rated `poor` or `no_cough` (2,563 left). Expert quality ratings are used instead of `cough_detected`, which goes as low as 0.008 even among labeled recordings.
3. For each scheme, take the majority vote; ties give an empty label.
4. Drop recordings tied under the 4-class scheme (2,536 left).
5. Clean clinical fields; keep missing values empty on purpose.
6. Assign 5 stratified folds on the 4-class label (seed 42).

**Why 5-fold cross-validation instead of a fixed test set:** obstructive disease has only 173 samples. A fixed 15% test set would contain about 26 of them, making results very noisy. With 5 folds, every recording is tested once.

**Result:**

| Class (4-class) | Samples | Per fold |
| --- | --- | --- |
| other_infection | 1,248 | 249–250 |
| lower | 568 | 113–114 |
| healthy | 547 | 109–110 |
| obstructive | 173 | 34–35 |
| **Total** | **2,536** | **507–508** |

274 recordings have no clinical information at all (real-missing subset). Both members ran the script and got the same `dataset.csv` (same MD5).

---

## 6. Audio preprocessing (`scripts/preprocess_audio.py`)

- Decode with ffmpeg, resample to 16 kHz mono, peak-normalize to 0.95, save as 16-bit WAV.
- **Clip length changed from 5 s (proposal) to 10.24 s.** The proposal planned 5 s to save GPU memory while fine-tuning AST. Since AST is frozen, memory is no longer an issue. 10.24 s is AST's native input length, so no position-embedding changes are needed. Recording lengths are 1.08–10.08 s (mean 8.35 s, median 9.78 s), so a 5 s cut would have discarded half of most recordings; with 10.24 s, nothing is cut.
- All 2,536 recordings decoded successfully; none was silent. Runtime about 1 minute.

---

## 7. AST feature extraction (`scripts/extract_features.py`)

- **Model:** `MIT/ast-finetuned-audioset-10-10-0.4593` (Hugging Face), frozen.
- **Input:** 128-bin log-Mel spectrogram, 1,024 frames (10 ms each), padded to 10.24 s.
- **Tokens:** AST outputs 2 special tokens plus a 12 (frequency) × 101 (time) patch grid. We drop the special tokens and average over frequency, giving `[101, 768]` per clip, one token per 0.1 s.
- **Pooled:** AST's pooled output (average of the two special tokens), `[768]` per clip.
- **Valid steps:** the number of time steps that hold real audio (10 to 100); later steps cover padding and should be masked.
- **Device:** Apple MPS, about 6 minutes for 2,536 clips.
- **Warnings seen (harmless):** `NotOpenSSLWarning` comes from the macOS system Python 3.9 SSL library. "At least one mel filter has all zero values" comes from AST's standard 128-bin setup, where the lowest Mel bands contain no FFT bins; AST was pretrained with the same setup.
- **Sanity check:** no NaN or infinite values.

**Reproducibility:** instead of sharing files, both members run the pipeline locally with pinned library versions and compare `scripts/feature_fingerprint.py`. Outputs matched:

```
Clips: 2536
Sum of valid_steps: 208699
Pooled mean: 0.0336
Pooled std: 1.2602
First clip, first 5 pooled values: [ 1.649 -1.226  2.057 -0.11   0.354]
First clip, token mean: 0.0227
```

---

## 8. AST head baseline (`src/train_ast_head.py`)

### 8.1 Purpose

Measure how well audio alone can classify the 4 classes. Every fusion model will be compared against this.

### 8.2 Method

| Item | Setting |
| --- | --- |
| Input | AST pooled features (768-d), standardized with training-set mean and std |
| Model | MLP: 768 → 256 → 4, GELU, dropout 0.3 (`src/models/audio_baselines.py`) |
| Loss | Cross-entropy with class weights (rarer classes weigh more) |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, batch size 64 |
| Model selection | 10% of the training folds held out as validation; keep the epoch with the best validation macro-F1; early stopping with patience 20 (max 200 epochs) |
| Evaluation | 5-fold cross-validation × seeds 0, 1, 2 (15 models); mean over folds per seed, then mean ± std over seeds |
| Metrics | `compute_metrics` from `src/eval/metrics.py` (shared with all models) |
| Device | CPU (fast for this small model and fully reproducible) |

Run: `python -m src.train_ast_head`

Outputs in `results/ast_head/`:

- `4class_seed{s}_fold{k}.json`: all metrics, best epoch, configuration and device.
- `4class_seed{s}_oof.csv`: out-of-fold probabilities for every recording (each one predicted by the model that did not train on it). Used for late fusion.

### 8.3 Results

| Metric | AST head | Random guessing |
| --- | --- | --- |
| Macro-F1 | **0.376 ± 0.009** | about 0.22 |
| Macro AUROC | **0.662 ± 0.004** | 0.5 |
| Balanced accuracy | **0.393 ± 0.007** | 0.25 |

Per-class recall (mean ± std over 15 runs):

| Class | Recall |
| --- | --- |
| healthy | 0.541 ± 0.067 |
| other_infection | 0.481 ± 0.099 |
| lower | 0.341 ± 0.056 |
| obstructive | 0.210 ± 0.118 |

### 8.4 Findings

1. **Audio carries diagnostic information.** All metrics are clearly above chance, despite near-random expert agreement on fine-grained labels.
2. **Results are stable.** Standard deviations across seeds are below 0.01.
3. **Normal versus abnormal is easiest.** Healthy has the highest recall.
4. **Lower infection is harder than expected.** Despite its strong link to wet coughs, recall is only 0.34. Possible reasons: AudioSet-trained AST may not be sensitive to wet versus dry coughs, and pooling the whole clip into one vector may wash out cough details. The cross-modal model uses time-step tokens and may recover some of this.
5. **Obstructive disease is hardest and least stable** (recall 0.21 ± 0.12), mainly because it has so few samples.
6. **The model overfits quickly.** Many folds pick their best epoch within the first 10 epochs (some at epoch 0 or 1). The validation set is small (about 200 samples, about 14 obstructive), so epoch selection is noisy.

### 8.5 Hypotheses for the fusion experiments

- Clinical fields should help **obstructive disease** the most: asthma and COPD are chronic, so these users likely answer "yes" to `respiratory_condition`.
- `fever_muscle_pain` may help separate **infections** from the other classes.
- Comparing per-class recall before and after fusion will be more informative than overall macro-F1 alone.

---

## 9. Decisions and rules to remember

- **Main task:** 4-class (`label_4class`). 5-class and 3-class are extra experiments.
- **Splits:** always use the `fold` column in `dataset.csv`.
- **Inputs:** never use the self-reported `status` field.
- **Missing values:** keep them missing; the model handles them with a learnable missing token.
- **Tuning:** choose hyperparameters by validation scores only, never by test-fold results, and give all models the same amount of tuning. Baselines currently use default settings.
- **Reporting:** seeds 0, 1, 2; mean ± std; record the device in every result file; results in one table should come from the same device type.
- **Reproducibility:** if any pipeline step changes, both members rerun it and compare `feature_fingerprint.py`.

---

## 10. Open items and next steps

1. **ResNet-50 baseline** (Hengyu): fine-tune on log-Mel spectrograms. About 1 hour on the RTX 3060 or about 5 hours on a MacBook Air; the machine is still to be decided.
2. **Tabular baselines** (Mira): XGBoost, TabPFN, TabM on the four clinical fields.
3. **Late fusion** (Mira): combine `results/ast_head/*_oof.csv` with clinical-model probabilities.
4. **Results summary:** keep `results/summary.md` updated with one row per model.
5. **To check in the COUGHVID paper:** whether experts saw the questionnaire answers when labeling, or listened to audio only. This affects how much clinical fields can help predict the expert label.
6. **For the paper's data section:** the agreement table (Section 4), the diagnosis–acoustics table, the duration statistics (Section 6), and the reason for switching to 10.24 s clips.