# Robust Multimodal Respiratory Disease Classification with Audio and Clinical Metadata

ELEC 576 / COMP 576 course project (Fall 2026) by Hengyu Hu and Mira Fan.

We classify respiratory conditions from a cough recording plus a few self-reported clinical fields. The model fuses a frozen Audio Spectrogram Transformer (AST) with an FT-Transformer through cross-modal attention, and is trained to stay robust when clinical fields are missing.

---

## 1. Setup

### 1.1 Tools

- GitHub Desktop, VS Code (with the Python extension), Python 3.9+
- Windows only: 7-Zip (the built-in extractor may fail on the dataset archive)

ffmpeg does **not** need to be installed separately. It comes with the `imageio-ffmpeg` Python package in `requirements.txt`.

### 1.2 Get the code

Clone this repository with GitHub Desktop (File → Clone repository), then open it in VS Code.

### 1.3 Download the dataset

Download `public_dataset_v3.zip` from COUGHVID v3: https://zenodo.org/records/7024894

Check that the MD5 matches the value shown on the Zenodo page:

- macOS: `md5 public_dataset_v3.zip`
- Windows (PowerShell): `Get-FileHash .\public_dataset_v3.zip -Algorithm MD5`

### 1.4 Unzip into the repository

The raw data must end up at exactly `data/raw/coughvid_20211012/`.

- macOS: do not double-click the zip (Archive Utility and `unzip` fail on this file). From the repository root, run:
  ```bash
  mkdir -p data/raw
  ditto -x -k ~/Downloads/public_dataset_v3.zip data/raw
  ```
- Windows: right-click the zip → 7-Zip → Extract files..., and set the target to `data\raw` inside the repository. Remove any extra folder name that 7-Zip appends.

`data/` is listed in `.gitignore`, so no data is ever uploaded to GitHub.

### 1.5 Python environment

macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

In VS Code, run "Python: Select Interpreter" and choose the interpreter inside `.venv`. Always install packages with `python -m pip` so they go into the active environment. Library versions are pinned in `requirements.txt` so that both team members get identical results.

---

## 2. Pipeline

Run these in order from the repository root, with the virtual environment active. Every step is deterministic, so both team members produce the same files locally and nothing needs to be shared.

```bash
python scripts/check_data.py            # 1. verify the raw data
python scripts/build_dataset.py         # 2. labels, clinical fields, folds -> dataset.csv
python scripts/preprocess_audio.py      # 3. decode audio -> 16 kHz mono WAV (about 1 min)
export PYTORCH_ENABLE_MPS_FALLBACK=1    #    (macOS only; Windows: $env:PYTORCH_ENABLE_MPS_FALLBACK=1)
python scripts/extract_features.py      # 4. frozen AST -> cached features (about 6 min on Apple M chips)
python scripts/feature_fingerprint.py   # 5. print a summary to compare across machines
```

Steps 3 and 4 accept `--limit N` to process only the first N recordings, which is useful for a quick test.

### 2.1 Scripts

| Script | Purpose |
| --- | --- |
| `scripts/paths.py` | All project paths and audio formats. Import paths from here; never hard-code them. |
| `scripts/check_data.py` | Checks that the raw data is complete and in the right place. Should print `Data check passed.` |
| `scripts/explore_coughvid.py` | Prints dataset statistics (labels, quality ratings, missing rates). For exploration only. |
| `scripts/analyze_labels.py` | Compares label schemes: expert agreement (chance-corrected) and links between diagnosis and acoustic labels. For exploration only. |
| `scripts/build_dataset.py` | Builds `data/processed/dataset.csv` (Section 3.3). |
| `scripts/preprocess_audio.py` | Decodes each recording in `dataset.csv` to 16 kHz mono WAV. Writes `data/processed/audio/` and `audio_index.csv`. |
| `scripts/extract_features.py` | Runs a frozen AST on each clip and caches its features in `data/processed/features/`. |
| `scripts/feature_fingerprint.py` | Prints a short summary of the features, to check that two machines produced the same result. |

### 2.2 Reference fingerprint

The output of `python scripts/feature_fingerprint.py` should match:

```
Clips: 2536
Sum of valid_steps: 208699
Pooled mean: 0.0336
Pooled std: 1.2602
First clip, first 5 pooled values: [ 1.649 -1.226  2.057 -0.11   0.354]
First clip, token mean: 0.0227
```

`Clips` and `Sum of valid_steps` must match exactly. The other values should match to two or three decimal places.

---

## 3. Data

### 3.1 Source

COUGHVID v3 (Orlandic et al., 2021) contains 34,434 crowdsourced cough recordings (29,348 `.webm`, 1,777 `.ogg`, 3,309 `.wav`). Clinical fields are **self-reported** through a web questionnaire; they are not electronic health records. A subset of 2,841 recordings received a diagnosis from one or more of four physicians, who labeled the recordings by listening to them.

### 3.2 Directory layout

```
data/
├── raw/
│   └── coughvid_20211012/           # original COUGHVID v3 files (Section 1.4)
│       ├── metadata_compiled.csv    # metadata for all 34,434 recordings
│       ├── <uuid>.json              # per-recording metadata (same content as the CSV)
│       └── <uuid>.webm/.ogg/.wav    # original audio
└── processed/                       # everything below is created by the pipeline
    ├── dataset.csv                  # the dataset used in all experiments (Section 3.3)
    ├── audio_index.csv              # preprocessing log, one row per clip (Section 3.4)
    ├── audio/
    │   └── <uuid>.wav               # 16 kHz mono clips (Section 3.4)
    └── features/
        ├── tokens/
        │   └── <uuid>.npy           # AST token features per clip (Section 3.5)
        ├── pooled.npy               # AST pooled features for all clips (Section 3.5)
        ├── index.csv                # links each clip to pooled.npy and valid steps (Section 3.5)
        └── info.json                # how the features were made (Section 3.5)
```

All files are linked through the recording `uuid`.

### 3.3 `dataset.csv`

Created by `build_dataset.py`. Each row is one cough recording. This is the single source of truth for which recordings, labels and folds are used.

**How it is built:**

1. Keep recordings with at least one expert diagnosis (2,841).
2. Drop recordings that at least half of their experts rated `poor` or `no_cough` (2,563 left).
3. For each label scheme, take the majority vote among the experts. A tie gives an empty label.
4. Drop recordings tied under the main scheme (4-class) (2,536 left).
5. Clean the clinical fields. **Missing values are kept as empty on purpose**; the model handles them with a learnable missing token.
6. Assign 5 stratified cross-validation folds based on the 4-class label (seed 42).

The self-reported `status` field (healthy / symptomatic / COVID-19) is **excluded**. It is close to the target and would leak label information, and it agrees poorly with the expert diagnoses.

**Columns:**

| Column | Type | Values | Meaning |
| --- | --- | --- | --- |
| `uuid` | string | e.g. `00039425-7f3a-...` | Unique recording ID from COUGHVID. Links to every other file. |
| `audio_file` | string | `<uuid>.webm`, `.ogg` or `.wav` | Original audio file name in `data/raw/coughvid_20211012/`. |
| `fold` | int | 0–4 | Cross-validation fold. In fold k, rows with `fold == k` are the test set and the rest are training data. Stratified on `label_4class`. |
| `label_5class` | string | `healthy`, `upper`, `lower`, `covid`, `obstructive`, or empty | Expert diagnosis, 5 classes. Empty means the experts tied. |
| `label_4class` | string | `healthy`, `lower`, `other_infection`, `obstructive` | **Main task label.** Never empty. |
| `label_3class` | string | `healthy`, `infection`, `obstructive`, or empty | 3-class label. Empty means a tie. |
| `label_binary` | string | `healthy`, `abnormal`, or empty | Binary label. Empty means a tie. |
| `age` | float | 1–97, or empty | Self-reported age in years. |
| `gender` | string | `male`, `female`, `other`, or empty | Self-reported gender. |
| `respiratory_condition` | float | 1 = yes, 0 = no, or empty | Self-reported history of a respiratory condition (a yes/no question, no specific disease). |
| `fever_muscle_pain` | float | 1 = yes, 0 = no, or empty | Self-reported fever or muscle pain (yes/no, no temperature value). |
| `has_clinical` | bool | `True` / `False` | `True` if at least one of the four clinical fields is present. Rows with `False` (274) form the **real-missing test subset**. |
| `cough_detected` | float | 0–1 | COUGHVID's automatic cough-detection score. Kept for reference, not a model input. |
| `n_experts` | int | 1–4 | Number of physicians who labeled this recording. |

When training on `label_5class`, `label_3class` or `label_binary`, skip rows where that label is empty.

**Label schemes:**

| Original expert diagnosis | 5-class | 4-class (main) | 3-class | Binary |
| --- | --- | --- | --- | --- |
| `healthy_cough` | healthy | healthy | healthy | healthy |
| `upper_infection` | upper | other_infection | infection | abnormal |
| `lower_infection` | lower | lower | infection | abnormal |
| `COVID-19` | covid | other_infection | infection | abnormal |
| `obstructive_disease` | obstructive | obstructive | obstructive | abnormal |

**Why 4-class is the main task:**

- Expert agreement on the 5-class diagnosis is close to chance (chance-corrected agreement about 0.07, measured on 130 recordings labeled by several experts). The 4-class scheme nearly doubles it (about 0.13).
- The 4 classes match clear acoustic patterns in the experts' own labels: 54% of `lower_infection` coughs are wet (other classes 5–17%), and 39% of `obstructive_disease` coughs have wheezing (other classes at most 8%). Upper infection and COVID-19 are both mostly dry coughs (77% and 87%), so merging them is natural.
- It keeps a clinically useful split between lower respiratory infection, other infections and obstructive disease.

The 5-class and 3-class schemes are reported as additional experiments.

**Class counts (4-class):**

| Class | Samples |
| --- | --- |
| other_infection | 1,248 |
| lower | 568 |
| healthy | 547 |
| obstructive | 173 |
| **Total** | **2,536** |

Each fold has about 507 samples with the same class proportions.

### 3.4 Processed audio

Created by `preprocess_audio.py`.

**`audio/<uuid>.wav`:** one file per row of `dataset.csv`.

- Decoded with ffmpeg (from `imageio-ffmpeg`), resampled to **16 kHz mono**, saved as 16-bit PCM WAV.
- **Peak-normalized** to 0.95, which reduces loudness differences between recording devices.
- Kept at full length up to **10.24 s**, the native AST input length. Recording lengths range from 1.08 s to 10.08 s (median 9.78 s), so no clip is cut. Shorter clips are padded later by AST.

**`audio_index.csv`:** one row per processed clip.

| Column | Type | Meaning |
| --- | --- | --- |
| `uuid` | string | Recording ID. |
| `orig_seconds` | float | Length of the original recording in seconds, before any cutting. |
| `n_samples` | int | Number of audio samples in the saved WAV (seconds × 16,000). |
| `ok` | bool | `True` if the clip was decoded and saved. `False` means decoding failed or the clip was silent (currently 0 cases). |

### 3.5 AST features

Created by `extract_features.py` with the frozen model `MIT/ast-finetuned-audioset-10-10-0.4593` from Hugging Face.

**How AST tokens are formed:** each clip becomes a 128-bin log-Mel spectrogram of 1,024 frames (10 ms per frame, padded to 10.24 s). AST splits it into overlapping 16 × 16 patches, giving a grid of 12 (frequency) × 101 (time) patches plus 2 special tokens. We drop the 2 special tokens and **average over the 12 frequency patches**, which leaves **one 768-dimensional token per time step**. Consecutive time steps are 0.1 s apart.

**`features/tokens/<uuid>.npy`:** float16 array of shape `[101, 768]`, one per clip. Used as audio tokens in the cross-modal model.

**`features/pooled.npy`:** float16 array of shape `[2536, 768]`. Row i is AST's pooled output (the average of its two special tokens) for the clip in row i of `features/index.csv`. Used by the AST classification head and the early and late fusion baselines.

**`features/index.csv`:**

| Column | Type | Meaning |
| --- | --- | --- |
| `uuid` | string | Recording ID. |
| `row` | int | Row of this clip in `pooled.npy`. |
| `valid_steps` | int | Number of time steps (out of 101) that contain real audio. Later steps cover padding and **should be masked in attention**. Ranges from 10 (1.08 s clip) to 100 (10.08 s clip). |

**`features/info.json`:** records how the features were made: model name, device (`cuda` / `mps` / `cpu`), torch and transformers versions, token shape, number of clips, maximum clip length, and how tokens were pooled.

**Loading example:**

```python
import numpy as np
import pandas as pd
from paths import DATASET_CSV, FEATURES_DIR

data = pd.read_csv(DATASET_CSV)
feat_index = pd.read_csv(FEATURES_DIR / "index.csv")
data = data.merge(feat_index, on="uuid")

pooled = np.load(FEATURES_DIR / "pooled.npy").astype(np.float32)
x_pooled = pooled[data["row"].to_numpy()]                    # [N, 768]

uuid = data["uuid"].iloc[0]
tokens = np.load(FEATURES_DIR / "tokens" / f"{uuid}.npy")    # [101, 768]
valid = data["valid_steps"].iloc[0]                          # mask tokens[valid:]
```

---

## 4. Team workflow

### 4.1 File ownership

Each file has one owner. Others may read and import it, but ask the owner before changing it.

| Area | Owner | Files |
| --- | --- | --- |
| Data pipeline | Hengyu | `scripts/*` (done) |
| Audio baselines (ResNet-50, AST head) | Hengyu | `src/models/audio_baselines.py` |
| Cross-modal model and training | Hengyu | `src/models/cross_modal.py`, `src/train.py`, `src/data/dataset.py` |
| Interpretability | Hengyu | `src/interpret.py` |
| Clinical encoding and FT-Transformer | Mira | `src/data/clinical.py`, `src/models/clinical_encoder.py` |
| Tabular baselines (XGBoost, TabPFN, TabM) | Mira | `baselines/tabular.py` |
| Early and late fusion baselines | Mira | `src/models/fusion_baselines.py` |
| Missing-data robustness experiments | Mira | runs `src/train.py` with command-line options |
| Metrics and plots | Mira | `src/eval/metrics.py`, `src/eval/plots.py` |
| Shared | Both | `scripts/paths.py`, `requirements.txt` (announce changes in the group chat) |

`src/train.py` is maintained by Hengyu and controlled through command-line arguments. Mira runs it but does not edit it; requests for new options go to Hengyu.

### 4.2 Interfaces

| Interface | Agreement |
| --- | --- |
| Dataset | `data/processed/dataset.csv` (Section 3.3) |
| Audio features | `features/tokens/<uuid>.npy`, `features/pooled.npy`, `features/index.csv` (Section 3.5). Each member generates them locally and checks them with `feature_fingerprint.py`. |
| Clinical encoding | `encode_clinical(df)` returns a numeric matrix and a missing mask (1 = missing) |
| Clinical encoder | `ClinicalEncoder` returns tokens of shape `[batch, 4, d]`, one token per field |
| Metrics | `compute_metrics(y_true, y_prob, class_names)` returns a dict with `macro_f1`, `macro_auroc` and per-class recall |
| Results | `results/<experiment>_fold<k>.json`, including a `"device"` field (`cuda` / `mps` / `cpu`) |

### 4.3 Timeline

| Due | Hengyu | Mira |
| --- | --- | --- |
| Nov 4 | Build dataset (done) | Reproduce `dataset.csv` (done) |
| Nov 9 | Audio preprocessing and AST features (done) | Reproduce features (done); `clinical.py`, `metrics.py` |
| Nov 12 | Audio baselines | Tabular baselines |
| Nov 17 | `cross_modal.py` and `train.py` | `clinical_encoder.py`, early and late fusion |
| Nov 21 | Main 5-fold results with the FT-Transformer | Missing-data robustness experiments |
| Nov 24 | Interpretability | Collect results, make figures |
| Nov 30 | Paper: method, setup, interpretability | Paper: introduction, related work, data, robustness |
| Nov 30 | Both: results, discussion, limitations | |

### 4.4 Rules

1. Pull before you start working; commit and push as soon as you finish.
2. Only edit files you own. Ask first before touching someone else's file.
3. Write clear commit messages (e.g. "Add XGBoost and TabPFN baselines").
4. Never commit data, features, checkpoints, `.venv/` or `.DS_Store`.
5. When you add a library, add it with its version to `requirements.txt` in the same commit.
6. If any pipeline step changes, both members rerun it and compare `feature_fingerprint.py` outputs.
7. Results in the same table should come from the same type of device. Use seeds 0, 1 and 2, and report mean ± standard deviation.
8. Always use the `fold` column in `dataset.csv`; never create your own split.

---

## 5. References

- Orlandic, L., Teijeiro, T., & Atienza, D. (2021). The COUGHVID crowdsourcing dataset, a corpus for the study of large-scale cough analysis algorithms. *Scientific Data*, 8, 156.
- Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio Spectrogram Transformer. *Interspeech 2021*.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *NeurIPS 2021*.