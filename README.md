# Robust Multimodal Respiratory Disease Classification with Audio and Clinical Metadata

ELEC 576 / COMP 576 course project (Fall 2026) by Hengyu Hu and Mira Fan.

We classify respiratory conditions from a cough recording plus a few self-reported clinical fields. The model fuses a frozen Audio Spectrogram Transformer (AST) with an FT-Transformer through cross-modal attention, and is trained to stay robust when clinical fields are missing.

---

## 1. Setup

### 1.1 Tools

- GitHub Desktop, VS Code (with the Python extension), Python 3.10+
- Windows only: 7-Zip (the built-in extractor may fail on this archive)

### 1.2 Get the code

Clone this repository with GitHub Desktop (File → Clone repository), then open it in VS Code.

### 1.3 Download the dataset

Download `public_dataset_v3.zip` from COUGHVID v3: https://zenodo.org/records/7024894

Check that the MD5 matches the value shown on the Zenodo page:

- macOS: `md5 public_dataset_v3.zip`
- Windows (PowerShell): `Get-FileHash .\public_dataset_v3.zip -Algorithm MD5`

### 1.4 Unzip into the repository

The data must end up at exactly this location:

```
data/raw/coughvid_20211012/
├── metadata_compiled.csv
├── <uuid>.json            (34,434 files)
└── <uuid>.webm/.ogg/.wav  (34,434 files)
```

- macOS: do not double-click the zip (Archive Utility and `unzip` fail on this file). From the repository root, run:
  ```bash
  mkdir -p data/raw
  ditto -x -k ~/Downloads/public_dataset_v3.zip data/raw
  ```
- Windows: right-click the zip → 7-Zip → Extract files..., and set the target to `data\raw` inside the repository. Remove any extra folder name that 7-Zip appends.

`data/` is listed in `.gitignore`, so the dataset is never uploaded to GitHub.

### 1.5 Python environment

macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

In VS Code, run "Python: Select Interpreter" and choose the interpreter inside `.venv`.

### 1.6 Verify and build the dataset

Run these from the repository root, with the virtual environment active:

```bash
python scripts/check_data.py       # should print "Data check passed."
python scripts/build_dataset.py    # creates data/processed/dataset.csv
```

`build_dataset.py` is deterministic (seed 42), so both team members get an identical `dataset.csv`. Compare the MD5 of the output to confirm:

- macOS: `md5 data/processed/dataset.csv`
- Windows: `Get-FileHash data\processed\dataset.csv -Algorithm MD5`

---

## 2. Scripts

| Script | Purpose |
| --- | --- |
| `scripts/paths.py` | All project paths and audio formats. Import paths from here; never hard-code paths. |
| `scripts/check_data.py` | Checks that the raw data is complete and in the right place. |
| `scripts/explore_coughvid.py` | Prints dataset statistics (labels, quality, missing rates). |
| `scripts/analyze_labels.py` | Compares label schemes: expert agreement (chance-corrected) and links between diagnosis and acoustic labels. |
| `scripts/build_dataset.py` | Builds `data/processed/dataset.csv`: filtering, labels, cleaned clinical fields, cross-validation folds. |

---

## 3. Data

### 3.1 Source

COUGHVID v3 (Orlandic et al., 2021) contains 34,434 crowdsourced cough recordings. Clinical fields are **self-reported** through a web questionnaire; they are not electronic health records. A subset of 2,841 recordings received a diagnosis from one or more of four physicians, who labeled the recordings by listening to them.

### 3.2 How `dataset.csv` is built

1. Keep recordings with at least one expert diagnosis (2,841).
2. Drop recordings that at least half of their experts rated `poor` or `no_cough` (2,563 left).
3. For each label scheme, take the majority vote among the experts. A tie gives an empty label.
4. Drop recordings tied under the main scheme (4-class) (2,536 left).
5. Clean the clinical fields. **Missing values are kept as empty on purpose**; the model handles them with a learnable missing token.
6. Assign 5 stratified cross-validation folds based on the 4-class label (seed 42).

The self-reported `status` field (healthy / symptomatic / COVID-19) is **excluded from the inputs**. It is close to the target and would leak label information.

### 3.3 Columns of `dataset.csv`

Each row is one cough recording.

| Column | Type | Values | Meaning |
| --- | --- | --- | --- |
| `uuid` | string | e.g. `00039425-7f3a-...` | Unique recording ID from COUGHVID. Use it to name cached feature files. |
| `audio_file` | string | `<uuid>.webm`, `.ogg` or `.wav` | Audio file name inside `data/raw/coughvid_20211012/`. |
| `fold` | int | 0–4 | Cross-validation fold. In fold k, rows with `fold == k` are the test set and the rest are used for training. Stratified on `label_4class`. |
| `label_5class` | string | `healthy`, `upper`, `lower`, `covid`, `obstructive`, or empty | Expert diagnosis, 5 classes. Empty means the experts tied. |
| `label_4class` | string | `healthy`, `lower`, `other_infection`, `obstructive` | **Main task label.** Never empty. |
| `label_3class` | string | `healthy`, `infection`, `obstructive`, or empty | 3-class label. Empty means a tie. |
| `label_binary` | string | `healthy`, `abnormal`, or empty | Binary label. Empty means a tie. |
| `age` | float | 1–97, or empty | Self-reported age in years. |
| `gender` | string | `male`, `female`, `other`, or empty | Self-reported gender. |
| `respiratory_condition` | float | 1 = yes, 0 = no, or empty | Self-reported history of a respiratory condition (a yes/no question, no specific disease). |
| `fever_muscle_pain` | float | 1 = yes, 0 = no, or empty | Self-reported fever or muscle pain (yes/no, no temperature value). |
| `has_clinical` | bool | `True` / `False` | `True` if at least one of the four clinical fields is present. Rows with `False` (274) form the **real-missing test subset**. |
| `cough_detected` | float | 0–1 | COUGHVID's automatic cough-detection score. Kept for reference, not used as a model input. |
| `n_experts` | int | 1–4 | Number of physicians who labeled this recording. |

When training on `label_5class`, `label_3class` or `label_binary`, skip the rows where that label is empty.

### 3.4 Label schemes

| Original expert diagnosis | 5-class | 4-class (main) | 3-class | Binary |
| --- | --- | --- | --- | --- |
| `healthy_cough` | healthy | healthy | healthy | healthy |
| `upper_infection` | upper | other_infection | infection | abnormal |
| `lower_infection` | lower | lower | infection | abnormal |
| `COVID-19` | covid | other_infection | infection | abnormal |
| `obstructive_disease` | obstructive | obstructive | obstructive | abnormal |

**Why 4-class is the main task:**

- Expert agreement on the 5-class diagnosis is close to chance (chance-corrected agreement about 0.07, from 130 recordings labeled by several experts). The 4-class scheme nearly doubles it (about 0.13).
- The 4 classes match clear acoustic patterns in the experts' own labels: 54% of `lower_infection` coughs are wet (other classes 5–17%), and 39% of `obstructive_disease` coughs have wheezing (other classes at most 8%). Upper infection and COVID-19 are both mostly dry coughs (77% and 87%), so merging them is natural.
- It keeps a clinically useful split between lower respiratory infection, other infections and obstructive disease.

The 5-class and 3-class schemes are reported as additional experiments.

### 3.5 Dataset statistics (4-class)

| Class | Samples |
| --- | --- |
| other_infection | 1,248 |
| lower | 568 |
| healthy | 547 |
| obstructive | 173 |
| **Total** | **2,536** |

Each fold has about 507 samples with the same class proportions. 274 recordings have no clinical information at all.

---

## 4. Team workflow

### 4.1 File ownership

Each file has one owner. Others may read and import it, but ask the owner before changing it.

| Area | Owner | Files |
| --- | --- | --- |
| Data preparation | Hengyu | `scripts/*` (done) |
| Audio preprocessing and AST features | Hengyu | `scripts/preprocess_audio.py`, `scripts/extract_features.py` |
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
| Cached audio features | `data/processed/features/<uuid>.npy`, shape `[time_steps, 768]`, shared by Hengyu through a cloud drive |
| Clinical encoding | `encode_clinical(df)` returns a numeric matrix and a missing mask (1 = missing) |
| Clinical encoder | `ClinicalEncoder` returns tokens of shape `[batch, 4, d]`, one token per field |
| Metrics | `compute_metrics(y_true, y_prob, class_names)` returns a dict with `macro_f1`, `macro_auroc` and per-class recall |
| Results | `results/<experiment>_fold<k>.json`, including a `"device"` field (`cuda` / `mps` / `cpu`) |

### 4.3 Timeline

| Due | Hengyu | Mira |
| --- | --- | --- |
| Nov 4 | Build dataset (done) | Reproduce `dataset.csv`, compare MD5 |
| Nov 9 | Audio preprocessing and AST feature extraction | `clinical.py`, `metrics.py` |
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
5. When you add a library, add it to `requirements.txt` in the same commit.
6. Results in the same table should come from the same type of device. Use seeds 0, 1 and 2, and report mean ± standard deviation.
7. Always use the `fold` column in `dataset.csv`; never create your own split.

---

## 5. References

- Orlandic, L., Teijeiro, T., & Atienza, D. (2021). The COUGHVID crowdsourcing dataset, a corpus for the study of large-scale cough analysis algorithms. *Scientific Data*, 8, 156.
- Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio Spectrogram Transformer. *Interspeech 2021*.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *NeurIPS 2021*.