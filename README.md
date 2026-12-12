<h1 align="center">Robust Multimodal Respiratory Disease Classification</h1>

<p align="center">
  <b>Cough audio + self-reported clinical answers, fused with cross-attention and trained to survive missing answers.</b><br>
  ELEC 509 course project, Rice University, Fall 2026 · Hengyu Hu and Mira Fan
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593"><img src="https://img.shields.io/badge/Backbone-AST%20(frozen)-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="AST"></a>
  <a href="https://zenodo.org/records/7024894"><img src="https://img.shields.io/badge/Dataset-COUGHVID%20v3-0A7E8C?style=for-the-badge" alt="COUGHVID v3"></a>
  <a href="https://doi.org/10.5281/zenodo.7024894"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.7024894-1682D4?style=for-the-badge" alt="DOI"></a>
</p>

<p align="center">
  <a href="#highlights"><img src="https://img.shields.io/badge/-Highlights-8957e5?style=for-the-badge" alt="Highlights"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/-Quick%20start-2ea44f?style=for-the-badge" alt="Quick start"></a>
  <a href="#reproduce-the-results"><img src="https://img.shields.io/badge/-Reproduce-f0883e?style=for-the-badge" alt="Reproduce"></a>
  <a href="#results"><img src="https://img.shields.io/badge/-Results-d73a49?style=for-the-badge" alt="Results"></a>
  <a href="#data"><img src="https://img.shields.io/badge/-Data-0366d6?style=for-the-badge" alt="Data"></a>
  <a href="#repository-layout"><img src="https://img.shields.io/badge/-Code%20layout-6a737d?style=for-the-badge" alt="Code layout"></a>
  <a href="#team"><img src="https://img.shields.io/badge/-Team-db61a2?style=for-the-badge" alt="Team"></a>
</p>

---

## Highlights

- **Per-answer tokens.** Each of the four questionnaire answers (age, gender, respiratory condition, fever or muscle pain) is its own token. A missing answer becomes a learned "missing" token instead of a zero.
- **Bidirectional cross-attention** between 101 frozen AST time tokens (one per 0.1 s) and the four answer tokens.
- **Modality dropout.** During training, each answer is hidden with probability 0.3 and all four are hidden for 10% of samples. With every answer hidden at test time, the COVID-19 model keeps macro-F1 at **0.510**; without dropout it collapses to **0.157**, below a class-prior baseline.
- **One shared protocol** for eleven models on two tasks: 5 stratified folds × 3 seeds, the same inner validation split, bootstrap confidence intervals.
- **Tested explanations.** Answer importance is measured by deletion, and Grad-CAM over time is checked with a deletion test against random time steps.
- **Label analysis.** The four physicians label differently enough (Fleiss' κ = 0.18) to cap 4-class performance.

## Method

```mermaid
flowchart LR
    A[Cough audio<br/>16 kHz, up to 10.24 s] --> B[Frozen AST<br/>101 x 768 time tokens]
    B --> C[LayerNorm + Linear 128<br/>+ time embedding]
    Q[4 questionnaire answers] --> D[Per-answer tokens<br/>missing = learned token]
    C --> E{{Bidirectional<br/>cross-attention}}
    D --> E
    E --> F[Pool + concat]
    F --> G[MLP classifier<br/>focal loss]
    F --> H[Projection head<br/>SupCon loss x 0.1]
```

| Component | Setting |
| --- | --- |
| Audio branch | Frozen `MIT/ast-finetuned-audioset-10-10-0.4593`, frequency-averaged tokens, padded steps masked |
| Clinical branch | Simple per-field encoder (main) or FT-Transformer (ablation) |
| Fusion | 1 block, 4 heads, d_model = 128, dropout 0.2 |
| Loss | Focal loss (γ = 2, class weights) + 0.1 × supervised contrastive loss (τ = 0.1) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-2, batch 64, up to 100 epochs, patience 15 |

## Quick start

<details open>
<summary><b>1. Get the code and the data</b></summary>

1. Clone this repository (GitHub Desktop: File → Clone repository) and open it in VS Code.
2. Download `public_dataset_v3.zip` from [Zenodo record 7024894](https://zenodo.org/records/7024894) and check its MD5 against the value on that page:
   - macOS: `md5 public_dataset_v3.zip`
   - Windows (PowerShell): `Get-FileHash .\public_dataset_v3.zip -Algorithm MD5`
3. Unzip so the raw data ends up at exactly `data/raw/coughvid_20211012/`.
   - **macOS:** do not double-click the zip (Archive Utility and `unzip` fail on it). From the repository root:
     ```bash
     mkdir -p data/raw
     ditto -x -k ~/Downloads/public_dataset_v3.zip data/raw
     ```
   - **Windows:** use 7-Zip → Extract files..., target `data\raw`, and remove any extra folder name 7-Zip appends.

> [!IMPORTANT]
> `data/` is in `.gitignore`. Never commit data, features, checkpoints, `.venv/` or `.DS_Store`.

</details>

<details open>
<summary><b>2. Create the Python environment</b></summary>

```bash
# macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

- ffmpeg comes with the `imageio-ffmpeg` package; no separate install is needed.
- If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- In VS Code, run "Python: Select Interpreter" and pick the one inside `.venv`. Always install with `python -m pip`.

</details>

<details open>
<summary><b>3. Build the dataset and the AST features</b></summary>

```bash
python scripts/check_data.py            # verify the raw data -> "Data check passed."
python scripts/build_dataset.py         # labels, clinical fields, folds -> dataset.csv
python scripts/preprocess_audio.py      # decode audio -> 16 kHz mono WAV (about 1 min)
export PYTORCH_ENABLE_MPS_FALLBACK=1    # macOS only; Windows: $env:PYTORCH_ENABLE_MPS_FALLBACK=1
python scripts/extract_features.py      # frozen AST -> cached features (about 6 min on Apple M chips)
python scripts/feature_fingerprint.py   # summary to compare across machines
```

Steps 3 and 4 accept `--limit N` for a quick test. Every step is deterministic, so each team member builds the same files locally.

The fingerprint should match:

```
Clips: 2536
Sum of valid_steps: 208699
Pooled mean: 0.0336
Pooled std: 1.2602
First clip, first 5 pooled values: [ 1.649 -1.226  2.057 -0.11   0.354]
First clip, token mean: 0.0227
```

`Clips` and `Sum of valid_steps` must match exactly; the rest should match to two or three decimals.

</details>

## Reproduce the results

Scripts in `scripts/` run as `python scripts/<name>.py`; modules in `src/` run as `python -m src.<name>`, both from the repository root. Add `--task covid` for the COVID-19 task.

<details>
<summary><b>COVID-19 task data</b></summary>

```bash
python scripts/build_dataset_covid.py
python scripts/preprocess_audio.py --task covid
python scripts/extract_features.py --task covid
python scripts/feature_fingerprint.py --task covid
```

</details>

<details>
<summary><b>Cross-modal model and its variants</b></summary>

```bash
python -m src.train --tag cross_modal                                     # main model (simple encoder)
python -m src.train --clinical_encoder ft --tag cross_modal_ft            # FT-Transformer encoder
python -m src.train --drop_all_clinical 1.0 --tag cm_audio_only           # same model, audio only
python -m src.train --modality_dropout 0 --drop_all_clinical 0 --tag cm_no_dropout
python -m src.train --modality_dropout 0.1 --tag cm_dropout0.1
python -m src.train --modality_dropout 0.5 --tag cm_dropout0.5

python -m src.train --task covid --tag covid_cross_modal                  # COVID-19 task
```

</details>

<details>
<summary><b>Baselines</b></summary>

```bash
python -m src.train_ast_head                                  # AST head (pooled AST + MLP)
python scripts/make_spectrograms.py && python -m src.train_resnet   # ResNet-50 (4-class only)

python -m pip install -r requirements-tabular.txt
python baselines/run_tabular_sweep.py                         # dummy, XGBoost, TabM, TabPFN v2

for s in 0 1 2; do python -m src.models.fusion_baselines --method early --seed $s; done
python -m src.models.fusion_baselines --method late-crossfit --task main
```

TabPFN v2 needs a local checkpoint: pass `--tabpfn-checkpoint <path>`.

</details>

<details>
<summary><b>Tables, statistics, figures and interpretability</b></summary>

```bash
python -m src.eval.summarize_results     # paper tables (per fold -> mean over folds -> mean ± SD over seeds)
python -m src.eval.main_results          # pooled out-of-fold bootstrap CIs and paired differences
python -m src.eval.missingness           # test-time masking of baselines (3 seeds × 10 masks)
python -m src.eval.annotator             # physician label analysis
python -m src.eval.plots                 # figures in results/figures/
python -m src.eval.paired_test --a cross_modal --b ast_head --metric macro_auroc

python -m src.interpret --task main      # field deletion, attention, Grad-CAM deletion test
python -m src.interpret --task covid
python -m src.plot_gradcam               # results/interpret/figures/gradcam_examples.png

python -m unittest discover -s tests -v  # unit tests
```

</details>

## Results

Mean over the 5 test folds, then over 3 seeds (seed SD ≤ 0.016 except the COVID-19 audio-only AUROC, 0.026). **Bold** = best per column.

| Model | Input | 4-class Macro-F1 | 4-class AUROC | COVID Macro-F1 | COVID AUROC | COVID AP |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Dummy (class prior) | – | 0.165 | 0.500 | 0.483 | 0.500 | 0.066 |
| XGBoost | Clinical | 0.209 | 0.530 | 0.546 | 0.688 | 0.186 |
| TabPFN v2 | Clinical | 0.203 | 0.534 | 0.551 | 0.696 | 0.191 |
| TabM | Clinical | 0.242 | 0.529 | 0.551 | 0.699 | 0.193 |
| ResNet-50 | Audio | 0.339 | 0.639 | – | – | – |
| AST head | Audio | **0.376** | 0.662 | 0.524 | 0.577 | 0.094 |
| Cross-modal, audio only | Audio | 0.356 | **0.677** | 0.527 | 0.599 | 0.102 |
| Early fusion | Both | 0.373 | 0.667 | 0.564 | 0.641 | 0.138 |
| Late fusion (TabM) | Both | 0.375 | 0.657 | 0.585 | 0.702 | 0.186 |
| **Cross-modal, simple encoder** | Both | 0.371 | **0.677** | 0.589 | 0.711 | 0.198 |
| Cross-modal, FT-Transformer | Both | 0.373 | **0.677** | **0.591** | **0.712** | **0.199** |

**What this shows**

- **4-class (physician labels):** the answers carry almost no signal (clinical-only AUROC ≈ 0.53), so fusion matches audio-only models. Using AST time tokens instead of the pooled vector raises lower-infection recall from 0.34 to 0.49.
- **COVID-19 (self-reported label):** the answers carry most of the signal. Cross-modal fusion gives the best macro-F1 and AP, and its macro-F1 gain over TabM is significant (paired bootstrap 95% CI +0.027 to +0.048). Early fusion falls below clinical-only models.

> [!NOTE]
> The COVID-19 label comes from the same questionnaire as the inputs, so that task measures fusion when the answers are informative, not diagnostic accuracy.

### Robustness to missing answers

| Training setting | COVID, 0% hidden | 50% hidden | 100% hidden |
| --- | :---: | :---: | :---: |
| No modality dropout | 0.588 | 0.453 | 0.157 |
| **Default (p = 0.3 + 10% whole record)** | 0.589 | 0.566 | **0.510** |
| Audio-only reference | 0.527 | 0.527 | 0.527 |

Without dropout, the model predicts 88% of recordings as COVID-19 when every answer is hidden (true prevalence 6.6%); with dropout it predicts 6%.

<p align="center">
  <img src="results/figures/robustness_summary.png" width="85%" alt="Macro-F1 as clinical fields are hidden at test time">
</p>

### Interpretability

- **Answers (COVID-19):** hiding fever or respiratory condition costs about 0.02 AUROC each; hiding all four costs 0.104. Age gets the most attention (0.31) but matters least, so we report deletion effects, not attention.
- **Audio:** removing the top 20% of Grad-CAM steps lowers the true-class probability far more than removing a random 20% (0.033 vs 0.002 on 4-class, larger in 85% of recordings).

<p align="center">
  <img src="results/interpret/figures/gradcam_examples.png" width="85%" alt="Grad-CAM over time, one example per class">
</p>

More figures (ROC curves, confusion matrices) are in [`results/figures/`](results/figures/). Full tables are in [`results/summary.md`](results/summary.md), [`results/main_results.md`](results/main_results.md), [`results/missingness.md`](results/missingness.md) and [`results/annotator.md`](results/annotator.md).

## Data

[COUGHVID v3](https://zenodo.org/records/7024894) (Orlandic et al., 2021) has 34,434 crowdsourced cough recordings with a self-reported questionnaire. The answers are **self-reported**, not electronic health records. 2,841 recordings were diagnosed by one or more of four physicians who listened to them.

| Task | Recordings | Classes | Label source |
| --- | :---: | --- | --- |
| **4-class (main)** | 2,536 | healthy 547 · lower 568 · other infection 1,248 · obstructive 173 | Physician majority vote |
| COVID-19 (auxiliary) | 10,852 | healthy 10,132 · COVID-19 720 | Self-reported status, cough score ≥ 0.8 |

Inputs for both tasks: `age`, `gender`, `respiratory_condition`, `fever_muscle_pain`. Missing answers stay missing; 274 recordings (11%) of the 4-class set have none.

<details>
<summary><b>How <code>dataset.csv</code> is built</b></summary>

1. Keep recordings with at least one expert diagnosis (2,841).
2. Drop recordings that at least half of their experts rated `poor` or `no_cough` (2,563 left).
3. For each label scheme, take the majority vote among the experts. A tie gives an empty label.
4. Drop recordings tied under the main 4-class scheme (2,536 left).
5. Clean the clinical fields. **Missing values stay empty on purpose**; the model handles them with a learned missing token.
6. Assign 5 stratified folds on the 4-class label (seed 42). Always use the `fold` column; never make your own split.

The self-reported `status` field is **excluded** from the 4-class inputs: it is close to the target and would leak label information.

</details>

<details>
<summary><b>Why 4 classes</b></summary>

| Original diagnosis | 5-class | **4-class (main)** | 3-class | Binary |
| --- | --- | --- | --- | --- |
| `healthy_cough` | healthy | healthy | healthy | healthy |
| `upper_infection` | upper | other_infection | infection | abnormal |
| `lower_infection` | lower | lower | infection | abnormal |
| `COVID-19` | covid | other_infection | infection | abnormal |
| `obstructive_disease` | obstructive | obstructive | obstructive | abnormal |

- Expert agreement on 5 classes is close to chance (chance-corrected 0.073 on 130 multi-expert recordings); 4 classes nearly double it (0.125).
- The classes match the experts' own acoustic labels: 54% of lower-infection coughs are wet, 39% of obstructive coughs are wheezy, and upper infection and COVID-19 are both mostly dry (77% and 87%).

</details>

<details>
<summary><b><code>dataset.csv</code> columns</b></summary>

| Column | Type | Values | Meaning |
| --- | --- | --- | --- |
| `uuid` | string | e.g. `00039425-7f3a-...` | Recording ID; links every file. |
| `audio_file` | string | `<uuid>.webm`, `.ogg` or `.wav` | Original audio file in `data/raw/coughvid_20211012/`. |
| `fold` | int | 0–4 | In fold k, rows with `fold == k` are the test set. |
| `label_5class` | string | `healthy`, `upper`, `lower`, `covid`, `obstructive`, or empty | 5-class label; empty = tie. |
| `label_4class` | string | `healthy`, `lower`, `other_infection`, `obstructive` | **Main label.** Never empty. |
| `label_3class` | string | `healthy`, `infection`, `obstructive`, or empty | 3-class label. |
| `label_binary` | string | `healthy`, `abnormal`, or empty | Binary label. |
| `age` | float | 1–97, or empty | Self-reported age. |
| `gender` | string | `male`, `female`, `other`, or empty | Self-reported gender. |
| `respiratory_condition` | float | 1 / 0 / empty | Self-reported respiratory condition (yes/no). |
| `fever_muscle_pain` | float | 1 / 0 / empty | Self-reported fever or muscle pain (yes/no). |
| `has_clinical` | bool | `True` / `False` | `False` (274 rows) = no answers at all; the real-missing subset. |
| `cough_detected` | float | 0–1 | COUGHVID cough-detection score; not a model input. |
| `n_experts` | int | 1–4 | Number of physicians who labeled the recording. |

When training on `label_5class`, `label_3class` or `label_binary`, skip rows where that label is empty.

</details>

<details>
<summary><b>Processed audio and AST features</b></summary>

**Audio** (`preprocess_audio.py`): ffmpeg decoding, 16 kHz mono, 16-bit WAV, peak-normalized to 0.95, kept at full length up to 10.24 s (recordings are 1.08–10.08 s, so none is cut). `audio_index.csv` logs `uuid`, `orig_seconds`, `n_samples`, `ok`.

**AST features** (`extract_features.py`): each clip becomes a 128-bin log-Mel spectrogram of 1,024 frames. AST splits it into a 12 (frequency) × 101 (time) patch grid plus 2 special tokens. We drop the special tokens and average over frequency, giving one 768-d token per 0.1 s.

| File | Shape | Use |
| --- | --- | --- |
| `features/tokens/<uuid>.npy` | `[101, 768]` float16 | Audio tokens for the cross-modal model |
| `features/pooled.npy` | `[N, 768]` float16 | AST head, early and late fusion |
| `features/index.csv` | `uuid`, `row`, `valid_steps` | Row in `pooled.npy`; steps after `valid_steps` are padding and must be masked |
| `features/info.json` | – | Model name, device, library versions, pooling |

```python
import numpy as np
import pandas as pd
from scripts.paths import DATASET_CSV, FEATURES_DIR

data = pd.read_csv(DATASET_CSV).merge(pd.read_csv(FEATURES_DIR / "index.csv"), on="uuid")
pooled = np.load(FEATURES_DIR / "pooled.npy").astype(np.float32)[data["row"].to_numpy()]  # [N, 768]
tokens = np.load(FEATURES_DIR / "tokens" / f"{data['uuid'].iloc[0]}.npy")                 # [101, 768]
valid = data["valid_steps"].iloc[0]                                                       # mask tokens[valid:]
```

</details>

<details>
<summary><b>Data directory layout</b></summary>

```
data/
├── raw/coughvid_20211012/        # original COUGHVID v3 files
│   ├── metadata_compiled.csv
│   ├── <uuid>.json
│   └── <uuid>.webm / .ogg / .wav
└── processed/                    # created by the pipeline
    ├── dataset.csv
    ├── audio_index.csv
    ├── audio/<uuid>.wav
    ├── features/{tokens/, pooled.npy, index.csv, info.json}
    └── covid/                    # same layout for the COVID-19 task
```

</details>

## Repository layout

```
.
├── scripts/      # data pipeline: check, build datasets, preprocess audio, AST features
├── src/
│   ├── data/     # dataset loading, clinical encoding
│   ├── models/   # cross-modal model, FT-Transformer encoder, audio and fusion baselines
│   ├── eval/     # metrics, shared protocol, summary tables, statistics, plots
│   ├── train.py, train_ast_head.py, train_resnet.py
│   └── interpret.py, plot_gradcam.py
├── baselines/    # tabular baselines (XGBoost, TabM, TabPFN v2)
├── tests/        # unit tests
├── results/      # all result files, tables and figures
└── docs/         # dated project logs
```

## Team

| | Hengyu Hu | Mira Fan |
| --- | --- | --- |
| Data | Exploration, label-scheme analysis, dataset construction for both tasks | Independent reproduction of the pipeline on a second machine |
| Audio | Preprocessing, AST features, AST head and ResNet-50 baselines | – |
| Models | Cross-modal model and training pipeline, COVID-19 task | Clinical encoding, FT-Transformer encoder, tabular baselines, early and late fusion |
| Evaluation | Interpretability (field deletion, Grad-CAM, deletion tests) | Shared protocol and metrics, modality-dropout and missingness studies, annotator analysis, bootstrap statistics, tables and figures |

Both: experimental design, results, discussion and writing.

<details>
<summary><b>Collaboration rules</b></summary>

1. Pull before you start; commit and push when you finish.
2. Each file has one owner; ask before editing someone else's file. `src/train.py` is maintained by Hengyu and controlled through command-line options.
3. Never commit data, features, checkpoints, `.venv/` or `.DS_Store`.
4. Add every new library with its version to `requirements.txt` in the same commit.
5. If a pipeline step changes, both members rerun it and compare `feature_fingerprint.py` outputs.
6. Use seeds 0, 1 and 2 and the `fold` column; aggregate per fold, then over folds, then mean ± SD over seeds.

</details>

## References

- L. Orlandic, T. Teijeiro, D. Atienza. The COUGHVID crowdsourcing dataset, a corpus for the study of large-scale cough analysis algorithms. *Scientific Data* 8, 156 (2021). Data: [10.5281/zenodo.7024894](https://doi.org/10.5281/zenodo.7024894)
- Y. Gong, Y.-A. Chung, J. Glass. AST: Audio Spectrogram Transformer. *Interspeech* (2021).
- Y. Gorishniy, I. Rubachev, V. Khrulkov, A. Babenko. Revisiting deep learning models for tabular data. *NeurIPS* (2021).
- Y. Gu, K. Saito, J. Ma. Learning contrastive multimodal fusion with improved modality dropout for disease detection and prediction. *MICCAI* (2025).

COUGHVID is released under CC BY 4.0 and is not redistributed in this repository.
