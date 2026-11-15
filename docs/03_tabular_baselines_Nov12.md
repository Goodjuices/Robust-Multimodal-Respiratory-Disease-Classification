# Step three: clinical-only baselines (November 12)

## 1. What changed

`baselines/tabular.py` is the shared runner for dummy, XGBoost, TabPFN and TabM.
It imports the existing clinical preprocessor and metrics instead of duplicating
those rules. No audio/training files owned by Hengyu are edited.
`requirements-tabular.txt` pins the baseline libraries separately from the
shared requirements. `tests/test_tabular.py` checks splits, inputs and ordering.

## 2. Install with the correct interpreter

From the repository root, use the existing Python 3.12 virtual environment:

```bash
.venv/bin/python -m pip install -r requirements-tabular.txt
.venv/bin/python -B -m unittest discover -s tests -v
```

On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe`.
Using the explicit path avoids the system-Python alias that caused earlier
errors. Do not run the training file using the Run button without CLI arguments.

## 3. Follow the numbered code sections

### Section 1: paths and constants

`ROOT` is resolved from this file so imports work from any terminal folder.
`CLASSES` fixes the output-column order: healthy, lower, other_infection,
obstructive. Never change it for one model only. `load_dataset` validates UUIDs,
labels and the five existing folds, then sorts by UUID for stable splitting.

### Section 2: train / validation / test (shared protocol)

`split_rows` reserves the requested fold as the outer test set. Reported runs use
`--protocol shared` (the default since November 14), defined once in
`src/eval/protocol.py`: a stratified **10%** of the other four folds becomes
validation, drawn with `random_state = --seed`. This is exactly the rule used by
`src/train_ast_head.py`, so audio, clinical and fusion models are tuned on the
same validation rows for each seed and fold (checked against the real dataset in
`tests/test_tabular.py`). Late-fusion weights can therefore be tuned on matching
validation predictions without touching outer-test labels.

Why 10% / seed-dependent instead of the earlier 20% / fixed 42: the AST head
results already use it, and changing them would mean editing a file owned by
Hengyu. Consequence: seed SD includes the choice of validation rows, and
validation is small (about 14 obstructive recordings per fold), so selection on
validation macro-F1 is noisy. Run directories end in `val10-seedsplit`.

`--protocol legacy --split-seed 42` reproduces the first fold-0 runs (fixed 20%,
directories ending `split42`). They are not used in any reported table. No new
outer folds are generated.

All-missing records stay in every appropriate partition. Current folds are
recording-level: this does not prove participant independence or remove content
duplicates. Resolve those limitations before reporting definitive performance.

### Section 3: the 11 input columns

The preprocessor fits age mean/standard deviation on INNER TRAINING only.
The design matrix contains scaled age (1), one-hot gender (4), two binary clinical
values (2), and four missingness indicators (4): 11 columns in total. Missing
values use zero placeholders plus explicit flags. Missing gender has all four
one-hot entries zero; observed unknown gender has its own category. Disease
labels, status, UUID, cough scores and expert counts are never input features.

All three models use this common representation for the initial comparison.
It is a controlled baseline, not an exhaustive model-specific preprocessing search.

### Section 4: model training

- Dummy: uses training class frequencies. It measures the class-imbalance reference.
- Class weighting: `--class-weight balanced` (the default) weights each XGBoost
  and TabM training example by n/(4·class count) from INNER TRAINING labels, so
  every class contributes equally to the loss. Validation losses (XGBoost early
  stopping) use the same weights. Unweighted, both models predicted only the
  majority class on fold 0 and matched the dummy's macro-F1 exactly. Use
  `--class-weight none` to reproduce that unweighted behaviour. For TabPFN,
  `balanced` turns on its `balance_probabilities` option, which rescales
  predictions by inner-training class frequencies (TabPFN cannot take sample
  weights). Dummy ignores this option.
- XGBoost: trains trees at depths 2, 3 and 4. Validation log loss determines early
  stopping within each candidate; validation macro-F1 selects the candidate.
- TabPFN: uses the LOCAL Python package and a supplied pretrained classifier
  checkpoint. `fit` conditions on training examples; no gradient-training loop
  is written here. It uses one fixed configuration (4 estimators), not the
  XGBoost search budget. TabPFN refuses more than 1,000 training rows on CPU by
  default; the runner sets `TABPFN_ALLOW_CPU_LARGE_DATASET=1`, which lifts only
  that speed guard. A full run takes about 15 s per fold on an Apple M-series CPU.
- TabM: uses the official `tabm.TabM` implementation, eight ensemble members,
  two 64-wide blocks, AdamW and batch size 128. Training averages member losses;
  inference averages member probabilities. Validation macro-F1 selects the best
  in-memory state, with patience 15. No checkpoint file is written.

The small TabM configuration is a starting baseline, not a reproduction of the
paper's full tuned experiments. Report search budgets and these differences.

### Sections 5–7: arguments, evaluation and saving

The CLI requires model and outer fold. CPU is the default for a consistent first
comparison. Optional CUDA/MPS apply to TabM/TabPFN only and must be supported by
that backend. Test features are transformed only after selection. We retain the
inner-training model rather than refitting on training+validation, consistently
across all models. No test score is used for selecting epochs or parameters.

`compute_metrics` evaluates the entire outer test set and its all-missing and
any-observed clinical subsets. Small subsets may have undefined AUROC (JSON null).
A completed run writes metrics.json, predictions.csv (outer test),
validation_predictions.csv (inner validation, for late-fusion tuning) and
split.csv under:

```
data/processed/tabular/{smoke|full}/<model>_fold<k>_seed<s>_val10-seedsplit/
```

XGBoost, TabM and TabPFN directories end in `_cw-balanced` or `_cw-none`, so
weighted and unweighted runs do not overwrite each other.

These files are Git-ignored. Output directories cannot be overwritten. To make
a new run with different settings, use another `--output-root` under data/.
Reports include dataset/code hashes, dependency versions, class order, training
settings, age statistics, timing and exact split membership. No fitted model is
saved. Do not treat smoke-run scores as experimental findings.

## 4. Run small checks first

```bash
.venv/bin/python baselines/tabular.py --model dummy --fold 0 --smoke
.venv/bin/python baselines/tabular.py --model xgboost --fold 0 --smoke
.venv/bin/python baselines/tabular.py --model tabm --fold 0 --smoke
```

Smoke runs use up to 12 examples per class per partition and very few training
iterations. They validate the pipeline, not model quality.

## 5. TabPFN checkpoint setup

Reported runs use the **TabPFN v2 classifier** checkpoint
`tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` (the installed package's default
v2 classifier), from the Hugging Face repository `Prior-Labs/TabPFN-v2-clf`.
That repository is not gated; its license is "Prior Labs License 1.1" (read
the model card before publishing). Newer versions (v2.5, v2.6, v3) require
accepting Prior Labs' license in a browser and are not used. Download it once
into the Git-ignored `data/models/` and verify the hash:

```bash
mkdir -p data/models
curl -L -o data/models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
shasum -a 256 data/models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
# expected: cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49 (29,009,539 bytes)
.venv/bin/python baselines/tabular.py --model tabpfn --fold 0 --smoke --tabpfn-checkpoint data/models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
```

The script records the checkpoint name and SHA256. Use the same checkpoint on
both computers. It uses local inference, not the hosted tabpfn-client: no data
leave the machine. Without a checkpoint the command stops with setup guidance.

## 6. Full comparison and aggregation

Run all folds 0–4 × seeds 0, 1, 2 (about 2 minutes on CPU, plus about 4 minutes for TabPFN).
Existing run directories are skipped, so the sweep can be resumed:

```bash
.venv/bin/python baselines/run_tabular_sweep.py
.venv/bin/python baselines/run_tabular_sweep.py --models tabpfn --tabpfn-checkpoint data/models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
```

Then build the comparison table (about 40 seconds, 1000 bootstrap replicates):

```bash
.venv/bin/python -m src.eval.aggregate
```

`src/eval/aggregate.py` writes `results/baseline_comparison.{md,json,per_seed.csv}`.
It refuses to run if any dataset UUID is missing or duplicated, if a prediction's
fold or label disagrees with dataset.csv, if a smoke or legacy-protocol run is
mixed in, or if runs disagree on device, dataset hash or code hash. Probability
columns are matched by class name (AST OOF files are alphabetical:
healthy, lower, obstructive, other_infection; tabular files use CLASSES order).
A model with incomplete runs is listed as skipped.

Reported numbers are pooled OOF metrics: one prediction per recording, metrics
on all 2,536. Seed SD (across seeds 0–2) and a stratified bootstrap 95% CI over
recordings of the seed-averaged metric are reported separately, plus a paired
bootstrap difference against the AST head. Pooled OOF values differ slightly
from the mean of per-fold metrics in results/summary.md (e.g. AST AUROC 0.646
pooled vs 0.662 fold-averaged), because pooling also penalises probability
scales that differ between fold models.

### Results so far (November 14)

See `results/baseline_comparison.md`. In short: clinical-only models are only a
little above the class-prior dummy (TabM macro-F1 0.248 vs 0.165; macro AUROC
about 0.53), and well below audio (AST head 0.380 / 0.646). They do recover
more obstructive recordings than AST (recall 0.27–0.33 vs 0.21) at lower
precision, and they degrade on the 274 all-missing records (AUROC below 0.5,
where the only signal is the four missingness flags). The four self-reported
fields alone carry little label information; any fusion gain must therefore be
shown against audio-only, not against clinical-only.

**TabPFN (added November 15).** Balanced TabPFN v2: macro-F1 0.213 ± 0.013,
macro AUROC 0.528 ± 0.004. That is the same ranking ability as XGBoost and TabM
(AUROC 0.53), so a stronger pretrained tabular model does not find more signal in
the four fields. Its class decisions stay skewed even with
`balance_probabilities`: it predicts other_infection for 87% of recordings, and
some folds collapse entirely to the majority class. Obstructive recall is only
0.04. Without balancing (`_cw-none` runs, kept for reference) every fold predicts
only the majority class, and macro-F1 equals the dummy (0.165). Report TabPFN
with this caveat: macro-F1 reflects its decision rule, AUROC its information.

## Official references

- XGBoost estimator API: https://xgboost.readthedocs.io/en/stable/python/python_api.html
- TabM package and ensemble training/inference: https://github.com/yandex-research/tabm
- TabPFN local package and model access: https://github.com/PriorLabs/TabPFN

## Validation on this machine

The project uses Python 3.12. XGBoost on macOS needs OpenMP; the runner loads
the installed PyTorch runtime first rather than installing a second system runtime.
TabPFN v2 was run with the checkpoint above (SHA256 verified) on CPU.
