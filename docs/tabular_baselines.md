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

### Section 2: train / validation / test

`split_rows` reserves the requested fold as the outer test set. A stratified 20%
of the other four folds becomes validation. `--split-seed 42` controls this split;
`--seed` controls the model. These are separate so different model seeds are
compared on identical rows. No new outer folds are generated.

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
  `--class-weight none` to reproduce that unweighted behaviour. Dummy and TabPFN
  ignore this option.
- XGBoost: trains trees at depths 2, 3 and 4. Validation log loss determines early
  stopping within each candidate; validation macro-F1 selects the candidate.
- TabPFN: uses the LOCAL Python package and a supplied pretrained classifier
  checkpoint. `fit` conditions on training examples; no gradient-training loop
  is written here. It uses one fixed configuration, not the XGBoost search budget.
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
A completed run writes metrics.json, predictions.csv and split.csv under:

```
data/processed/tabular/{smoke|full}/<model>_fold<k>_seed<s>_split42/
```

XGBoost and TabM directories end in `_cw-balanced` or `_cw-none`, so weighted
and unweighted runs do not overwrite each other.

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

Get an authorized classifier checkpoint compatible with the installed TabPFN
version from the official Prior Labs instructions. Review any model access/license
requirements yourself; the runner does not accept terms or request credentials.
Store it locally under data/models/ and give its exact path:

```bash
.venv/bin/python baselines/tabular.py --model tabpfn --fold 0 --smoke --tabpfn-checkpoint data/models/YOUR_CLASSIFIER.ckpt
```

`YOUR_CLASSIFIER.ckpt` is a placeholder, not an included file. The script records
the checkpoint name and SHA256. Use the same checkpoint on both computers. It
uses local inference, not the hosted tabpfn-client. CPU full runs may be slow.
Without a checkpoint the command intentionally stops with setup guidance.

## 6. Full comparison, after the smoke checks

```bash
.venv/bin/python baselines/tabular.py --model xgboost --fold 0 --seed 0
.venv/bin/python baselines/tabular.py --model tabm --fold 0 --seed 0
.venv/bin/python baselines/tabular.py --model tabpfn --fold 0 --seed 0 --tabpfn-checkpoint data/models/YOUR_CLASSIFIER.ckpt
```

Repeat for folds 0–4 and seeds 0, 1, 2 (and dummy as the reference). Keep settings
fixed before assessing outer test results. For each model/seed concatenate the
five full predictions.csv files, ensure every eligible UUID appears exactly
once, and compute out-of-fold metrics. Do not combine smoke and full runs, average
incompatible devices, or pool repeated-seed rows as independent observations.
Report seed variability separately from fold variability. No full sweep is
started automatically by this implementation.

## Official references

- XGBoost estimator API: https://xgboost.readthedocs.io/en/stable/python/python_api.html
- TabM package and ensemble training/inference: https://github.com/yandex-research/tabm
- TabPFN local package and model access: https://github.com/PriorLabs/TabPFN

## Validation on this machine

The project uses Python 3.12. XGBoost on macOS needs OpenMP; the runner loads
the installed PyTorch runtime first rather than installing a second system runtime.
TabPFN API import/constructor are checked, but real predictions require your
authorized local checkpoint. No TabPFN performance result is claimed without it.
