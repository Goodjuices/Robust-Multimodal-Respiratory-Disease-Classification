# November 9 handoff

Implemented `src/data/clinical.py` and `src/eval/metrics.py`. These modules have
no import-time processing, writes, model downloads, or PyTorch requirement.
Use the existing Python 3.12 virtual environment, not system/base Python:

dataset.csv → clinical.py → clinical inputs + missing masks
                                      ↓
                           future classification model
                                      ↓
                     predicted probabilities → metrics.py
                     
```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Clinical contract

```python
from src.data.clinical import encode_clinical, ClinicalPreprocessor

x, missing = encode_clinical(df)
pre = ClinicalPreprocessor().fit(train_df)
x_train, m_train = pre.transform(train_df)
x_valid, m_valid = pre.transform(valid_df)
x_test, m_test = pre.transform(test_df)
```

Values are float32 `[N,4]`, ordered age, gender, respiratory_condition,
fever_muscle_pain. Mask is bool `[N,4]`: True/1 means missing. Missing values
have placeholder zero; always pass the mask to a token model, or concatenate
missing indicators for tabular models. Do not drop all-missing rows.

Gender IDs: female=0, male=1, other=2, observed unknown/unseen=3. These are
categorical IDs; use embeddings or one-hot encoding, not a linear interpretation
of the numbers. Missing gender is placeholder zero with mask=1. Boolean values
are 0/1 and may be parsed from raw bools or cleaned CSV numeric/string values.
Invalid numeric/boolean inputs raise errors. Extra columns are ignored.

`encode_clinical` leaves age in years and does not fit on its input. The optional
preprocessor learns age mean/population standard deviation on training rows
only. Fit a separate preprocessor for each outer fold, and fit it only on the
inner-training subset when tuning. Serialize `pre.state_dict()` as JSON alongside
experiment settings; restore with `ClinicalPreprocessor.from_state_dict(state)`.

Preserve dataset.csv folds. Select validation inside the outer training folds;
never tune on the outer test fold. Join audio `features/index.csv` to dataset.csv
by UUID, verify one-to-one matches, and reorder clinical rows by the cache `row`
column before batching with pooled.npy. Raw DataFrame row positions are not a
safe audio/clinical join key. Failed audio may change the eligible cohort.

## Metrics contract

```python
from src.eval.metrics import compute_metrics
classes = ["healthy", "lower", "other_infection", "obstructive"]
metrics = compute_metrics(y_true, y_prob, classes)
```

Use the same class order for label encoding, classifier outputs, and evaluation.
Integer targets refer to positions in `classes`; string targets must match names.
`y_prob` is `[N,C]` normalized probabilities, not logits. Binary tasks also supply
two columns. Argmax ties select the first class. Aggregate windows to recordings
before calling this function. It does not perform alignment, fitting or threshold
selection for you.

Outputs include accuracy, balanced accuracy, macro/weighted F1, per-class
precision/recall/F1/support, confusion matrix (true rows, predicted columns),
one-vs-rest AUROC and average precision, multiclass Brier score and log loss.
Average precision is the non-interpolated AP definition, not trapezoidal PR area.
Macro F1 includes all declared classes, assigning zero to undefined F1. Balanced
accuracy averages recalls of classes actually present. Absent-class recall is
reported as zero with support=0; do not interpret it as measured sensitivity.

AUROC/AP require positives and negatives. Undefined per-class values and full
macro values are `None`, serialized as JSON null. Available-class macro means
are explicitly named and must not be compared as if the same classes were
present. This matters for the all-clinical-missing evaluation subset. Brier is
mean summed squared error across classes (range 0–2). Log loss clips true-class
probabilities at 1e-15 to stay finite. No confidence intervals or plots are
implemented in this milestone; those belong to later evaluation work.

## Integration notes from repository review

- EDA's strict-majority policy differs from the builder's unique-mode policy.
  This milestone does not change either owner's label rules.
- Current cached features are `features/tokens/<uuid>.npy`, `pooled.npy`, and
  `index.csv`, not the older single-file-per-UUID layout in README section 4.2.
- Running audio scripts with `--limit` writes to the same cache/index locations
  as full runs. Do not run a pilot over a full cache without a separate output
  location or backup. This milestone does not alter Hengyu's scripts.
- The terminal's torch installation failure was in the base environment. Mira's
  modules run in the existing `.venv` with NumPy/pandas/scikit-learn; they do not
  require installing torch into base or creating another environment.

No data, features, checkpoints, or generated evaluation results are committed by
these modules. The existing modified requirements.txt is left untouched.
