"""Shared evaluation protocol: outer folds and the inner validation split.

Every model in the main comparison (audio, clinical, fusion) must use this rule
so that validation-tuned quantities such as fusion weights are fitted on the
same rows for every modality, and so that seed variability means the same thing
for every model.

Rule (identical to the existing AST-head runs in src/train_ast_head.py):

* Outer test set: rows of dataset.csv with ``fold == k``. No new folds.
* Inner validation: a stratified 10% of the outer-training rows, drawn with
  ``sklearn.model_selection.train_test_split(random_state=seed)``, where
  ``seed`` is the model seed. The validation rows therefore change with the
  seed; reported seed variability includes split variability.
* Rows must be in dataset.csv order (sorted by UUID). Stratification uses the
  class labels; string labels and alphabetical integer IDs give the same split.
"""
import numpy as np
from sklearn.model_selection import train_test_split

VAL_FRACTION = 0.1
PROTOCOL_NAME = "val10-seedsplit"


def inner_split(folds, labels, fold, seed, val_fraction=VAL_FRACTION, sort=True):
    """Return (fit, validation, test) row positions.

    sort=True returns ascending positions. sort=False keeps train_test_split's
    shuffled order, which the AST head uses to index its training arrays; it is
    needed only to reproduce AST training bit for bit (same rows either way).

    folds: outer fold per row [N]; labels: class label per row [N].
    """
    folds = np.asarray(folds)
    labels = np.asarray(labels)
    if folds.shape != labels.shape or folds.ndim != 1:
        raise ValueError("folds and labels must be aligned one-dimensional arrays")
    outer = np.flatnonzero(folds != fold)
    test = np.flatnonzero(folds == fold)
    if len(test) == 0:
        raise ValueError(f"Fold {fold} has no rows")
    fit, valid = train_test_split(outer, test_size=val_fraction,
                                  stratify=labels[outer], random_state=seed)
    if sort:
        fit, valid = np.sort(fit), np.sort(valid)
    return fit, valid, test


# ---------------------------------------------------------------- reporting convention
# Agreed with Hengyu (Nov 22): every reported number is computed per outer test fold,
# averaged over the 5 folds, then given as mean ± SD over seeds, the same as
# src/eval/summarize_results.py. That script uses np.std (ddof = 0); keep this in sync
# with it. Change both together if the team switches to the sample SD (ddof = 1).
SEED_SD_DDOF = 0
REPORTING_RULE = ("metric per outer fold, mean over the 5 folds, then mean ± SD over seeds "
                  f"(SD with ddof = {SEED_SD_DDOF}, as in src/eval/summarize_results.py)")


def seed_mean_sd(per_seed):
    """Mean and SD over seeds of per-seed values (each already a mean over folds)."""
    values = np.asarray([v for v in per_seed if v is not None], dtype=float)
    if len(values) == 0:
        return None, None
    sd = float(np.std(values, ddof=SEED_SD_DDOF)) if len(values) > SEED_SD_DDOF else 0.0
    return float(values.mean()), sd
