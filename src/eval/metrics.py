"""Common single-label classification evaluation; no fitting or file writes.

Probability column j must correspond to class_names[j]. Input rows must already
be aligned by recording UUID, with one prediction per independent evaluation
unit (aggregate windows first). Logits and multilabel targets are not accepted.
"""
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score)


def compute_metrics(y_true, y_prob, class_names):
    """Return JSON-safe metrics with explicit class ordering.

    y_true: integer class IDs or strings matching class_names, shape [N].
    y_prob: finite probabilities [N,C], including BOTH columns for binary tasks.
    Macro F1 averages all declared classes (zero_division=0). Balanced accuracy
    averages recall over supported classes only. AUROC/AP use one-vs-rest;
    undefined classes return None. Full macro ranking metrics are None unless
    every class is evaluable; available-class means are separately named.
    Multiclass Brier is mean(sum((prob-one_hot)**2)), range [0,2].
    """
    names = list(class_names)
    if len(names) < 2 or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("class_names must contain at least two unique nonempty strings")
    y = np.asarray(y_true)
    prob = np.asarray(y_prob, dtype=np.float64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y_true must be a nonempty one-dimensional array")
    if np.issubdtype(y.dtype, np.integer) and not np.issubdtype(y.dtype, np.bool_):
        ids = y.astype(np.int64)
    else:
        mapping = {n: i for i, n in enumerate(names)}
        if any(not isinstance(v, (str, np.str_)) or v not in mapping for v in y):
            raise ValueError("Targets must be integer IDs or declared class-name strings")
        ids = np.array([mapping[v] for v in y], dtype=np.int64)
    c = len(names)
    if np.any((ids < 0) | (ids >= c)):
        raise ValueError("Class ID outside class_names range")
    if prob.shape != (len(ids), c):
        raise ValueError(f"Expected probability shape {(len(ids), c)}, got {prob.shape}")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Probabilities must be finite values in [0,1]")
    if not np.allclose(prob.sum(axis=1), 1, atol=1e-6, rtol=1e-5):
        raise ValueError("Probability rows must sum to 1; apply softmax to logits first")
    pred = prob.argmax(axis=1)  # Exact ties select the first declared class.
    precision, recall, f1, support = precision_recall_fscore_support(
        ids, pred, labels=np.arange(c), zero_division=0)
    auc, ap = [], []
    for j in range(c):
        target = ids == j
        if target.any() and (~target).any():
            auc.append(float(roc_auc_score(target, prob[:, j])))
            ap.append(float(average_precision_score(target, prob[:, j])))
        else:
            auc.append(None)
            ap.append(None)

    def available_mean(values):
        defined = [v for v in values if v is not None]
        return float(np.mean(defined)) if defined else None

    one_hot = np.eye(c)[ids]
    per_class = {name: {"precision": float(precision[j]), "recall": float(recall[j]),
                        "f1": float(f1[j]), "support": int(support[j]),
                        "auroc": auc[j], "average_precision": ap[j]}
                 for j, name in enumerate(names)}
    return {
        "n_samples": len(ids), "class_names": names,
        "accuracy": float((pred == ids).mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "macro_auroc": available_mean(auc) if all(v is not None for v in auc) else None,
        "macro_average_precision": available_mean(ap) if all(v is not None for v in ap) else None,
        "available_class_macro_auroc": available_mean(auc),
        "available_class_macro_average_precision": available_mean(ap),
        "undefined_ranking_classes": [names[j] for j, v in enumerate(auc) if v is None],
        "per_class_recall": {n: per_class[n]["recall"] for n in names},
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(ids, pred, labels=np.arange(c)).tolist(),
        "brier_multiclass": float(np.square(prob - one_hot).sum(axis=1).mean()),
        "log_loss": float(-np.log(np.clip(prob[np.arange(len(ids)), ids], 1e-15, 1)).mean()),
    }
