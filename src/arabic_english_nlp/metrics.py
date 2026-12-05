"""Metrics and uncertainty: macro-F1, bootstrap confidence intervals, paired comparison."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

N_BOOT = 2000
BOOT_SEED = 0


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric=macro_f1,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float]:
    """95% percentile bootstrap interval of a metric over test examples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = metric(y_true[idx], y_pred[idx])
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    """Macro-F1 of model A minus model B, resampling the same test rows for both models.

    Returns the point difference and a 95% interval. An interval that excludes 0 is
    evidence of a difference on this test set; it says nothing about other corpora.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = macro_f1(y_true[idx], pred_a[idx]) - macro_f1(y_true[idx], pred_b[idx])
    return {
        "diff": macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
    }


def summarise(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    lo, hi = bootstrap_ci(y_true, y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci95": [lo, hi],
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
