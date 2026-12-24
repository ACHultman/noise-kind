"""Metrics, written out so the definitions are in the repo."""

from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """Rows are the true class, columns the predicted class."""
    c = np.zeros((k, k), dtype=np.int64)
    np.add.at(c, (y, pred), 1)
    return c


def prf(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class precision, recall and F1 from a confusion matrix. 0/0 is NaN."""
    tp = np.diag(c).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = tp / c.sum(0)
        recall = tp / c.sum(1)
        f1 = 2 * tp / (c.sum(0) + c.sum(1))
    return precision, recall, f1


def macro_f1(c: np.ndarray) -> float:
    """Mean F1 over classes that occur in the labels."""
    f1 = prf(c)[2]
    return float(np.nanmean(f1[c.sum(1) > 0]))


def accuracy(c: np.ndarray) -> float:
    return float(np.diag(c).sum() / c.sum())


def balanced_accuracy(c: np.ndarray) -> float:
    recall = prf(c)[1]
    return float(np.nanmean(recall[c.sum(1) > 0]))


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-label confidence, equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = which == b
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = z / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(z: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax(z, temperature)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def t_interval(values: list[float] | np.ndarray) -> tuple[float, float, float]:
    """Mean and 95 % Student-t interval across folds or seeds."""
    from scipy import stats

    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if len(v) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h


def bootstrap(y: np.ndarray, pred: np.ndarray, k: int, fn, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap over clips for a function of the confusion matrix."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        out.append(fn(confusion(y[i], pred[i], k)))
    lo, hi = np.nanpercentile(np.asarray(out, dtype=np.float64), [2.5, 97.5], axis=0)
    return lo, hi
