"""Summaries of predictions: one place, so every model and baseline is scored the same way."""

from __future__ import annotations

import numpy as np

from . import metrics as M
from .taxonomy import CATEGORIES

K = len(CATEGORIES)


def per_class(c: np.ndarray) -> dict:
    p, r, f = M.prf(c)
    return {
        name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(c[i].sum())}
        for i, name in enumerate(CATEGORIES)
    }


def summary(y: np.ndarray, p: np.ndarray, threshold: float, boot: bool) -> dict:
    pred = p.argmax(1)
    conf = p.max(1)
    c = M.confusion(y, pred, K)
    out = {
        "clips": len(y),
        "accuracy": M.accuracy(c),
        "balanced_accuracy": M.balanced_accuracy(c),
        "macro_f1": M.macro_f1(c),
        "per_class": per_class(c),
        "confusion": c.tolist(),
        "ece": M.ece(conf, pred == y),
        "nll": float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
    }
    accepted = conf >= threshold
    out["selective"] = {
        "threshold": threshold,
        "coverage": float(accepted.mean()),
        "accuracy_when_answering": float((pred[accepted] == y[accepted]).mean()) if accepted.any() else float("nan"),
        "accuracy_when_not_sure": float((pred[~accepted] == y[~accepted]).mean()) if (~accepted).any() else float("nan"),
        "coverage_per_class": {name: float(accepted[y == i].mean()) if (y == i).any() else None for i, name in enumerate(CATEGORIES)},
        "confident_errors": int((accepted & (pred != y)).sum()),
    }
    if accepted.any():
        ca = M.confusion(y[accepted], pred[accepted], K)
        out["selective"]["per_class"] = per_class(ca)
    if boot:
        lo, hi = M.bootstrap(y, pred, K, M.accuracy)
        out["accuracy_ci"] = [float(lo), float(hi)]
        lo, hi = M.bootstrap(y, pred, K, M.macro_f1)
        out["macro_f1_ci"] = [float(lo), float(hi)]
        for j, key in enumerate(("precision", "recall", "f1")):
            lo, hi = M.bootstrap(y, pred, K, lambda c, j=j: M.prf(c)[j])
            for i, name in enumerate(CATEGORIES):
                out["per_class"][name][f"{key}_ci"] = [float(lo[i]), float(hi[i])]
    return out


def by_fold(clips, y, p, threshold) -> dict:
    """Per-fold metrics and Student-t intervals across the dataset's official folds."""
    folds = sorted({c.group for c in clips}, key=int)
    rows = []
    for f in folds:
        sel = np.array([c.group == f for c in clips])
        rows.append(summary(y[sel], p[sel], threshold, boot=False))
    out = {"folds": folds, "per_fold": [{k: r[k] for k in ("clips", "accuracy", "balanced_accuracy", "macro_f1")} for r in rows]}
    for key in ("accuracy", "balanced_accuracy", "macro_f1"):
        m, lo, hi = M.t_interval([r[key] for r in rows])
        out[key] = {"mean": m, "ci": [lo, hi]}
    out["per_class"] = {}
    for name in CATEGORIES:
        if all(r["per_class"][name]["support"] == 0 for r in rows):
            continue
        out["per_class"][name] = {"support": sum(r["per_class"][name]["support"] for r in rows)}
        for key in ("precision", "recall", "f1"):
            m, lo, hi = M.t_interval([r["per_class"][name][key] for r in rows])
            out["per_class"][name][key] = {"mean": m, "ci": [lo, hi]}
    return out
