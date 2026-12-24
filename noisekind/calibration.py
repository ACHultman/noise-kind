"""Temperature scaling and the 'not sure' threshold, both fitted on calibration clips only."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .predict import pool

TARGET_SELECTIVE_ACCURACY = 0.90


def fit_temperature(logits: np.ndarray, owner: np.ndarray, y: np.ndarray) -> float:
    """The T that minimises clip-level negative log-likelihood of mean_w softmax(logits_w / T)."""

    def loss(log_t: float) -> float:
        p = pool(logits, owner, len(y), float(np.exp(log_t)))
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(np.log(0.2), np.log(10.0)), method="bounded").x))


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thresholds (descending confidence), coverage and accuracy of what is accepted at each."""
    order = np.argsort(-conf)
    c = correct[order].astype(np.float64)
    n = np.arange(1, len(c) + 1)
    return conf[order], n / len(c), np.cumsum(c) / n


def fit_threshold(conf: np.ndarray, correct: np.ndarray, target: float = TARGET_SELECTIVE_ACCURACY) -> float:
    """The lowest confidence threshold at which accepted answers are right at least `target` of the time.

    If the target holds with everything accepted, the threshold is 0. If it never holds, 1.
    """
    thresholds, _, acc = risk_coverage(conf, correct)
    # Ignore the first few accepted clips, where the running accuracy is noise.
    ok = np.nonzero((acc >= target) & (np.arange(len(acc)) >= min(50, len(acc) - 1)))[0]
    if len(ok) == 0:
        return 1.0
    i = ok[-1]
    return 0.0 if i == len(acc) - 1 else float(thresholds[i])
