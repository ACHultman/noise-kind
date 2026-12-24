"""Two baselines on the same splits, so the CNN's numbers have something to stand next to.

    uv run python eval/baselines.py

1. Majority: always answer the most common training category.
2. Band statistics + logistic regression: for each clip, the mean, the standard deviation over
   time and the mean absolute frame-to-frame change of each of the 64 log-mel bands (192 numbers),
   standardised, into multinomial logistic regression with balanced class weights.
   No convolution, no learned features. It gets the same front end and the same fit split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind.cache import MelCache
from noisekind.datasets import esc50, fsd50k, urbansound8k
from noisekind.paths import RESULTS
from noisekind.scoring import by_fold, summary
from noisekind.taxonomy import CATEGORIES


def band_statistics(cache: MelCache, clips) -> np.ndarray:
    out = np.zeros((len(clips), 192), dtype=np.float32)
    for i, c in enumerate(clips):
        w = cache.windows(c.key)  # (W, 64, 96)
        out[i, :64] = w.mean(axis=(0, 2))
        out[i, 64:128] = w.std(axis=2).mean(axis=0)
        out[i, 128:] = np.abs(np.diff(w, axis=2)).mean(axis=(0, 2))
    return out


def main() -> None:
    fsd = [c for c in fsd50k() if c.label >= 0]
    cache = MelCache("fsd50k")
    train = [c for c in fsd if c.fit and c.group == "train"]
    test = [c for c in fsd if c.group == "test"]
    y_train = np.array([c.label for c in train])
    y_test = np.array([c.label for c in test])
    k = len(CATEGORIES)

    majority = int(np.bincount(y_train, minlength=k).argmax())
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    clf.fit(band_statistics(cache, train), y_train)

    def one_hot(n: int) -> np.ndarray:
        p = np.zeros((n, k))
        p[:, majority] = 1.0
        return p

    result = {
        "majority": {"answer": CATEGORIES[majority], "fsd50k_test": summary(y_test, one_hot(len(y_test)), 0.0, boot=False)},
        "band_statistics_logreg": {"features": 192, "fsd50k_test": summary(y_test, clf.predict_proba(band_statistics(cache, test)), 0.0, boot=True)},
    }
    for name, loader in (("esc50", esc50), ("urbansound8k", urbansound8k)):
        clips = [c for c in loader() if c.label >= 0]
        y = np.array([c.label for c in clips])
        result["majority"][name] = by_fold(clips, y, one_hot(len(y)), 0.0)
        result["band_statistics_logreg"][name] = by_fold(clips, y, clf.predict_proba(band_statistics(MelCache(name), clips)), 0.0)
    (RESULTS / "baselines.json").write_text(json.dumps(result, indent=1) + "\n")
    for key, r in result.items():
        print(f"{key}: FSD50K test acc {r['fsd50k_test']['accuracy']:.4f} macro-F1 {r['fsd50k_test']['macro_f1']:.4f}; "
              f"ESC-50 macro-F1 {r['esc50']['macro_f1']['mean']:.4f}; US8K macro-F1 {r['urbansound8k']['macro_f1']['mean']:.4f}")


if __name__ == "__main__":
    main()
