"""Pick the seven real clips for the demo and write them as short 16 kHz WAV files.

    uv run python web/make_clips.py

The rule, fixed before looking at any result: for each category, among FSD50K eval clips
that are CC0, labelled with that category and 2 to 6 seconds long, sort by the shipped
model's calibrated probability for the true category and take the median clip. So the
demo shows a typical case for each category, not the best one, and some of them the model
gets wrong or is unsure about.

These seven files are the only dataset audio in the repository. All are CC0 (public domain).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import frontend as F
from noisekind.audio import load_audio
from noisekind.cache import MelCache
from noisekind.datasets import fsd50k
from noisekind.paths import MANIFESTS, MODEL_DIR, REPO, RESULTS
from noisekind.predict import pool
from noisekind.predictor import Predictor
from noisekind.taxonomy import CATEGORIES, TARGETS

OUT = REPO / "web" / "clips"
TITLES = {"construction": "Construction", "music": "Music", "traffic": "Traffic", "dog": "Dog", "voices": "Voices", "alarm": "Alarm", "aircraft": "Aircraft"}


def main() -> None:
    t = json.loads((RESULTS / "int8.json").read_text())["calibration"]["temperature"]
    predictor = Predictor(MODEL_DIR / "noise-kind.int8.onnx")
    cache = MelCache("fsd50k", in_memory=False)
    uploader = {r["clip_id"]: r["uploader"] for r in csv.DictReader((MANIFESTS / "fsd50k.csv").open())}
    clips = [c for c in fsd50k() if c.group == "test" and c.label >= 0 and c.licence == "CC0-1.0"]
    index = []
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.wav"):
        old.unlink()
    for category in TARGETS:
        k = CATEGORIES.index(category)
        pool_ = [c for c in clips if c.label == k and 2.0 <= (cache.frames(c.key) * F.HOP + F.N_FFT - F.HOP) / F.SR <= 6.0]
        logits, owner = predictor.clip_logits(cache, pool_)
        p = pool(logits, owner, len(pool_), t)[:, k]
        order = np.argsort(p, kind="stable")
        chosen = pool_[order[len(order) // 2]]
        x, sr = load_audio(chosen.path)
        y = np.clip(F.resample(x, sr), -1.0, 1.0)
        sf.write(OUT / f"{category}.wav", y, F.SR, subtype="PCM_16")
        index.append({
            "id": category,
            "file": f"{category}.wav",
            "title": TITLES[category],
            "credit": f"Freesound {chosen.key} by {uploader[chosen.key]}, CC0",
            "freesound_id": chosen.key,
            "uploader": uploader[chosen.key],
            "licence": "CC0-1.0",
            "url": f"https://freesound.org/s/{chosen.key}/",
            "fsd50k_labels": chosen.source_label,
            "candidates": len(pool_),
        })
        print(f"{category}: {chosen.key} ({len(pool_)} candidates, median p(true) = {p[order[len(order) // 2]]:.2f})")
    (OUT / "clips.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
