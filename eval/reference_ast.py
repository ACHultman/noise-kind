"""A stronger reference: a published pretrained audio model with a linear probe.

    uv run --group reference python eval/reference_ast.py

The model is the Audio Spectrogram Transformer fine-tuned on AudioSet
(MIT/ast-finetuned-audioset-10-10-0.4593, Gong et al. 2021; 86.6 M parameters).
AudioSet is YouTube audio, so it shares no clips with the Freesound-derived test sets here.
(CLAP-style models were ruled out as a reference for that reason: they train on Freesound.)

The embedding is the model's pooled output for the first 10.24 s of each clip (768 numbers).
A logistic-regression probe is fitted on the same fit split as the CNN and scored the same way.
This is a ceiling to compare against, not something that could ship: it is about 470 times larger.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import frontend as F
from noisekind.audio import load_audio
from noisekind.datasets import esc50, fsd50k, urbansound8k
from noisekind.paths import CACHE_ROOT, RESULTS
from noisekind.predict import device
from noisekind.scoring import by_fold, summary

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
REVISION = "f826b80d28226b62986cc218e5cec390b1096902"
MAX_SAMPLES = 163840  # 10.24 s at 16 kHz


def load(path: Path) -> np.ndarray:
    x, sr = load_audio(path)
    return F.tile_to_window(F.resample(x[: int(sr * 10.3)], sr))[:MAX_SAMPLES].astype(np.float32)


def embed(name: str, clips) -> np.ndarray:
    """Embeddings for these clips, in order. Cached by clip key, so a changed manifest only costs the new clips."""
    out = CACHE_ROOT / f"ast.{name}.npz"
    known: dict[str, np.ndarray] = {}
    if out.exists():
        z = np.load(out)
        known = dict(zip(z["keys"].tolist(), z["embeddings"], strict=True))
    todo = [c for c in clips if c.key not in known]
    if todo:
        from concurrent.futures import ThreadPoolExecutor

        from transformers import ASTFeatureExtractor, ASTModel

        dev = device()
        fe = ASTFeatureExtractor.from_pretrained(MODEL, revision=REVISION)
        model = ASTModel.from_pretrained(MODEL, revision=REVISION).eval().to(dev)
        t0 = time.time()
        with ThreadPoolExecutor(12) as pool, torch.no_grad():
            for i in range(0, len(todo), 48):
                batch = todo[i : i + 48]
                audio = list(pool.map(load, [c.path for c in batch]))
                inputs = fe(audio, sampling_rate=16000, return_tensors="pt")
                e = model(inputs["input_values"].to(dev)).pooler_output.float().cpu().numpy()
                known.update(zip([c.key for c in batch], e, strict=True))
                if (i // 48) % 50 == 0:
                    print(f"{name}: {i}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
        np.savez(out, keys=np.array(list(known)), embeddings=np.stack(list(known.values())))
    return np.stack([known[c.key] for c in clips])


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fsd = [c for c in fsd50k() if c.label >= 0]
    train = [c for c in fsd if c.fit and c.group == "train"]
    test = [c for c in fsd if c.group == "test"]
    e_train, e_test = embed("fsd50k_train", train), embed("fsd50k_test", test)
    y_train = np.array([c.label for c in train])
    y_test = np.array([c.label for c in test])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    clf.fit(e_train, y_train)
    result = {"model": MODEL, "revision": REVISION, "parameters": 86_600_000, "embedding": 768,
              "fsd50k_test": summary(y_test, clf.predict_proba(e_test), 0.0, boot=True)}
    for name, loader in (("esc50", esc50), ("urbansound8k", urbansound8k)):
        clips = [c for c in loader() if c.label >= 0]
        y = np.array([c.label for c in clips])
        result[name] = by_fold(clips, y, clf.predict_proba(embed(name, clips)), 0.0)
    (RESULTS / "reference_ast.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"AST linear probe: FSD50K test acc {result['fsd50k_test']['accuracy']:.4f} macro-F1 {result['fsd50k_test']['macro_f1']:.4f}; "
          f"ESC-50 macro-F1 {result['esc50']['macro_f1']['mean']:.4f}; US8K macro-F1 {result['urbansound8k']['macro_f1']['mean']:.4f}")


if __name__ == "__main__":
    main()
