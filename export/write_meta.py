"""Write the metadata that ships with each model, and the cross-stack expectations.

    uv run python export/write_meta.py

Reads eval/results/int8.json and fp32.json for the temperature and threshold fitted on
calibration clips. Writes
  packages/noise-kind/model/noise-kind.<variant>.json   what the TypeScript package loads
  packages/noise-kind/model/SHA256SUMS
  tests/fixtures/classify/expected.json                 Python's answers for the parity
                                                        waveforms and the demo clips
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import frontend as F
from noisekind.audio import load_audio
from noisekind.metrics import softmax
from noisekind.paths import MODEL_DIR, REPO, RESULTS
from noisekind.predictor import Predictor
from noisekind.taxonomy import CATEGORIES

FIXTURES = REPO / "tests" / "fixtures"


def answer(predictor: Predictor, x: np.ndarray, sr: int, t: float, threshold: float) -> dict:
    mel = F.mel_power(F.tile_to_window(F.resample(x, sr)))
    if F.all_silent(mel):
        return {"label": "silence", "best": None, "confidence": 0.0, "probabilities": dict.fromkeys(CATEGORIES, 0.0), "windows": 0}
    windows = F.log_mel_windows_from_mel(mel)
    p = softmax(predictor.window_logits(windows).astype(np.float64), t).mean(0)
    best = int(p.argmax())
    return {
        "label": CATEGORIES[best] if p[best] >= threshold else "not_sure",
        "best": CATEGORIES[best],
        "confidence": float(p[best]),
        "probabilities": {c: float(v) for c, v in zip(CATEGORIES, p)},
        "windows": len(windows),
    }


def main() -> None:
    expected: dict = {}
    sums = []
    for variant in ("int8", "fp32"):
        path = MODEL_DIR / f"noise-kind.{variant}.onnx"
        calibration = json.loads((RESULTS / f"{variant}.json").read_text())["calibration"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums.append(f"{digest}  {path.name}")
        meta = {
            "name": "noise-kind",
            "version": "0.1.0",
            "variant": variant,
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": digest,
            "frontend_version": F.SPEC["version"],
            "labels": CATEGORIES,
            "temperature": round(calibration["temperature"], 4),
            "threshold": round(calibration["threshold"], 4),
            "input": "log_mel",
            "output": "logits",
            "licence": "CC-BY-4.0",
            "attribution": "https://github.com/ACHultman/noise-kind/blob/main/data/manifests/ATTRIBUTION.csv",
        }
        (MODEL_DIR / f"noise-kind.{variant}.json").write_text(json.dumps(meta, indent=2) + "\n")

        predictor = Predictor(path)
        t, threshold = meta["temperature"], meta["threshold"]
        out = {}
        for case in json.loads((FIXTURES / "frontend" / "index.json").read_text()):
            pcm = np.frombuffer((FIXTURES / "frontend" / f"{case['name']}.pcm16").read_bytes(), dtype="<i2").astype(np.float64) / 32768.0
            out[f"fixture:{case['name']}"] = {"sample_rate": case["sample_rate"], **answer(predictor, pcm, case["sample_rate"], t, threshold)}
        clips = REPO / "web" / "clips" / "clips.json"
        if clips.exists():
            for clip in json.loads(clips.read_text()):
                x, sr = load_audio(REPO / "web" / "clips" / clip["file"])
                out[f"clip:{clip['id']}"] = {"sample_rate": sr, **answer(predictor, x, sr, t, threshold)}
        expected[variant] = out
    (MODEL_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (FIXTURES / "classify").mkdir(parents=True, exist_ok=True)
    (FIXTURES / "classify" / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    print("wrote model metadata, SHA256SUMS and tests/fixtures/classify/expected.json")


if __name__ == "__main__":
    main()
