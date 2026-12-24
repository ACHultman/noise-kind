"""Robustness of the shipped model to things a phone in a bedroom does to sound.

    uv run python eval/robustness.py

Every condition perturbs the waveforms of the FSD50K eval clips (noisekind/perturb.py), runs
the real front end, and scores the shipped 8-bit model with the temperature and threshold it
ships with. Writes eval/results/robustness.json.
"""

from __future__ import annotations

import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import cache as C
from noisekind import metrics as M
from noisekind import perturb as P
from noisekind.datasets import fsd50k
from noisekind.paths import CACHE_ROOT, MODEL_DIR, RESULTS
from noisekind.predict import pool
from noisekind.predictor import Predictor
from noisekind.taxonomy import CATEGORIES

CONDITIONS: list[tuple[str, str, str, object]] = [
    # (group, id, description, transform)
    ("clean", "clean", "Unmodified", P.identity),
    ("gain", "gain-30", "Gain -30 dB", partial(P.gain, db=-30)),
    ("gain", "gain+20", "Gain +20 dB (no clipping)", partial(P.gain, db=20)),
    ("gain", "step+12", "Gain jumps +12 dB halfway", partial(P.gain_step, db=12)),
    ("gain", "step-12", "Gain jumps -12 dB halfway", partial(P.gain_step, db=-12)),
    ("gain", "agc-fast", "AGC, 100 ms time constant", partial(P.agc, tau=0.1)),
    ("gain", "agc-slow", "AGC, 1 s time constant", partial(P.agc, tau=1.0)),
    ("microphone", "hp100", "High-pass 100 Hz, 12 dB/oct", partial(P.highpass, fc=100)),
    ("microphone", "hp200", "High-pass 200 Hz, 12 dB/oct", partial(P.highpass, fc=200)),
    ("microphone", "hp400", "High-pass 400 Hz, 12 dB/oct", partial(P.highpass, fc=400)),
    ("microphone", "phone", "Band-limited 200 Hz to 6 kHz", P.phone_band),
    ("microphone", "phone-narrow", "Band-limited 300 Hz to 3.4 kHz", partial(P.phone_band, lo=300, hi=3400)),
    ("noise", "snr20", "Pink noise, 20 dB SNR", partial(P.room_noise, snr_db=20)),
    ("noise", "snr10", "Pink noise, 10 dB SNR", partial(P.room_noise, snr_db=10)),
    ("noise", "snr5", "Pink noise, 5 dB SNR", partial(P.room_noise, snr_db=5)),
    ("noise", "snr0", "Pink noise, 0 dB SNR", partial(P.room_noise, snr_db=0)),
    ("clipping", "clip6", "Peak 6 dB over full scale, hard-clipped", partial(P.clip, over_db=6)),
    ("clipping", "clip12", "Peak 12 dB over full scale, hard-clipped", partial(P.clip, over_db=12)),
    ("clipping", "clip20", "Peak 20 dB over full scale, hard-clipped", partial(P.clip, over_db=20)),
    ("sample rate", "sr48", "Resampled to 48 kHz first", partial(P.resample_to, target=48000)),
    ("sample rate", "sr32", "Resampled to 32 kHz first", partial(P.resample_to, target=32000)),
    ("sample rate", "sr22", "Resampled to 22.05 kHz first", partial(P.resample_to, target=22050)),
    ("sample rate", "sr16", "Resampled to 16 kHz first", partial(P.resample_to, target=16000)),
    ("sample rate", "sr8", "Resampled to 8 kHz first", partial(P.resample_to, target=8000)),
    ("wall", "wall2000", "Low-pass 2 kHz, 12 dB/oct", partial(P.wall, fc=2000)),
    ("wall", "wall1000", "Low-pass 1 kHz, 12 dB/oct", partial(P.wall, fc=1000)),
    ("wall", "wall500", "Low-pass 500 Hz, 12 dB/oct", partial(P.wall, fc=500)),
    ("wall", "wall250", "Low-pass 250 Hz, 12 dB/oct", partial(P.wall, fc=250)),
    ("wall", "wall125", "Low-pass 125 Hz, 12 dB/oct", partial(P.wall, fc=125)),
    ("wall + floor", "wall1000-f20", "Low-pass 1 kHz, noise floor 20 dB under", partial(P.wall, fc=1000, floor_snr_db=20)),
    ("wall + floor", "wall500-f20", "Low-pass 500 Hz, noise floor 20 dB under", partial(P.wall, fc=500, floor_snr_db=20)),
    ("wall + floor", "wall250-f20", "Low-pass 250 Hz, noise floor 20 dB under", partial(P.wall, fc=250, floor_snr_db=20)),
    ("wall + floor", "wall500-f10", "Low-pass 500 Hz, noise floor 10 dB under", partial(P.wall, fc=500, floor_snr_db=10)),
    ("wall + floor", "wall250-f10", "Low-pass 250 Hz, noise floor 10 dB under", partial(P.wall, fc=250, floor_snr_db=10)),
    ("wall + floor", "wall250-24-f10", "Low-pass 250 Hz at 24 dB/oct, noise floor 10 dB under", partial(P.wall, fc=250, order=4, floor_snr_db=10)),
]


def main() -> None:
    shipped = json.loads((RESULTS / "int8.json").read_text())["calibration"]
    t, threshold = shipped["temperature"], shipped["threshold"]
    predictor = Predictor(MODEL_DIR / "noise-kind.int8.onnx")
    clips = [c for c in fsd50k() if c.group == "test" and c.label >= 0]
    y = np.array([c.label for c in clips])
    k = len(CATEGORIES)
    rows = []
    for group, cid, description, transform in CONDITIONS:
        t0 = time.time()
        C.build("robustness_tmp", [(c.key, c.path) for c in clips], transform)
        mel = C.MelCache("robustness_tmp")
        logits, owner = predictor.clip_logits(mel, clips)
        p = pool(logits, owner, len(y), t)
        pred, conf = p.argmax(1), p.max(1)
        c = M.confusion(y, pred, k)
        lo, hi = M.bootstrap(y, pred, k, M.macro_f1, n=500)
        accepted = conf >= threshold
        rows.append({
            "group": group, "id": cid, "description": description,
            "accuracy": M.accuracy(c), "macro_f1": M.macro_f1(c), "macro_f1_ci": [float(lo), float(hi)],
            "recall": dict(zip(CATEGORIES, [float(v) for v in M.prf(c)[1]])),
            "coverage": float(accepted.mean()),
            "accuracy_when_answering": float((pred[accepted] == y[accepted]).mean()) if accepted.any() else None,
            "confident_errors": int((accepted & (pred != y)).sum()),
            "ece": M.ece(conf, pred == y),
            "predicted_share": dict(zip(CATEGORIES, [float(v) for v in np.bincount(pred, minlength=k) / len(pred)])),
        })
        r = rows[-1]
        print(f"{cid:16s} acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.4f} coverage {r['coverage']:.3f} "
              f"acc-when-answering {r['accuracy_when_answering'] or float('nan'):.4f} ({time.time() - t0:.0f} s)", flush=True)
    for suffix in ("mel.f32", "index.json"):
        (CACHE_ROOT / f"robustness_tmp.{suffix}").unlink(missing_ok=True)
    (RESULTS / "robustness.json").write_text(json.dumps({"clips": len(clips), "temperature": t, "threshold": threshold, "conditions": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
