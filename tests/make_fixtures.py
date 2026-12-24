"""Write the front-end parity fixtures used by both test suites.

Waveforms are stored as 16-bit PCM so both sides decode exactly the same
float values (int16 / 32768). Expected features come from noisekind.frontend.

    uv run python tests/make_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from noisekind import frontend as F

OUT = Path(__file__).resolve().parent / "fixtures" / "frontend"


def cases() -> list[tuple[str, int, np.ndarray]]:
    rng = np.random.default_rng(20261224)

    def t(sr: int, seconds: float) -> np.ndarray:
        return np.arange(int(sr * seconds)) / sr

    out = []
    x = 0.3 * rng.standard_normal(int(48000 * 2.2))
    out.append(("white-noise-48k", 48000, x))
    tt = t(44100, 2.5)
    out.append(("chirp-44k1", 44100, 0.5 * np.sin(2 * np.pi * (30 * tt + (9000 - 30) / (2 * 2.5) * tt**2))))
    tt = t(16000, 3.3)
    out.append(("bass-plus-hiss-16k", 16000, 0.4 * np.sin(2 * np.pi * 55 * tt) + 0.002 * rng.standard_normal(len(tt))))
    x = np.zeros(int(22050 * 2.0))
    x[:: 22050 // 4] = 0.9
    out.append(("clicks-22k05", 22050, x + 1e-4 * rng.standard_normal(len(x))))
    tt = t(48000, 0.4)
    out.append(("short-tone-tiled-48k", 48000, 0.2 * np.sin(2 * np.pi * 1000 * tt) * np.hanning(len(tt))))
    tt = t(96000, 2.1)
    out.append(("clipped-96k", 96000, np.clip(1.8 * np.sin(2 * np.pi * 440 * tt) + 0.3 * rng.standard_normal(len(tt)), -1, 1)))
    tt = t(8000, 2.4)
    out.append(("telephone-8k", 8000, 0.25 * np.sin(2 * np.pi * 300 * tt) * (1 + np.sin(2 * np.pi * 3 * tt)) / 2))
    tt = t(32000, 6.0)
    out.append(("quiet-long-32k", 32000, 0.001 * rng.standard_normal(len(tt)) * (1 + np.sin(2 * np.pi * 0.5 * tt))))
    out.append(("silence-48k", 48000, np.zeros(48000 * 2)))
    tt = t(44100, 5.0)
    x = 0.3 * np.sin(2 * np.pi * 700 * tt) * (tt < 1.2)
    out.append(("event-then-digital-silence-44k1", 44100, x))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for name, sr, x in cases():
        pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
        x16 = pcm.astype(np.float64) / 32768.0
        y = F.resample(x16, sr)
        feats = F.features(x16, sr)
        (OUT / f"{name}.pcm16").write_bytes(pcm.tobytes())
        (OUT / f"{name}.resampled.f32").write_bytes(y.astype("<f4").tobytes())
        (OUT / f"{name}.features.f32").write_bytes(feats.astype("<f4").tobytes())
        index.append({"name": name, "sample_rate": sr, "samples": len(pcm), "resampled": len(y), "windows": int(feats.shape[0]),
                      "all_silent": bool(F.all_silent(F.mel_power(F.tile_to_window(y))))})
    (OUT / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {len(index)} cases to {OUT}")


if __name__ == "__main__":
    main()
