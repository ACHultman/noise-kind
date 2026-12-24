"""Reading audio files into mono float64."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Mono float64 in [-1, 1) and the file's sample rate. Channels are averaged."""
    try:
        x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    except sf.LibsndfileError:
        # A few UrbanSound8K files use codecs libsndfile does not read.
        sr = int(
            subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(path)],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
        )
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f64le", "-ac", "1", "-"], check=True, capture_output=True
        ).stdout
        return np.frombuffer(raw, dtype="<f8").copy(), sr
    return x.mean(axis=1), int(sr)
