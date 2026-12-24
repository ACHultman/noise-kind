"""Reference implementation of the audio front end described in spec/frontend.md.

This is the only feature extractor used for training and evaluation. The browser
implementation in packages/noise-kind/src/frontend.ts follows the same spec and is
tested against fixtures produced by this file.

Everything is computed in float64. The final log-mel window is cast to float32.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import upfirdn

SPEC = json.loads((Path(__file__).resolve().parent.parent / "spec" / "frontend.json").read_text())

SR: int = SPEC["sample_rate"]
N_FFT: int = SPEC["frame_length"]
HOP: int = SPEC["hop_length"]
N_MELS: int = SPEC["n_mels"]
F_MIN: float = SPEC["f_min"]
F_MAX: float = SPEC["f_max"]
FRAMES: int = SPEC["frames_per_window"]
WINDOW_SAMPLES: int = SPEC["window_samples"]
WINDOW_HOP: int = SPEC["window_hop_frames"]
LOG_FLOOR: float = SPEC["log_floor"]
MEAN_FLOOR: float = SPEC["mean_floor"]
SILENCE: float = SPEC["silence_mean_mel_power"]
ZERO_CROSSINGS: int = SPEC["resampler"]["zero_crossings"]
ROLLOFF: float = SPEC["resampler"]["rolloff"]
BH4 = SPEC["resampler"]["window_coefficients"]

assert WINDOW_SAMPLES == N_FFT + (FRAMES - 1) * HOP


@lru_cache(maxsize=16)
def resample_filter(sr_in: int) -> tuple[np.ndarray, int, int]:
    """Prototype low-pass h[-H..H] for sr_in -> SR, with (L, M) the up and down factors."""
    g = math.gcd(sr_in, SR)
    up, down = SR // g, sr_in // g
    scale = max(up, down)
    half = ZERO_CROSSINGS * scale
    n = np.arange(-half, half + 1, dtype=np.float64)
    t = ROLLOFF * n / scale
    sinc = np.ones_like(t)
    nz = t != 0
    sinc[nz] = np.sin(np.pi * t[nz]) / (np.pi * t[nz])
    p = (n + half) / (2 * half)
    a0, a1, a2, a3 = BH4
    w = a0 - a1 * np.cos(2 * np.pi * p) + a2 * np.cos(4 * np.pi * p) - a3 * np.cos(6 * np.pi * p)
    h = up * (ROLLOFF / scale) * sinc * w
    return h, up, down


def resample(x: np.ndarray, sr_in: int) -> np.ndarray:
    """Polyphase resampling to SR. y[k] = sum_n x[n] h[k*M - n*L], zero outside x.

    Applied even when sr_in == SR, so every input sees the same low-pass.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("expected mono samples")
    h, up, down = resample_filter(int(sr_in))
    half = (len(h) - 1) // 2
    n_out = -(-len(x) * up // down)
    if n_out == 0:
        return np.zeros(0)
    pad = (-half) % down
    hp = np.concatenate([np.zeros(pad), h])
    skip = (half + pad) // down
    y = upfirdn(hp, x, up, down)
    y = y[skip : skip + n_out]
    if len(y) < n_out:
        y = np.concatenate([y, np.zeros(n_out - len(y))])
    return y


def resample_direct(x: np.ndarray, sr_in: int) -> np.ndarray:
    """The defining sum, written out. Slow. Used only by tests."""
    x = np.asarray(x, dtype=np.float64)
    h, up, down = resample_filter(int(sr_in))
    half = (len(h) - 1) // 2
    n_out = -(-len(x) * up // down)
    y = np.zeros(n_out)
    for k in range(n_out):
        c = k * down
        n_lo = max(0, -(-(c - half) // up))
        n_hi = min(len(x) - 1, (c + half) // up)
        acc = 0.0
        for n in range(n_lo, n_hi + 1):
            acc += x[n] * h[c - n * up + half]
        y[k] = acc
    return y


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


@lru_cache(maxsize=1)
def mel_filterbank() -> np.ndarray:
    """(N_MELS, N_FFT/2+1) triangular filters, peak 1, HTK mel scale."""
    freqs = np.arange(N_FFT // 2 + 1, dtype=np.float64) * SR / N_FFT
    lo, hi = hz_to_mel(F_MIN), hz_to_mel(F_MAX)
    edges = mel_to_hz(lo + np.arange(N_MELS + 2, dtype=np.float64) * (hi - lo) / (N_MELS + 1))
    fb = np.zeros((N_MELS, len(freqs)))
    for j in range(N_MELS):
        rise = (freqs - edges[j]) / (edges[j + 1] - edges[j])
        fall = (edges[j + 2] - freqs) / (edges[j + 2] - edges[j + 1])
        fb[j] = np.maximum(0.0, np.minimum(rise, fall))
    return fb


@lru_cache(maxsize=1)
def frame_window() -> np.ndarray:
    n = np.arange(N_FFT, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)


def tile_to_window(y: np.ndarray) -> np.ndarray:
    """Clips shorter than one window are repeated end to end until they fill one."""
    if len(y) == 0:
        return np.zeros(WINDOW_SAMPLES)
    if len(y) >= WINDOW_SAMPLES:
        return y
    reps = -(-WINDOW_SAMPLES // len(y))
    return np.tile(y, reps)[:WINDOW_SAMPLES]


def mel_power(y: np.ndarray) -> np.ndarray:
    """(T, N_MELS) mel power for a 16 kHz signal. No padding; T = 1 + (len - N_FFT) // HOP."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < N_FFT:
        return np.zeros((0, N_MELS))
    t = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(t)[:, None]
    frames = y[idx] * frame_window()[None, :]
    spec = np.fft.rfft(frames, axis=1)
    power = spec.real**2 + spec.imag**2
    return power @ mel_filterbank().T


def window_starts(n_frames: int) -> list[int]:
    """Frame offsets of the analysis windows for a clip of n_frames (>= FRAMES)."""
    last = n_frames - FRAMES
    starts = list(range(0, last + 1, WINDOW_HOP))
    if starts[-1] != last:
        starts.append(last)
    return starts


def log_mel_window(mel: np.ndarray) -> np.ndarray:
    """(FRAMES, N_MELS) mel power -> (N_MELS, FRAMES) float32 gain-normalised log-mel."""
    assert mel.shape == (FRAMES, N_MELS), mel.shape
    mel = np.asarray(mel, dtype=np.float64)
    mean = max(float(mel.mean()), MEAN_FLOOR)
    return np.log(mel / mean + LOG_FLOOR).T.astype(np.float32)


def log_mel_windows_from_mel(mel: np.ndarray) -> np.ndarray:
    """(T, N_MELS) -> (W, N_MELS, FRAMES) float32.

    Windows whose mean mel power is below SILENCE (about -80 dBFS of white noise)
    are left out: after gain normalisation they would be amplified nothing. If
    every window is silent they are all kept, and the caller should not trust them.
    """
    starts = window_starts(len(mel))
    loud = [s for s in starts if float(np.asarray(mel[s : s + FRAMES], dtype=np.float64).mean()) >= SILENCE]
    return np.stack([log_mel_window(mel[s : s + FRAMES]) for s in (loud or starts)])


def all_silent(mel: np.ndarray) -> bool:
    return all(float(np.asarray(mel[s : s + FRAMES], dtype=np.float64).mean()) < SILENCE for s in window_starts(len(mel)))


def features(x: np.ndarray, sr_in: int) -> np.ndarray:
    """Samples at any rate -> (W, N_MELS, FRAMES) float32. The whole front end."""
    y = tile_to_window(resample(x, sr_in))
    return log_mel_windows_from_mel(mel_power(y))
