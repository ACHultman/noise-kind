"""Waveform perturbations for the robustness tests. Each takes and returns (samples, sample_rate).

These act on the real waveform at its native rate, before the front end. They are simulations
built from filters and synthetic noise. None of them is a recording made with a phone.
"""

from __future__ import annotations

import zlib
from math import gcd

import numpy as np
from scipy import signal


def _rng(x: np.ndarray) -> np.random.Generator:
    """A generator seeded by the clip's own samples, so each clip always gets the same noise."""
    return np.random.default_rng(zlib.crc32(np.ascontiguousarray(x[:4096]).tobytes()) + len(x))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2) + 1e-30))


def identity(x, sr):
    return x, sr


def highpass(x, sr, fc: float, order: int = 2):
    return signal.sosfilt(signal.butter(order, fc, "highpass", fs=sr, output="sos"), x), sr


def lowpass(x, sr, fc: float, order: int = 2):
    if fc >= 0.49 * sr:
        return x, sr
    return signal.sosfilt(signal.butter(order, fc, "lowpass", fs=sr, output="sos"), x), sr


def phone_band(x, sr, lo: float = 200.0, hi: float = 6000.0):
    """A small-microphone response: 12 dB/octave roll-off under `lo`, 24 dB/octave above `hi`."""
    x, _ = highpass(x, sr, lo, 2)
    return lowpass(x, sr, hi, 4)


def gain(x, sr, db: float):
    return x * 10 ** (db / 20), sr


def gain_step(x, sr, db: float):
    """The gain jumps by `db` halfway through, as when a phone's level control reacts late."""
    y = x.copy()
    y[len(y) // 2 :] *= 10 ** (db / 20)
    return y, sr


def agc(x, sr, tau: float = 0.1, limit_db: float = 30.0):
    """Automatic gain control: gain follows 1 / RMS with time constant `tau`, within +/- limit_db."""
    a = np.exp(-1.0 / (tau * sr))
    env = np.sqrt(signal.lfilter([1 - a], [1, -a], x**2) + 1e-12)
    g = np.clip(_rms(x) / env, 10 ** (-limit_db / 20), 10 ** (limit_db / 20))
    return x * g, sr


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    y = np.fft.irfft(spectrum / np.sqrt(f), n)
    return y / _rms(y)


def room_noise(x, sr, snr_db: float):
    """Add pink noise at the given signal-to-noise ratio (clip RMS over noise RMS)."""
    return x + pink_noise(len(x), _rng(x)) * _rms(x) * 10 ** (-snr_db / 20), sr


def clip(x, sr, over_db: float):
    """Drive the clip's peak `over_db` past full scale and hard-clip."""
    peak = float(np.abs(x).max()) or 1.0
    return np.clip(x / peak * 10 ** (over_db / 20), -1.0, 1.0), sr


def resample_to(x, sr, target: int):
    """Convert to another sample rate with SciPy's resampler, standing in for a browser's or an OS's."""
    if target == sr:
        return x, sr
    g = gcd(sr, target)
    return signal.resample_poly(x, target // g, sr // g), target


def wall(x, sr, fc: float, order: int = 2, floor_snr_db: float | None = None):
    """Through a wall: low-pass at `fc`, then optionally a pink noise floor under what is left."""
    y, _ = lowpass(x, sr, fc, order)
    if floor_snr_db is not None:
        y, _ = room_noise(y, sr, floor_snr_db)
    return y, sr
