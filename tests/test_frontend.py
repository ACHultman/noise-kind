"""The front end against its spec, and against the committed fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from noisekind import frontend as F

FIXTURES = Path(__file__).parent / "fixtures" / "frontend"
INDEX = json.loads((FIXTURES / "index.json").read_text())


def pcm(name: str) -> np.ndarray:
    return np.frombuffer((FIXTURES / f"{name}.pcm16").read_bytes(), dtype="<i2").astype(np.float64) / 32768.0


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 32000, 44100, 48000, 96000])
def test_fast_resampler_equals_the_defining_sum(sr):
    x = np.random.default_rng(sr).standard_normal(900)
    assert np.abs(F.resample(x, sr) - F.resample_direct(x, sr)).max() < 1e-12


@pytest.mark.parametrize("sr", [22050, 44100, 48000, 96000])
def test_resampler_passband_and_stopband(sr):
    t = np.arange(sr) / sr

    def level(f0: float) -> float:
        y = F.resample(np.sin(2 * np.pi * f0 * t), sr)[2000:-2000]
        return 20 * np.log10(np.sqrt(2 * np.mean(y**2)) + 1e-12)

    for f0 in (50, 1000, 4000, 6500):
        assert abs(level(f0)) < 0.01, f0
    assert abs(level(7000)) < 0.2
    # Anything that would alias into the mel range (below 7 kHz) is at least 100 dB down.
    for f0 in (9000, 10000, 12000):
        if f0 < sr / 2:
            assert level(f0) < -100, f0


def test_resampler_is_identity_shaped_at_16k():
    x = np.random.default_rng(1).standard_normal(4000)
    assert len(F.resample(x, 16000)) == 4000


def test_output_length_is_ceil():
    for sr, n in [(44100, 44100), (48000, 100), (44100, 1), (8000, 77), (22050, 12345)]:
        assert len(F.resample(np.zeros(n), sr)) == -(-n * 16000 // sr)


def test_mel_filterbank_has_no_empty_or_degenerate_filter():
    fb = F.mel_filterbank()
    assert fb.shape == (64, 513)
    assert (fb.sum(1) > 1.0).all()
    assert (fb >= 0).all() and fb.max() <= 1.0
    freqs = np.arange(513) * 16000 / 1024
    assert fb[:, freqs < 40].sum() == 0 and fb[:, freqs > 7000].sum() == 0


def test_window_geometry():
    assert F.WINDOW_SAMPLES == 31424
    assert F.mel_power(np.zeros(F.WINDOW_SAMPLES)).shape == (96, 64)
    assert F.mel_power(np.zeros(F.WINDOW_SAMPLES - 1)).shape == (95, 64)
    assert F.window_starts(96) == [0]
    assert F.window_starts(97) == [0, 1]
    assert F.window_starts(96 + 48) == [0, 48]
    assert F.window_starts(96 + 100) == [0, 48, 96, 100]


def test_gain_invariance():
    """Scaling the input by any constant leaves the features unchanged."""
    x = pcm("white-noise-48k")
    a = F.features(x, 48000)
    for gain_db in (-60, -20, 20):
        b = F.features(x * 10 ** (gain_db / 20), 48000)
        assert np.abs(a - b).max() < 1e-4, gain_db


def test_short_clip_is_tiled():
    x = pcm("short-tone-tiled-48k")
    y = F.resample(x, 48000)
    tiled = F.tile_to_window(y)
    assert len(tiled) == F.WINDOW_SAMPLES
    assert np.array_equal(tiled[len(y) : 2 * len(y)], y)
    assert F.features(x, 48000).shape == (1, 64, 96)


def test_silence_is_finite():
    f = F.features(np.zeros(48000), 48000)
    assert np.isfinite(f).all()
    assert np.allclose(f, np.log(F.LOG_FLOOR))


def test_a_tone_lands_in_the_right_band():
    t = np.arange(16000 * 2) / 16000
    f = F.features(np.sin(2 * np.pi * 1000 * t), 16000)[0]
    from noisekind.augment import band_centres

    assert abs(band_centres()[f.mean(1).argmax()] - 1000) < 60


@pytest.mark.parametrize("case", INDEX, ids=lambda c: c["name"])
def test_fixtures_are_current(case):
    """The committed fixtures are what this code produces. The TypeScript suite reads the same files."""
    x = pcm(case["name"])
    want = np.frombuffer((FIXTURES / f"{case['name']}.features.f32").read_bytes(), dtype="<f4")
    got = F.features(x, case["sample_rate"])
    assert got.shape[0] == case["windows"]
    assert np.abs(got.ravel() - want).max() <= 1e-6


def test_cached_windows_equal_the_front_end():
    """A window cut from cached float32 mel power is the reference window, to the stated tolerance."""
    x = pcm("quiet-long-32k")
    mel = F.mel_power(F.tile_to_window(F.resample(x, 32000))).astype(np.float32)
    assert np.abs(F.log_mel_windows_from_mel(mel) - F.features(x, 32000)).max() <= 1e-4
