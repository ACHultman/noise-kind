"""Training-time augmentation, applied to mel power on the training device.

These are mel-domain approximations of things the product will meet: another
sound underneath, a noise floor, a wall (low-pass), a phone microphone
(high-pass), a different tonal balance. They are cheap because they skip the
waveform. The robustness tests in eval/robustness.py do not use them: those
filter, clip and resample real waveforms and run the real front end.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import frontend as F


def band_centres() -> np.ndarray:
    fb = F.mel_filterbank()
    freqs = np.arange(fb.shape[1]) * F.SR / F.N_FFT
    return (fb * freqs).sum(1) / fb.sum(1)


def band_bins() -> np.ndarray:
    return F.mel_filterbank().sum(1)


class Augment:
    def __init__(self, device: torch.device, generator: torch.Generator):
        self.device = device
        self.g = generator
        self.f = torch.tensor(band_centres(), dtype=torch.float32, device=device)
        self.bins = torch.tensor(band_bins(), dtype=torch.float32, device=device)

    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=self.g, device=self.device)

    def uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * self.rand(n, 1, 1)

    def log_uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return torch.exp(self.uniform(n, math.log(lo), math.log(hi)))

    def mel(self, m: torch.Tensor, background: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """m: (B, FRAMES, N_MELS) mel power. Returns augmented mel power and which rows got a background.

        `background` is a batch of windows from 'other' clips. Four times in ten one of them is
        added 3 to 25 dB under the clip. The label does not change: under the labelling rule an
        'other' sound never competes with a target, and under an 'other' clip it is still 'other'.
        """
        b = m.shape[0]
        f = self.f.view(1, 1, -1)
        m = m / m.mean(dim=(1, 2), keepdim=True).clamp_min(1e-30)

        mixed = torch.zeros(b, dtype=torch.bool, device=self.device)
        if background is not None:
            background = background / background.mean(dim=(1, 2), keepdim=True).clamp_min(1e-30)
            mixed = self.rand(b) < 0.4
            m = m + mixed.view(b, 1, 1).float() * 10 ** (-self.uniform(b, 3, 25) / 10) * background

        # A stationary noise floor, white to pink, 0 to 30 dB down.
        slope = self.uniform(b, -6, 0)  # dB per octave
        profile = self.bins.view(1, 1, -1) * (f / 1000.0) ** (slope / 3.0103)
        profile = profile / profile.mean(dim=2, keepdim=True)
        ripple = 1 + torch.randn(m.shape, generator=self.g, device=self.device) / self.bins.view(1, 1, -1).sqrt()
        on = (self.rand(b, 1, 1) < 0.4).float()
        m = m + on * 10 ** (-self.uniform(b, 0, 30) / 10) * profile * ripple.clamp_min(0.05)

        # A wall: low-pass, corner 250 Hz to 4 kHz, 6 to 18 dB per octave.
        fc = self.log_uniform(b, 250, 4000)
        order = torch.randint(1, 4, (b, 1, 1), generator=self.g, device=self.device).float()
        lowpass = 1 / (1 + (f / fc) ** (2 * order))
        on = self.rand(b, 1, 1) < 0.3
        m = torch.where(on, m * lowpass, m)

        # A phone microphone: high-pass, corner 60 to 400 Hz.
        fc = self.log_uniform(b, 60, 400)
        order = torch.randint(1, 3, (b, 1, 1), generator=self.g, device=self.device).float()
        ratio = (f / fc) ** (2 * order)
        on = self.rand(b, 1, 1) < 0.3
        m = torch.where(on, m * ratio / (1 + ratio), m)

        # Tonal balance: a tilt of up to 3 dB per octave either way.
        on = (self.rand(b, 1, 1) < 0.5).float()
        m = m * (f / 1000.0) ** (on * self.uniform(b, -3, 3) / 3.0103)
        return m, mixed

    def mask(self, x: torch.Tensor) -> torch.Tensor:
        """SpecAugment on (B, N_MELS, FRAMES) log-mel: one band of mels and one of frames set to the mean."""
        b, n_mels, frames = x.shape
        fill = x.mean(dim=(1, 2), keepdim=True)
        w = (self.rand(b) * 10).long()
        s = (self.rand(b) * (n_mels - w)).long()
        j = torch.arange(n_mels, device=self.device).view(1, -1)
        mel_mask = ((j >= s.view(-1, 1)) & (j < (s + w).view(-1, 1))).unsqueeze(2)
        w = (self.rand(b) * 16).long()
        s = (self.rand(b) * (frames - w)).long()
        t = torch.arange(frames, device=self.device).view(1, -1)
        time_mask = ((t >= s.view(-1, 1)) & (t < (s + w).view(-1, 1))).unsqueeze(1)
        return torch.where(mel_mask | time_mask, fill, x)


def log_normalise(m: torch.Tensor) -> torch.Tensor:
    """The front end's last step in float32 torch: (B, FRAMES, N_MELS) -> (B, N_MELS, FRAMES)."""
    mean = m.mean(dim=(1, 2), keepdim=True).clamp_min(F.MEAN_FLOOR)
    return torch.log(m / mean + F.LOG_FLOOR).transpose(1, 2)
