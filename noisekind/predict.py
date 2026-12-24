"""Clip-level prediction with a trained network, through the reference windows."""

from __future__ import annotations

import numpy as np
import torch

from .cache import MelCache
from .datasets import Clip
from .model import NoiseKindNet


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path: str, dev: torch.device | None = None) -> NoiseKindNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = NoiseKindNet(width=ck["width"])
    model.load_state_dict(ck["state"])
    return model.eval().to(dev or device())


@torch.no_grad()
def window_logits(model: NoiseKindNet, windows: np.ndarray, batch: int = 1024) -> np.ndarray:
    """(W, N_MELS, FRAMES) -> (W, classes) logits."""
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(windows[i : i + batch]).unsqueeze(1).to(dev)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def clip_windows(cache: MelCache, clips: list[Clip]) -> tuple[np.ndarray, np.ndarray]:
    """All reference windows of the clips, and for each window the index of its clip."""
    parts, owner = [], []
    for i, c in enumerate(clips):
        w = cache.windows(c.key)
        parts.append(w)
        owner.append(np.full(len(w), i))
    return np.concatenate(parts), np.concatenate(owner)


def clip_logits(model: NoiseKindNet, cache: MelCache, clips: list[Clip]) -> tuple[np.ndarray, np.ndarray]:
    """Per-window logits and window owners. Clip probability is the mean of window probabilities."""
    windows, owner = clip_windows(cache, clips)
    return window_logits(model, windows), owner


def pool(logits: np.ndarray, owner: np.ndarray, n_clips: int, temperature: float = 1.0) -> np.ndarray:
    """Mean over each clip's windows of softmax(logits / T). (n_clips, classes)."""
    from .metrics import softmax

    p = softmax(logits.astype(np.float64), temperature)
    out = np.zeros((n_clips, p.shape[1]))
    np.add.at(out, owner, p)
    return out / np.bincount(owner, minlength=n_clips)[:, None]
