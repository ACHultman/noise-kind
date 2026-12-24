"""A cache of mel power per clip, so training does not redo the front end every epoch.

One flat float32 file of (frames, N_MELS) rows per dataset and a JSON index of
[offset, frames] per clip. The values are frontend.mel_power(tile(resample(x))),
so any window cut from the cache equals the reference front end on that window.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import frontend as F
from .audio import load_audio
from .paths import CACHE_ROOT

Transform = Callable[[np.ndarray, int], tuple[np.ndarray, int]]


def clip_mel(path: Path, transform: Transform | None = None) -> np.ndarray:
    x, sr = load_audio(path)
    if transform is not None:
        x, sr = transform(x, sr)
    return F.mel_power(F.tile_to_window(F.resample(x, sr))).astype(np.float32)


def _work(args: tuple[str, Transform | None]) -> np.ndarray:
    return clip_mel(Path(args[0]), args[1])


def build(name: str, items: list[tuple[str, Path]], transform: Transform | None = None, workers: int = 14) -> None:
    """Extract every clip and write <name>.mel.f32 and <name>.index.json."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    index: dict[str, list[int]] = {}
    offset = 0
    with (CACHE_ROOT / f"{name}.mel.f32.tmp").open("wb") as f, ProcessPoolExecutor(workers) as pool:
        jobs = [(str(p), transform) for _, p in items]
        for (key, _), mel in zip(items, pool.map(_work, jobs, chunksize=16)):
            f.write(mel.tobytes())
            index[key] = [offset, len(mel)]
            offset += len(mel)
    (CACHE_ROOT / f"{name}.mel.f32.tmp").rename(CACHE_ROOT / f"{name}.mel.f32")
    (CACHE_ROOT / f"{name}.index.json").write_text(json.dumps(index))


class MelCache:
    def __init__(self, name: str, in_memory: bool = True):
        self.index: dict[str, list[int]] = json.loads((CACHE_ROOT / f"{name}.index.json").read_text())
        path = CACHE_ROOT / f"{name}.mel.f32"
        if in_memory:
            self.data = np.fromfile(path, dtype=np.float32).reshape(-1, F.N_MELS)
        else:
            self.data = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, F.N_MELS)

    def frames(self, key: str) -> int:
        return self.index[key][1]

    def mel(self, key: str) -> np.ndarray:
        o, n = self.index[key]
        return self.data[o : o + n]

    def windows(self, key: str) -> np.ndarray:
        """Reference log-mel windows for a clip: (W, N_MELS, FRAMES) float32."""
        return F.log_mel_windows_from_mel(self.mel(key))
