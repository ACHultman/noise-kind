"""One interface over a PyTorch checkpoint and an ONNX file, so the same evaluation runs on both."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .cache import MelCache
from .datasets import Clip
from .predict import clip_windows


class Predictor:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.suffix == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self.session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
            self.model = None
        else:
            from .predict import load_model

            self.model = load_model(str(self.path))

    def window_logits(self, windows: np.ndarray, batch: int = 512) -> np.ndarray:
        if self.model is not None:
            from .predict import window_logits

            return window_logits(self.model, windows)
        out = []
        for i in range(0, len(windows), batch):
            out.append(self.session.run(None, {"log_mel": windows[i : i + batch, None]})[0])
        return np.concatenate(out)

    def clip_logits(self, cache: MelCache, clips: list[Clip]) -> tuple[np.ndarray, np.ndarray]:
        windows, owner = clip_windows(cache, clips)
        return self.window_logits(windows), owner
