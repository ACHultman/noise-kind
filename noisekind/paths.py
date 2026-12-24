"""Where things live. Dataset audio and caches stay outside git."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("NOISE_KIND_DATA", REPO / "data" / "raw")).resolve()
CACHE_ROOT = Path(os.environ.get("NOISE_KIND_CACHE", DATA_ROOT / "cache")).resolve()
RUNS_ROOT = Path(os.environ.get("NOISE_KIND_RUNS", DATA_ROOT / "runs")).resolve()
MANIFESTS = REPO / "data" / "manifests"
RESULTS = REPO / "eval" / "results"
FIGURES = REPO / "eval" / "figures"
MODEL_DIR = REPO / "packages" / "noise-kind" / "model"

FSD_ROOT = DATA_ROOT / "fsd50k"
ESC_ROOT = DATA_ROOT / "esc50"
US8K_ROOT = DATA_ROOT / "urbansound8k"
ESC_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC_DIR = ESC_ROOT / f"ESC-50-{ESC_COMMIT}"
US8K_DIR = US8K_ROOT / "UrbanSound8K"
