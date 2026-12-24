"""Manifests as lists of clips, and where each clip's audio is."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .paths import ESC_DIR, FSD_ROOT, MANIFESTS, US8K_DIR
from .taxonomy import CATEGORIES


@dataclass(frozen=True)
class Clip:
    key: str
    path: Path
    label: int  # index into CATEGORIES, or -1 if the clip is not used
    group: str  # split (FSD50K) or fold (ESC-50, UrbanSound8K)
    fit: bool = False
    calibration: bool = False
    licence: str = ""
    source_label: str = ""
    external: bool = False  # FSD50K clip that is also the source of an ESC-50 or UrbanSound8K clip
    uploader: str = ""


def _label(row: dict) -> int:
    return CATEGORIES.index(row["category"]) if row["status"] == "use" else -1


def fsd50k() -> list[Clip]:
    out = []
    for r in csv.DictReader((MANIFESTS / "fsd50k.csv").open()):
        part = "eval" if r["split"] == "test" else "dev"
        out.append(
            Clip(
                key=r["clip_id"],
                path=FSD_ROOT / f"FSD50K.{part}_audio" / f"{r['clip_id']}.wav",
                label=_label(r),
                group=r["split"],
                fit=r["fit"] == "1",
                calibration=r["calibration"] == "1",
                licence=r["licence"],
                source_label=r["labels"],
                external=r["in_external_test"] == "1",
                uploader=r["uploader"],
            )
        )
    return out


def esc50() -> list[Clip]:
    return [
        Clip(key=r["filename"], path=ESC_DIR / "audio" / r["filename"], label=_label(r), group=r["fold"], source_label=r["source_label"])
        for r in csv.DictReader((MANIFESTS / "esc50.csv").open())
    ]


def urbansound8k() -> list[Clip]:
    return [
        Clip(
            key=r["filename"],
            path=US8K_DIR / "audio" / f"fold{r['fold']}" / r["filename"],
            label=_label(r),
            group=r["fold"],
            source_label=r["source_label"],
            licence=r["salience"],  # UrbanSound8K's foreground/background flag, carried in this field
        )
        for r in csv.DictReader((MANIFESTS / "urbansound8k.csv").open())
    ]


DATASETS = {"fsd50k": fsd50k, "esc50": esc50, "urbansound8k": urbansound8k}
