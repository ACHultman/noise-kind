"""Look for leakage between what the model is fitted on and what it is tested on.

    uv run python data/leakage.py

Reads the manifests and, for the acoustic check, the mel cache. Writes
eval/results/leakage.json and data/near_duplicates.csv. build_manifests.py reads the
latter and keeps those clips out of the fit split, so run it again if the file changes.

Checks, in order:
  1. FSD50K ids: train, val and test are disjoint.
  2. FSD50K uploaders: nobody has clips in both dev and test. (Train and val do share
     uploaders; the calibration subset is the part of val that does not.)
  3. ESC-50 and UrbanSound8K: every source recording sits in exactly one fold.
  4. Across datasets: all three are cut from Freesound. An FSD50K dev clip whose Freesound
     id is the source of an ESC-50 or UrbanSound8K clip is kept out of the fit split.
  5. Identical files: no audio file used for fitting has the same SHA-256 as a test file.
  6. Near-identical audio under different ids (re-uploads, alternate takes of one export):
     nearest fit clip to each test clip by mean log-mel spectrum, same duration.
  7. Licences: every fit clip is CC0 or CC BY.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import frontend as F
from noisekind.paths import MANIFESTS, REPO, RESULTS

# A pair is flagged when the mean log-mel spectra differ by less than this (RMS, natural-log
# units) and the durations agree within one frame. Unrelated clips of one class sit around 0.5 to 2.
NEAR_RMS = 0.05


def read(name: str) -> list[dict]:
    return list(csv.DictReader((MANIFESTS / name).open()))


def folds_per_source(rows: list[dict]) -> dict:
    by_source = defaultdict(set)
    count = Counter()
    for r in rows:
        by_source[r["freesound_id"]].add(r["fold"])
        count[r["freesound_id"]] += 1
    return {
        "clips": len(rows),
        "source_recordings": len(by_source),
        "sources_with_more_than_one_clip": sum(1 for v in count.values() if v > 1),
        "sources_in_more_than_one_fold": sum(1 for v in by_source.values() if len(v) > 1),
    }


def fingerprints(name: str, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from noisekind.cache import MelCache

    cache = MelCache(name, in_memory=False)
    prints = np.zeros((len(keys), F.N_MELS), dtype=np.float32)
    frames = np.zeros(len(keys), dtype=np.int64)
    for i, key in enumerate(keys):
        mel = np.asarray(cache.mel(key), dtype=np.float64)
        prints[i] = np.log(mel.mean(0) / max(mel.mean(), 1e-30) + 1e-5)
        frames[i] = len(mel)
    return prints, frames


def near_duplicates(fit_keys: list[str], tests: dict[str, list[str]]) -> list[dict]:
    a, fa = fingerprints("fsd50k", fit_keys)
    found = []
    for dataset, keys in tests.items():
        b, fb = fingerprints(dataset, keys)
        for i in range(0, len(keys), 512):
            d = np.sqrt(((b[i : i + 512, None, :] - a[None, :, :]) ** 2).mean(-1))
            same_length = np.abs(fb[i : i + 512, None] - fa[None, :]) <= 1
            for ti, fi in zip(*np.nonzero((d < NEAR_RMS) & same_length)):
                found.append({"fit_clip": fit_keys[fi], "test_dataset": dataset, "test_clip": keys[i + ti], "rms_log_mel_difference": round(float(d[ti, fi]), 4)})
    return found


def main() -> None:
    fsd, esc, us8k = read("fsd50k.csv"), read("esc50.csv"), read("urbansound8k.csv")
    out: dict = {}

    ids = {s: {r["clip_id"] for r in fsd if r["split"] == s} for s in ("train", "val", "test")}
    uploaders = {s: {r["uploader"] for r in fsd if r["split"] == s} for s in ("train", "val", "test")}
    shared = uploaders["train"] & uploaders["val"]
    out["fsd50k"] = {
        "clips": {s: len(v) for s, v in ids.items()},
        "ids_in_two_splits": len(ids["train"] & ids["val"]) + len(ids["train"] & ids["test"]) + len(ids["val"] & ids["test"]),
        "uploaders": {s: len(v) for s, v in uploaders.items()},
        "uploaders_in_dev_and_test": len((uploaders["train"] | uploaders["val"]) & uploaders["test"]),
        "uploaders_in_train_and_val": len(shared),
        "val_clips_from_uploaders_also_in_train": sum(1 for r in fsd if r["split"] == "val" and r["uploader"] in shared),
        "calibration_clips": sum(1 for r in fsd if r["calibration"] == "1"),
        "calibration_uploaders_also_in_train": len({r["uploader"] for r in fsd if r["calibration"] == "1"} & uploaders["train"]),
    }

    out["esc50"] = folds_per_source(esc)
    out["urbansound8k"] = folds_per_source(us8k)

    esc_ids, us_ids = {r["freesound_id"] for r in esc}, {r["freesound_id"] for r in us8k}
    dev = ids["train"] | ids["val"]
    fit = [r for r in fsd if r["fit"] == "1"]
    fit_ids = {r["clip_id"] for r in fit}
    out["across_datasets"] = {
        "fsd50k_dev_clips_that_are_esc50_sources": len(dev & esc_ids),
        "fsd50k_dev_clips_that_are_urbansound8k_sources": len(dev & us_ids),
        "fsd50k_dev_clips_excluded_for_this": len(dev & (esc_ids | us_ids)),
        "of_those_still_in_fit": len(fit_ids & (esc_ids | us_ids)),
        "esc50_sources_also_in_urbansound8k": len(esc_ids & us_ids),
        "esc50_clips_whose_uploader_has_fit_clips": sum(1 for r in esc if r["uploader"] and r["uploader"] in {f["uploader"] for f in fit}),
    }

    test_hashes = {r["sha256"] for r in fsd if r["split"] == "test"} | {r["sha256"] for r in esc} | {r["sha256"] for r in us8k}
    out["identical_files"] = {"fit_files_with_a_test_file_checksum": sum(1 for r in fit if r["sha256"] in test_hashes)}

    try:
        found = near_duplicates(
            sorted(fit_ids, key=int),
            {
                "fsd50k": [r["clip_id"] for r in fsd if r["split"] == "test"],
                "esc50": [r["filename"] for r in esc],
                "urbansound8k": [r["filename"] for r in us8k],
            },
        )
        listed_path = REPO / "data" / "near_duplicates.csv"
        already = {r["fit_clip"] for r in csv.DictReader(listed_path.open())} if listed_path.exists() else set()
        out["near_duplicates"] = {
            "threshold_rms_log_mel": NEAR_RMS,
            "pairs_found_among_current_fit_clips": len(found),
            "fit_clips_already_excluded_by_data/near_duplicates.csv": len(already),
        }
        if found:
            rows = sorted({(f["fit_clip"], f["test_dataset"], f["test_clip"], f["rms_log_mel_difference"]) for f in found})
            old = list(csv.reader(listed_path.open()))[1:] if listed_path.exists() else []
            with listed_path.open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["fit_clip", "test_dataset", "test_clip", "rms_log_mel_difference"])
                w.writerows(sorted({tuple(map(str, r)) for r in old} | {tuple(map(str, r)) for r in rows}))
            print(f"{len(found)} near-duplicate pairs written to data/near_duplicates.csv; run build_manifests.py again")
    except FileNotFoundError:
        out["near_duplicates"] = "skipped: no mel cache"

    out["licences_of_fit_clips"] = dict(Counter(r["licence"] for r in fit))
    out["licences_of_all_dev_clips"] = dict(Counter(r["licence"] for r in fsd if r["split"] != "test"))

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "leakage.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
