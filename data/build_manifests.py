"""Build data/manifests/*.csv from the datasets' own metadata and data/taxonomy.json.

    uv run python data/build_manifests.py

The manifests are committed. They list every clip, its official split or fold, the
category it maps to, its licence, whether it may be used to fit the model, and the
SHA-256 of its audio file. No audio is committed.

A clip is used for fitting (training, early stopping, calibration, threshold) only if
  - it is in FSD50K's official dev set,
  - its own licence is CC0 or CC BY,
  - its labels map to exactly one category,
  - its Freesound id is not the source of any ESC-50 or UrbanSound8K clip, and
  - data/leakage.py did not find it acoustically identical to a test clip (data/near_duplicates.csv).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind.paths import ESC_DIR, FSD_ROOT, MANIFESTS, US8K_DIR
from noisekind.taxonomy import categorise, label_map

LICENCES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
    "http://creativecommons.org/licenses/by-nc/3.0/": "CC-BY-NC-3.0",
    "http://creativecommons.org/licenses/sampling+/1.0/": "CC-Sampling+-1.0",
}
FIT_LICENCES = {"CC0-1.0", "CC-BY-3.0"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_all(paths: list[Path]) -> list[str]:
    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(sha256, paths))


def write(name: str, rows: list[dict]) -> None:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    with (MANIFESTS / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def esc50() -> list[dict]:
    mapping = label_map("esc50")
    credit = {}
    pattern = re.compile(r"- \[(\d-\d+-[A-Z])\.ogg\]: .*\(http://www\.freesound\.org/people/(.+?)/sounds/(\d+)/\) by .* \[(.+?)\]\s*$")
    for line in (ESC_DIR / "LICENSE").read_text().splitlines():
        m = pattern.match(line)
        if m:
            credit[m.group(1)] = (m.group(2), m.group(4))
    rows = []
    for r in csv.DictReader((ESC_DIR / "meta" / "esc50.csv").open()):
        category, status = categorise([r["category"]], mapping)
        uploader, licence = credit.get(r["filename"].rsplit("-", 1)[0], ("", ""))
        rows.append(
            {
                "filename": r["filename"],
                "fold": r["fold"],
                "source_label": r["category"],
                "category": category,
                "status": status,
                "freesound_id": r["src_file"],
                "uploader": uploader,
                "clip_licence": licence,
            }
        )
    for row, h in zip(rows, hash_all([ESC_DIR / "audio" / r["filename"] for r in rows])):
        row["sha256"] = h
    return rows


def urbansound8k() -> list[dict]:
    mapping = label_map("urbansound8k")
    rows = []
    for r in csv.DictReader((US8K_DIR / "metadata" / "UrbanSound8K.csv").open()):
        category, status = categorise([r["class"]], mapping)
        rows.append(
            {
                "filename": r["slice_file_name"],
                "fold": r["fold"],
                "salience": {"1": "foreground", "2": "background"}[r["salience"]],
                "source_label": r["class"],
                "category": category,
                "status": status,
                "freesound_id": r["fsID"],
                "start": r["start"],
                "end": r["end"],
            }
        )
    paths = [US8K_DIR / "audio" / f"fold{r['fold']}" / r["filename"] for r in rows]
    for row, h in zip(rows, hash_all(paths)):
        row["sha256"] = h
    return rows


def near_duplicate_ids() -> set[str]:
    """Fit clips that data/leakage.py found to be acoustically the same as a test clip."""
    path = MANIFESTS.parent / "near_duplicates.csv"
    return {r["fit_clip"] for r in csv.DictReader(path.open())} if path.exists() else set()


def fsd50k(external_ids: set[str]) -> list[dict]:
    mapping = label_map("fsd50k")
    near = near_duplicate_ids()
    ratings = json.loads((FSD_ROOT / "FSD50K.metadata" / "pp_pnp_ratings_FSD50K.json").read_text())
    rows = []
    for part in ("dev", "eval"):
        info = json.loads((FSD_ROOT / "FSD50K.metadata" / f"{part}_clips_info_FSD50K.json").read_text())
        collection = {}
        for r in csv.DictReader((FSD_ROOT / "FSD50K.metadata" / "collection" / f"collection_{part}.csv").open()):
            names = [x for x in r["labels"].split(",") if x]
            collection[r["fname"]] = (names, dict(zip(names, r["mids"].split(","))))
        for r in csv.DictReader((FSD_ROOT / "FSD50K.ground_truth" / f"{part}.csv").open()):
            cid = r["fname"]
            labels, mids = collection[cid]
            if not labels:
                labels = r["labels"].split(",")
                mids = dict(zip(labels, r["mids"].split(",")))
            # A label is predominant when more raters said "present and predominant" (1.0)
            # than "present but not predominant" (0.5). Labels nobody rated are not.
            votes = {label: ratings.get(cid, {}).get(mids[label], []) for label in labels}
            main = {label for label, v in votes.items() if v.count(1.0) > v.count(0.5)}
            category, status = categorise(labels, mapping, main)
            licence = LICENCES[info[cid]["license"]]
            split = r.get("split") or "test"
            rows.append(
                {
                    "clip_id": cid,
                    "split": split,
                    "category": category,
                    "status": status,
                    "licence": licence,
                    "uploader": info[cid]["uploader"],
                    "in_external_test": int(cid in external_ids),
                    "near_duplicate_of_test": int(cid in near),
                    "fit": int(split != "test" and status == "use" and licence in FIT_LICENCES and cid not in external_ids and cid not in near),
                    "labels": "|".join(labels),
                    "predominant": "|".join(label for label in labels if label in main),
                }
            )
    train_uploaders = {r["uploader"] for r in rows if r["split"] == "train"}
    paths = []
    for r in rows:
        # Validation clips from uploaders with nothing in train: used for calibration and the threshold.
        r["calibration"] = int(r["split"] == "val" and r["fit"] == 1 and r["uploader"] not in train_uploaders)
        part = "eval" if r["split"] == "test" else "dev"
        paths.append(FSD_ROOT / f"FSD50K.{part}_audio" / f"{r['clip_id']}.wav")
    for row, h in zip(rows, hash_all(paths)):
        row["sha256"] = h
    return rows


def attribution(rows: list[dict]) -> None:
    """Credit for every CC BY clip the model was fitted on. CC0 clips are listed too, as thanks."""
    fit = [r for r in rows if r["fit"] == 1]
    with (MANIFESTS / "ATTRIBUTION.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["freesound_id", "uploader", "licence", "url"])
        for r in sorted(fit, key=lambda r: int(r["clip_id"])):
            w.writerow([r["clip_id"], r["uploader"], r["licence"], f"https://freesound.org/s/{r['clip_id']}/"])
    print(f"ATTRIBUTION.csv: {len(fit)} clips")


def main() -> None:
    esc = esc50()
    us8k = urbansound8k()
    write("esc50.csv", esc)
    write("urbansound8k.csv", us8k)
    external = {r["freesound_id"] for r in esc} | {r["freesound_id"] for r in us8k}
    fsd = fsd50k(external)
    write("fsd50k.csv", fsd)
    attribution(fsd)


if __name__ == "__main__":
    main()
