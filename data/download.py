"""Download the datasets, verify every archive against data/sources.json, and unpack.

    uv run python data/download.py              # all three, about 31 GB of archives
    uv run python data/download.py esc50        # one of them
    uv run python data/download.py --verify     # checksum what is already there, fetch nothing

Archives go to $NOISE_KIND_DATA/archives (default data/raw/archives, which git ignores).
A file whose checksum does not match is refused, not unpacked. Standard library only,
plus the `zip`, `unzip` and `tar` commands for the split FSD50K archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind.paths import DATA_ROOT, ESC_DIR, ESC_ROOT, FSD_ROOT, REPO, US8K_DIR, US8K_ROOT

SOURCES = json.loads((REPO / "data" / "sources.json").read_text())
ARCHIVES = DATA_ROOT / "archives"


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, spec: dict) -> bool:
    if not path.exists() or path.stat().st_size != spec["bytes"]:
        return False
    algo = "sha256" if "sha256" in spec else "md5"
    return digest(path, algo) == spec[algo]


def fetch(url: str, path: Path, expected: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    have = path.stat().st_size if path.exists() else 0
    if have >= expected:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r, path.open("ab" if have and r.status == 206 else "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)


def get(name: str, verify_only: bool) -> list[Path]:
    src = SOURCES[name]
    paths = []
    for spec in src["files"]:
        path = ARCHIVES / name / spec.get("save_as", spec["name"])
        if not verify(path, spec):
            if verify_only:
                raise SystemExit(f"{path}: missing or checksum mismatch")
            print(f"fetching {spec['name']} ({spec['bytes'] / 1e9:.2f} GB)", flush=True)
            fetch(src["base_url"] + spec["name"], path, spec["bytes"])
            if not verify(path, spec):
                raise SystemExit(f"{path}: checksum mismatch after download; refusing to unpack")
        print(f"ok  {path.name}", flush=True)
        paths.append(path)
    return paths


def run(*cmd: str, cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def unpack_fsd50k() -> None:
    a = ARCHIVES / "fsd50k"
    FSD_ROOT.mkdir(parents=True, exist_ok=True)
    for small in ("ground_truth", "metadata", "doc"):
        if not (FSD_ROOT / f"FSD50K.{small}").exists():
            run("unzip", "-oq", str(a / f"FSD50K.{small}.zip"), cwd=FSD_ROOT)
    for part in ("dev_audio", "eval_audio"):
        if (FSD_ROOT / f"FSD50K.{part}").exists():
            continue
        joined = a / f"{part}.unsplit.zip"
        run("zip", "-q", "-s", "0", f"FSD50K.{part}.zip", "--out", joined.name, cwd=a)
        run("unzip", "-oq", str(joined), cwd=FSD_ROOT)
        joined.unlink()


def unpack_esc50() -> None:
    if not ESC_DIR.exists():
        ESC_ROOT.mkdir(parents=True, exist_ok=True)
        run("unzip", "-oq", str(ARCHIVES / "esc50" / "ESC-50-master.zip"), cwd=ESC_ROOT)


def unpack_urbansound8k() -> None:
    if not US8K_DIR.exists():
        US8K_ROOT.mkdir(parents=True, exist_ok=True)
        run("tar", "-xzf", str(ARCHIVES / "urbansound8k" / "UrbanSound8K.tar.gz"), cwd=US8K_ROOT)


UNPACK = {"fsd50k": unpack_fsd50k, "esc50": unpack_esc50, "urbansound8k": unpack_urbansound8k}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", choices=[*SOURCES, []], help="default: all")
    ap.add_argument("--verify", action="store_true", help="only checksum existing archives")
    args = ap.parse_args()
    for name in args.datasets or list(SOURCES):
        get(name, args.verify)
        if not args.verify:
            UNPACK[name]()
            print(f"unpacked {name}", flush=True)


if __name__ == "__main__":
    main()
