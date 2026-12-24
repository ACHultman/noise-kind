"""Run the front end over every clip of a dataset and cache the mel power.

    uv run python data/extract_features.py            # all datasets
    uv run python data/extract_features.py esc50

About 5.5 GB under $NOISE_KIND_CACHE for all three.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import cache
from noisekind.datasets import DATASETS


def main() -> None:
    for name in sys.argv[1:] or list(DATASETS):
        clips = DATASETS[name]()
        t = time.time()
        cache.build(name, [(c.key, c.path) for c in clips])
        print(f"{name}: {len(clips)} clips in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
