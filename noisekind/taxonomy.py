"""The label mapping in data/taxonomy.json, applied."""

from __future__ import annotations

import json

from .paths import REPO

TAXONOMY = json.loads((REPO / "data" / "taxonomy.json").read_text())
CATEGORIES: list[str] = TAXONOMY["categories"]
TARGETS = [c for c in CATEGORIES if c != "other"]
OTHER = CATEGORIES.index("other")


def label_map(dataset: str) -> dict[str, str]:
    """Source label -> category, 'other' or 'neutral'. Every source label must be listed."""
    section = TAXONOMY[dataset]
    out: dict[str, str] = {}
    for group in [*CATEGORIES, "neutral"]:
        for label in section[group]:
            if label in out:
                raise ValueError(f"{dataset}: {label} is listed under both {out[label]} and {group}")
            out[label] = group
    return out


def categorise(labels: list[str], mapping: dict[str, str], predominant: set[str] | None = None) -> tuple[str, str]:
    """Apply the rule in taxonomy.json. Returns (category or '', status).

    `predominant` is the subset of labels that raters marked as the main sound of the clip.
    None means the dataset does not say, and every label counts as predominant.

    status is
      'use'          one target category is predominant, or there is no target and something is 'other'
      'ambiguous'    two or more target categories are predominant
      'background'   a target sound is present but is not the main sound
      'undecidable'  only neutral labels
    """
    groups = {label: mapping[label] for label in labels}
    present = {g for g in groups.values() if g in TARGETS}
    main = {g for label, g in groups.items() if g in TARGETS and (predominant is None or label in predominant)}
    if len(main) == 1:
        return next(iter(main)), "use"
    if len(main) > 1:
        return "", "ambiguous"
    if present:
        return "", "background"
    if "other" in groups.values():
        return "other", "use"
    return "", "undecidable"
