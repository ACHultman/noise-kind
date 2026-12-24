"""The splits, checked from the committed manifests. No audio needed."""

from __future__ import annotations

import csv
import json
from collections import defaultdict

import pytest

from noisekind.paths import MANIFESTS, REPO
from noisekind.taxonomy import CATEGORIES, categorise, label_map


def read(name: str) -> list[dict]:
    return list(csv.DictReader((MANIFESTS / name).open()))


@pytest.fixture(scope="module")
def fsd():
    return read("fsd50k.csv")


@pytest.fixture(scope="module")
def esc():
    return read("esc50.csv")


@pytest.fixture(scope="module")
def us8k():
    return read("urbansound8k.csv")


def test_official_split_sizes(fsd, esc, us8k):
    sizes = defaultdict(int)
    for r in fsd:
        sizes[r["split"]] += 1
    assert dict(sizes) == {"train": 36796, "val": 4170, "test": 10231}
    assert len(esc) == 2000 and {r["fold"] for r in esc} == set("12345")
    assert len(us8k) == 8732 and {r["fold"] for r in us8k} == {str(i) for i in range(1, 11)}


def test_no_clip_id_is_in_two_splits(fsd):
    assert len({r["clip_id"] for r in fsd}) == len(fsd)


def test_no_uploader_is_in_both_dev_and_test(fsd):
    dev = {r["uploader"] for r in fsd if r["split"] != "test"}
    test = {r["uploader"] for r in fsd if r["split"] == "test"}
    assert not dev & test


def test_fit_clips_are_dev_only_and_licence_clean(fsd):
    fit = [r for r in fsd if r["fit"] == "1"]
    assert len(fit) > 30000
    assert {r["split"] for r in fit} == {"train", "val"}
    assert {r["licence"] for r in fit} == {"CC0-1.0", "CC-BY-3.0"}
    assert all(r["status"] == "use" and r["category"] in CATEGORIES for r in fit)


def test_no_fit_clip_is_a_source_of_an_external_test_clip(fsd, esc, us8k):
    external = {r["freesound_id"] for r in esc} | {r["freesound_id"] for r in us8k}
    overlap = {r["clip_id"] for r in fsd if r["split"] != "test"} & external
    assert len(overlap) > 500, "the check must not be vacuous: the datasets do share sources"
    assert not {r["clip_id"] for r in fsd if r["fit"] == "1"} & external


def test_no_fit_file_is_byte_identical_to_a_test_file(fsd, esc, us8k):
    test = {r["sha256"] for r in fsd if r["split"] == "test"} | {r["sha256"] for r in esc} | {r["sha256"] for r in us8k}
    assert not [r["clip_id"] for r in fsd if r["fit"] == "1" and r["sha256"] in test]


def test_near_duplicates_are_excluded(fsd):
    listed = {r["fit_clip"] for r in csv.DictReader((REPO / "data" / "near_duplicates.csv").open())}
    assert listed
    assert not {r["clip_id"] for r in fsd if r["fit"] == "1"} & listed


def test_calibration_clips_share_no_uploader_with_train(fsd):
    train = {r["uploader"] for r in fsd if r["split"] == "train"}
    calib = [r for r in fsd if r["calibration"] == "1"]
    assert len(calib) > 1000
    assert all(r["split"] == "val" and r["fit"] == "1" for r in calib)
    assert not {r["uploader"] for r in calib} & train


def test_attribution_lists_exactly_the_fit_clips(fsd):
    listed = {r["freesound_id"] for r in read("ATTRIBUTION.csv")}
    assert listed == {r["clip_id"] for r in fsd if r["fit"] == "1"}


@pytest.mark.parametrize("dataset", ["fsd50k", "esc50", "urbansound8k"])
def test_every_source_label_is_mapped_exactly_once(dataset):
    mapping = label_map(dataset)  # raises on a label listed twice
    rows = read(f"{dataset}.csv")
    seen = set()
    for r in rows:
        seen.update(r["labels"].split("|") if dataset == "fsd50k" else [r["source_label"]])
    assert seen <= set(mapping), sorted(seen - set(mapping))
    if dataset != "fsd50k":  # FSD50K's vocabulary has parent labels that no clip carries on its own
        assert set(mapping) <= seen, "a mapped label that no clip carries"


def test_manifest_categories_follow_the_taxonomy(fsd):
    mapping = label_map("fsd50k")
    for r in fsd[::37]:
        main = set(r["predominant"].split("|")) - {""}
        assert categorise(r["labels"].split("|"), mapping, main) == (r["category"], r["status"])


def test_categorise_rule():
    m = {"Bark": "dog", "Bird": "other", "Speech": "voices", "Vehicle": "neutral"}
    assert categorise(["Bark"], m) == ("dog", "use")
    assert categorise(["Bark", "Bird"], m) == ("dog", "use")
    assert categorise(["Bark", "Speech"], m) == ("", "ambiguous")
    assert categorise(["Bird"], m) == ("other", "use")
    assert categorise(["Vehicle"], m) == ("", "undecidable")
    assert categorise(["Vehicle", "Bird"], m) == ("other", "use")
    # With predominance ratings: the main sound decides.
    assert categorise(["Bark", "Speech"], m, {"Bark"}) == ("dog", "use")
    assert categorise(["Bark", "Bird"], m, {"Bird"}) == ("", "background")
    assert categorise(["Bark", "Speech"], m, set()) == ("", "background")
    assert categorise(["Bird"], m, set()) == ("other", "use")


def test_known_fold_leaks_in_the_external_sets_are_recorded(esc, us8k):
    """ESC-50 and UrbanSound8K each have a few source recordings split across folds.

    This project only tests on them, so it does not bias anything here, but the count is
    recorded in eval/results/leakage.json and this test keeps that statement true.
    """
    report = json.loads((REPO / "eval" / "results" / "leakage.json").read_text())
    for rows, name in ((esc, "esc50"), (us8k, "urbansound8k")):
        folds = defaultdict(set)
        for r in rows:
            folds[r["freesound_id"]].add(r["fold"])
        assert sum(1 for v in folds.values() if len(v) > 1) == report[name]["sources_in_more_than_one_fold"]
