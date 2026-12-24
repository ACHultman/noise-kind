"""Tables for the written error analysis: who gets confused with whom, and which clips.

    uv run python eval/error_analysis.py

Reads the shipped model's predictions ($NOISE_KIND_RUNS/predictions/int8.npz) and the manifests.
Writes eval/results/error_analysis.json. docs/error-analysis.md is written by hand from it.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import metrics as M
from noisekind.paths import FSD_ROOT, MANIFESTS, RESULTS, RUNS_ROOT
from noisekind.taxonomy import CATEGORIES

K = len(CATEGORIES)


def recall_by_source_label(labels: list[list[str]], y: np.ndarray, pred: np.ndarray, minimum: int) -> list[dict]:
    stat: dict = defaultdict(lambda: [0, 0, Counter()])
    for names, t, p in zip(labels, y, pred):
        for name in names:
            s = stat[(CATEGORIES[t], name)]
            s[0] += 1
            s[1] += int(t == p)
            s[2][CATEGORIES[p]] += 1
    rows = [
        {"category": c, "source_label": name, "clips": n, "recall": k / n, "predicted": dict(counts.most_common(3))}
        for (c, name), (n, k, counts) in stat.items() if n >= minimum
    ]
    return sorted(rows, key=lambda r: (CATEGORIES.index(r["category"]), -r["clips"]))


def main() -> None:
    z = np.load(RUNS_ROOT / "predictions" / "int8.npz")
    shipped = json.loads((RESULTS / "int8.json").read_text())["calibration"]
    threshold = shipped["threshold"]
    out: dict = {"threshold": threshold}

    # FSD50K eval set
    rows = {r["clip_id"]: r for r in csv.DictReader((MANIFESTS / "fsd50k.csv").open())}
    info = json.loads((FSD_ROOT / "FSD50K.metadata" / "eval_clips_info_FSD50K.json").read_text()) if FSD_ROOT.exists() else {}
    keys, y, p = [str(k) for k in z["fsd_keys"]], z["fsd_y"], z["fsd_p"]
    pred, conf = p.argmax(1), p.max(1)
    c = M.confusion(y, pred, K)
    pairs = [(int(c[i, j]), CATEGORIES[i], CATEGORIES[j]) for i in range(K) for j in range(K) if i != j]
    out["fsd50k_largest_confusions"] = [
        {"true": t, "predicted": q, "clips": n, "share_of_true": n / int(c[CATEGORIES.index(t)].sum())} for n, t, q in sorted(pairs, reverse=True)[:14]
    ]
    main_labels = [(rows[k]["predominant"] if CATEGORIES[t] != "other" else rows[k]["labels"]).split("|") for k, t in zip(keys, y)]
    main_labels = [[name for name in names if name] for names in main_labels]
    out["fsd50k_recall_by_source_label"] = recall_by_source_label(main_labels, y, pred, 8)
    others = [r for r in out["fsd50k_recall_by_source_label"] if r["category"] == "other" and r["clips"] >= 20]
    out["fsd50k_other_labels_most_often_taken_for_a_target"] = sorted(others, key=lambda r: r["recall"])[:20]

    wrong = np.nonzero((pred != y) & (conf >= threshold))[0]
    examples = []
    for i in wrong[np.argsort(-conf[wrong])][:40]:
        k = keys[i]
        examples.append({
            "freesound_id": k, "url": f"https://freesound.org/s/{k}/", "title": info.get(k, {}).get("title", ""),
            "labels": rows[k]["labels"], "true": CATEGORIES[y[i]], "predicted": CATEGORIES[pred[i]], "confidence": float(conf[i]),
        })
    out["fsd50k_most_confident_errors"] = examples
    out["fsd50k_confident_errors_by_pair"] = [
        {"true": CATEGORIES[t], "predicted": CATEGORIES[q], "clips": n}
        for (t, q), n in Counter(zip(y[wrong].tolist(), pred[wrong].tolist())).most_common(12)
    ]
    out["fsd50k_errors"] = {"clips": len(y), "wrong": int((pred != y).sum()), "wrong_and_answered": len(wrong),
                            "wrong_and_not_sure": int(((pred != y) & (conf < threshold)).sum())}
    by_licence = {}
    for licence in sorted({rows[k]["licence"] for k in keys}):
        sel = np.array([rows[k]["licence"] == licence for k in keys])
        by_licence[licence] = {"clips": int(sel.sum()), "accuracy": float((pred[sel] == y[sel]).mean())}
    out["fsd50k_accuracy_by_clip_licence"] = by_licence

    # ESC-50: per source class, and the half whose uploaders the model has never heard
    esc = {r["filename"]: r for r in csv.DictReader((MANIFESTS / "esc50.csv").open())}
    fit_uploaders = {r["uploader"] for r in rows.values() if r["fit"] == "1"}
    keys, y, p = [str(k) for k in z["esc50_keys"]], z["esc50_y"], z["esc50_p"]
    pred = p.argmax(1)
    out["esc50_recall_by_source_label"] = recall_by_source_label([[esc[k]["source_label"]] for k in keys], y, pred, 1)
    known = np.array([esc[k]["uploader"] in fit_uploaders for k in keys])
    out["esc50_by_uploader_overlap"] = {
        name: {"clips": int(sel.sum()), "accuracy": float((pred[sel] == y[sel]).mean()), "macro_f1": M.macro_f1(M.confusion(y[sel], pred[sel], K))}
        for name, sel in (("uploader_also_in_fit_set", known), ("uploader_never_seen", ~known))
    }

    # UrbanSound8K: per source class, and foreground against background
    us = {r["filename"]: r for r in csv.DictReader((MANIFESTS / "urbansound8k.csv").open())}
    keys, y, p = [str(k) for k in z["urbansound8k_keys"]], z["urbansound8k_y"], z["urbansound8k_p"]
    pred = p.argmax(1)
    out["urbansound8k_recall_by_source_label"] = recall_by_source_label([[us[k]["source_label"]] for k in keys], y, pred, 1)
    out["urbansound8k_by_salience"] = {}
    for salience in ("foreground", "background"):
        sel = np.array([us[k]["salience"] == salience for k in keys])
        out["urbansound8k_by_salience"][salience] = {
            "clips": int(sel.sum()), "accuracy": float((pred[sel] == y[sel]).mean()), "macro_f1": M.macro_f1(M.confusion(y[sel], pred[sel], K)),
            "not_sure": float((p[sel].max(1) < threshold).mean()),
        }
    out["urbansound8k_confusion"] = M.confusion(y, pred, K).tolist()

    (RESULTS / "error_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote eval/results/error_analysis.json")


if __name__ == "__main__":
    main()
