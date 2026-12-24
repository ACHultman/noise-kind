"""Evaluate a model on FSD50K's eval set and, without any fitting, on ESC-50 and UrbanSound8K.

    uv run python eval/evaluate.py --model packages/noise-kind/model/noise-kind.int8.onnx --tag int8
    uv run python eval/evaluate.py --model $NOISE_KIND_RUNS/main/seed1/model.pt --tag seed1

Writes eval/results/<tag>.json and $NOISE_KIND_RUNS/predictions/<tag>.npz.
Temperature and threshold are fitted here, on FSD50K calibration clips only
(validation clips from uploaders with nothing in the training split).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import metrics as M
from noisekind.cache import MelCache
from noisekind.calibration import TARGET_SELECTIVE_ACCURACY, fit_temperature, fit_threshold, risk_coverage
from noisekind.datasets import esc50, fsd50k, urbansound8k
from noisekind.paths import RESULTS, RUNS_ROOT
from noisekind.predict import pool
from noisekind.predictor import Predictor
from noisekind.scoring import by_fold, summary
from noisekind.taxonomy import CATEGORIES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()

    predictor = Predictor(args.model)
    fsd = [c for c in fsd50k() if c.label >= 0]
    cache = MelCache("fsd50k")
    result: dict = {"model": Path(args.model).name, "categories": CATEGORIES}
    saved: dict = {}

    # Calibration: temperature, then the threshold, on clips the model was not trained on
    # and whose uploaders it has never heard.
    calib = [c for c in fsd if c.calibration]
    y = np.array([c.label for c in calib])
    logits, owner = predictor.clip_logits(cache, calib)
    before = pool(logits, owner, len(y), 1.0)
    t = fit_temperature(logits, owner, y)
    after = pool(logits, owner, len(y), t)
    threshold = fit_threshold(after.max(1), after.argmax(1) == y)
    result["calibration"] = {
        "clips": len(calib),
        "temperature": t,
        "threshold": threshold,
        "target_accuracy_when_answering": TARGET_SELECTIVE_ACCURACY,
        "ece_before": M.ece(before.max(1), before.argmax(1) == y),
        "ece_after": M.ece(after.max(1), after.argmax(1) == y),
        "nll_before": float(-np.log(before[np.arange(len(y)), y] + 1e-12).mean()),
        "nll_after": float(-np.log(after[np.arange(len(y)), y] + 1e-12).mean()),
        "coverage": float((after.max(1) >= threshold).mean()),
    }

    val = [c for c in fsd if c.fit and c.group == "val"]
    yv = np.array([c.label for c in val])
    lv, ov = predictor.clip_logits(cache, val)
    result["fsd50k_val"] = summary(yv, pool(lv, ov, len(yv), t), threshold, boot=False)

    test = [c for c in fsd if c.group == "test"]
    yt = np.array([c.label for c in test])
    lt, ot = predictor.clip_logits(cache, test)
    raw = pool(lt, ot, len(yt), 1.0)
    pt = pool(lt, ot, len(yt), t)
    result["fsd50k_test"] = summary(yt, pt, threshold, boot=not args.no_bootstrap)
    result["fsd50k_test"]["ece_uncalibrated"] = M.ece(raw.max(1), raw.argmax(1) == yt)
    result["fsd50k_test"]["nll_uncalibrated"] = float(-np.log(raw[np.arange(len(yt)), yt] + 1e-12).mean())
    th, cov, acc = risk_coverage(pt.max(1), pt.argmax(1) == yt)
    pick = np.linspace(0, len(th) - 1, 200).astype(int)
    result["fsd50k_test"]["risk_coverage"] = {"threshold": th[pick].tolist(), "coverage": cov[pick].tolist(), "accuracy": acc[pick].tolist()}
    saved.update(fsd_keys=np.array([c.key for c in test]), fsd_y=yt, fsd_p=pt, fsd_p_raw=raw)

    if not args.no_external:
        for name, loader in (("esc50", esc50), ("urbansound8k", urbansound8k)):
            clips = [c for c in loader() if c.label >= 0]
            ye = np.array([c.label for c in clips])
            le, oe = predictor.clip_logits(MelCache(name), clips)
            pe = pool(le, oe, len(ye), t)
            result[name] = {"pooled": summary(ye, pe, threshold, boot=False), "by_fold": by_fold(clips, ye, pe, threshold)}
            saved.update({f"{name}_keys": np.array([c.key for c in clips]), f"{name}_y": ye, f"{name}_p": pe})

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.tag}.json").write_text(json.dumps(result, indent=1) + "\n")
    (RUNS_ROOT / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez(RUNS_ROOT / "predictions" / f"{args.tag}.npz", **saved)
    r = result["fsd50k_test"]
    print(f"{args.tag}: T={t:.3f} threshold={threshold:.3f} | FSD50K test acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.4f} ECE {r['ece']:.4f} "
          f"coverage {r['selective']['coverage']:.3f} acc-when-answering {r['selective']['accuracy_when_answering']:.4f}")
    for name in ("esc50", "urbansound8k"):
        if name in result:
            b = result[name]["by_fold"]
            print(f"  {name}: acc {b['accuracy']['mean']:.4f} macro-F1 {b['macro_f1']['mean']:.4f} [{b['macro_f1']['ci'][0]:.3f}, {b['macro_f1']['ci'][1]:.3f}]")


if __name__ == "__main__":
    main()
