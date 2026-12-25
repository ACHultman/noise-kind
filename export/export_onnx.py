"""Export the released checkpoint to ONNX, quantise it to 8-bit, and check both against PyTorch.

    uv run python export/export_onnx.py --checkpoint $NOISE_KIND_RUNS/main/seed0/model.pt

Writes packages/noise-kind/model/noise-kind.fp32.onnx and noise-kind.int8.onnx.
Quantisation is static (QDQ, per-channel weights) and calibrated on training windows.
The calibration method is chosen by validation macro-F1, never by test data.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import metrics as M
from noisekind.cache import MelCache
from noisekind.datasets import fsd50k
from noisekind.model import NoiseKindNet, example_input, fold_batch_norm
from noisekind.paths import MODEL_DIR, RESULTS
from noisekind.predict import clip_windows, pool
from noisekind.predictor import Predictor
from noisekind.taxonomy import CATEGORIES


class Reader(CalibrationDataReader):
    def __init__(self, windows: np.ndarray, batch: int = 50):
        self.batches = iter([{"log_mel": windows[i : i + batch, None]} for i in range(0, len(windows), batch)])

    def get_next(self):
        return next(self.batches, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fp32 = MODEL_DIR / "noise-kind.fp32.onnx"
    int8 = MODEL_DIR / "noise-kind.int8.onnx"

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = NoiseKindNet(width=ck["width"])
    model.load_state_dict(ck["state"])
    model.eval()
    folded = fold_batch_norm(model)
    torch.onnx.export(
        folded, example_input(1), str(fp32), input_names=["log_mel"], output_names=["logits"],
        dynamic_axes={"log_mel": {0: "windows"}, "logits": {0: "windows"}}, opset_version=17, dynamo=False,
    )
    m = onnx.load(str(fp32))
    onnx.checker.check_model(m)
    m.producer_name, m.producer_version, m.doc_string = "noise-kind", "0.1.0", "Environmental sound classifier. Input: log-mel windows from front end version 1. Weights: CC BY 4.0."
    onnx.save(m, str(fp32))

    clips = fsd50k()
    cache = MelCache("fsd50k")
    rng = np.random.default_rng(0)
    train = [c for c in clips if c.fit and c.group == "train"]
    val = [c for c in clips if c.fit and c.group == "val"]
    pick = [train[i] for i in rng.choice(len(train), 600, replace=False)]
    calib_windows, _ = clip_windows(cache, pick)
    calib_windows = calib_windows[rng.choice(len(calib_windows), 2000, replace=False)]

    # PyTorch against ONNX float.
    x = calib_windows[:256]
    with torch.no_grad():
        want = model(torch.from_numpy(x).unsqueeze(1)).numpy()
    got = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).run(None, {"log_mel": x[:, None]})[0]
    export_error = float(np.abs(want - got).max())
    assert export_error < 1e-3, export_error

    val_windows, val_owner = clip_windows(cache, val)
    yv = np.array([c.label for c in val])

    def val_scores(path: Path) -> tuple[float, np.ndarray]:
        logits = Predictor(path).window_logits(val_windows)
        p = pool(logits, val_owner, len(yv))
        return M.macro_f1(M.confusion(yv, p.argmax(1), len(CATEGORIES))), logits

    f_ref, logits_ref = val_scores(fp32)
    report = {"export_max_abs_logit_error": export_error, "fp32": {"bytes": fp32.stat().st_size, "val_macro_f1": f_ref}, "candidates": {}}

    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(fp32), str(pre))
        best = None
        for name, method in (("minmax", CalibrationMethod.MinMax), ("percentile", CalibrationMethod.Percentile), ("entropy", CalibrationMethod.Entropy)):
            out = Path(tmp) / f"{name}.onnx"
            # reduce_range: weights use 7 of their 8 bits. On x86 without VNNI, onnxruntime multiplies
            # unsigned activations by signed weights with an instruction (VPMADDUBSW) that saturates
            # at 16 bits, and full-range weights overflow it. Measured on an AVX2-only CPU: the
            # full-range export moved probabilities by up to 0.78 and changed 3 of 17 answers.
            # With 7-bit weights the answers match arm64 and WebAssembly to 1e-16. See CHANGELOG.
            quantize_static(
                str(pre), str(out), Reader(calib_windows), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, reduce_range=True, calibrate_method=method,
            )
            f, logits = val_scores(out)
            agree = float((logits.argmax(1) == logits_ref.argmax(1)).mean())
            report["candidates"][name] = {"bytes": out.stat().st_size, "val_macro_f1": f, "window_top1_agreement_with_fp32": agree}
            print(f"int8 {name}: val macro-F1 {f:.4f} (fp32 {f_ref:.4f}), window agreement {agree:.4f}, {out.stat().st_size} bytes", flush=True)
            if best is None or f > best[0]:
                best = (f, name, out.read_bytes())
        report["chosen"] = best[1]
        int8.write_bytes(best[2])
    onnx.checker.check_model(onnx.load(str(int8)))
    report["int8"] = {"bytes": int8.stat().st_size, "weights": "signed, 7-bit range (reduce_range), per channel", "activations": "unsigned 8-bit", "ops": sorted({n.op_type for n in onnx.load(str(int8)).graph.node})}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "export.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {fp32.name} ({fp32.stat().st_size} bytes) and {int8.name} ({int8.stat().st_size} bytes), calibration: {best[1]}")


if __name__ == "__main__":
    main()
