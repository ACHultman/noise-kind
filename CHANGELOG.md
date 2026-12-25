# Changelog

Dates are ISO 8601. Versions follow semantic versioning, with one extra rule: a change to the front end that alters any feature value by more than the stated tolerance is a new front-end version, and a model is tied to the front-end version it was trained with.

## 0.1.0 (2026-12-24)

First release.

- Front end version 1: resampler, log-mel features, windowing. One specification, two implementations (Python and TypeScript), tested against the same fixtures.
- Model: a 184,072-parameter depthwise-separable CNN, trained from scratch on the CC0 and CC BY clips of FSD50K's dev set. Shipped as 8-bit and float32 ONNX.
- Evaluation on FSD50K's eval set, and with no fitting on ESC-50 and UrbanSound8K. Baselines, a pretrained reference, calibration, a rejection threshold, robustness tests, error analysis.
- `noise-kind`, a TypeScript package with no dependencies.
- A demo page that runs the model in the browser and cannot make network requests.

One thing found on the way, worth knowing if you quantise models: the first 8-bit export used the full signed range for weights. It gave the same answers as the float model on arm64 and in WebAssembly. On an x86 CPU without VNNI (an AMD EPYC 7763 in CI) the same file gave probabilities up to 0.78 away and a different answer on 3 of 17 test inputs, because onnxruntime's AVX2 kernel saturates at 16 bits. The export now uses 7-bit weights (`reduce_range`), which costs nothing measurable and agrees to 1e-16 on every CPU I could reach. That first export is in the first commit of this repository and was never in a tagged release.

Known limits, in short: tested on clean, close recordings only; not measured on phones; weak on construction sounds; unfamiliar machinery is often called traffic. The model card has the list.
