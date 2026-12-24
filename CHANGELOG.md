# Changelog

Dates are ISO 8601. Versions follow semantic versioning, with one extra rule: a change to the front end that alters any feature value by more than the stated tolerance is a new front-end version, and a model is tied to the front-end version it was trained with.

## 0.1.0 (2026-12-24)

First release.

- Front end version 1: resampler, log-mel features, windowing. One specification, two implementations (Python and TypeScript), tested against the same fixtures.
- Model: a 184,072-parameter depthwise-separable CNN, trained from scratch on the CC0 and CC BY clips of FSD50K's dev set. Shipped as 8-bit and float32 ONNX.
- Evaluation on FSD50K's eval set, and with no fitting on ESC-50 and UrbanSound8K. Baselines, a pretrained reference, calibration, a rejection threshold, robustness tests, error analysis.
- `noise-kind`, a TypeScript package with no dependencies.
- A demo page that runs the model in the browser and cannot make network requests.

Known limits, in short: tested on clean, close recordings only; not measured on phones; weak on construction sounds; unfamiliar machinery is often called traffic. The model card has the list.
