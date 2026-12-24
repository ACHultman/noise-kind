# Licence of the model weights

The MIT licence in [LICENSE](LICENSE) covers the code. It does not cover the model.

The trained weights, `noise-kind.int8.onnx` and `noise-kind.fp32.onnx`, and their metadata files are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**: https://creativecommons.org/licenses/by/4.0/

Copyright (c) 2026 Adam Hultman.

## Attribution

If you redistribute the weights, or something built from them, keep this notice or an equivalent:

> noise-kind 0.1.0 by Adam Hultman, https://github.com/ACHultman/noise-kind, CC BY 4.0. Trained on clips from FSD50K (Fonseca, Favory, Pons, Font, Serra, 2022; CC BY 4.0), which are Freesound recordings licensed CC0 or CC BY by their uploaders. The uploaders are credited in `data/manifests/ATTRIBUTION.csv` in that repository.

## What the weights were trained on

Only FSD50K development clips whose own licence is CC0 1.0 or CC BY 3.0. No clip under CC BY-NC or CC Sampling+ was used to fit, select, calibrate or threshold the model. [`data/manifests/ATTRIBUTION.csv`](data/manifests/ATTRIBUTION.csv) lists every clip used, with its Freesound id, uploader, licence and link. No audio is redistributed; the change made to each clip is that it was used, with others, to train a classifier.

The reasoning is in [docs/licences.md](docs/licences.md). I am not a lawyer and this is not legal advice.

## Other things in this repository that are not MIT

- `data/manifests/fsd50k.csv` and `ATTRIBUTION.csv` are derived from FSD50K's metadata: CC BY 4.0, credit as above.
- `data/manifests/esc50.csv` is derived from ESC-50's metadata (K. J. Piczak): CC BY-NC 3.0.
- `data/manifests/urbansound8k.csv` is derived from UrbanSound8K's metadata (J. Salamon, C. Jacoby, J. P. Bello): CC BY-NC.
- `web/clips/*.wav` are seven Freesound recordings their uploaders placed in the public domain (CC0). They are listed in `web/clips/clips.json`.
