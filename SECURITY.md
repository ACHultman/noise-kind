# Security

## Reporting a vulnerability

Use GitHub's private vulnerability reporting: [Report a vulnerability](https://github.com/ACHultman/noise-kind/security/advisories/new). Please do not open a public issue for something exploitable.

Fixes land on `main`, are deployed to the demo, and go into a new tagged release. Only the latest release is supported.

## What this is

**The demo** is a static page. It has no server of its own, no account, no analytics and no storage. It loads a model and a WebAssembly runtime from its own origin and classifies audio in a worker. Its Content Security Policy grants no `connect-src`, so neither the document nor its worker can make a network request. A browser test records every request and fails on any after load.

**The package** (`packages/noise-kind`) is a few hundred lines of TypeScript with no runtime dependencies. You hand it an onnxruntime, the model bytes and the model's metadata. It opens no sockets and reads no files.

**The training code** is Python that reads datasets from disk. It downloads three public datasets from Zenodo and GitHub over HTTPS and refuses any archive whose checksum does not match `data/sources.json`.

## What it defends against

- **Audio leaving the page.** See [docs/privacy.md](docs/privacy.md) for the mechanism, including how the worker is brought under the page's policy.
- **A swapped model file.** The release carries SHA-256 checksums. The web build refuses a model whose checksum differs from its metadata. `createClassifier` refuses metadata whose front-end version or label list it does not recognise.
- **Hostile input to `classify`.** Sample rates outside 4 to 384 kHz, non-finite samples and inputs longer than two minutes are refused before the model runs.
- **A tampered dataset archive.** Checksums are verified before unpacking.

## What it does not defend against

- **The host.** GitHub Pages serves the demo. Whoever controls this repository controls the code your browser runs. To pin a version, build `web/dist` from a tagged release and serve it yourself, with the policy as a real response header.
- **A hostile ONNX file.** The package passes the model bytes to onnxruntime. Only load models you trust; verify the checksum.
- **Adversarial audio.** Nobody tried to fool this model on purpose. A sound engineered to be misclassified would probably succeed. Do not use the output for anything where someone gains by fooling it.
- **Inference from labels.** The output is a description of what happened in someone's home. See "What the output still leaks" in [docs/privacy.md](docs/privacy.md).
- **Dataset parsing.** The training scripts trust the datasets' own metadata files once the archive checksum matches.
