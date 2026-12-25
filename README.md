# noise-kind

[![CI](https://github.com/ACHultman/noise-kind/actions/workflows/ci.yml/badge.svg)](https://github.com/ACHultman/noise-kind/actions/workflows/ci.yml)

A small model that listens to two seconds of sound and says what kind of noise it is: construction, music, traffic, a dog, voices, an alarm, an aircraft, or something else. I trained it from scratch for my noise diary app, [noise-log](https://github.com/ACHultman/noise-log), so the app can suggest a category without any audio leaving the phone.

**[Try it in your browser](https://achultman.github.io/noise-kind/)**. The model is a quarter of a megabyte. The page cannot make network requests once it has loaded, and a test proves it.

|                                                        | Clips | Accuracy | Macro-F1 (95 % interval) |
| ------------------------------------------------------ | ----: | -------: | -----------------------: |
| FSD50K eval, the same kind of recordings it trained on | 8,167 |   83.7 % |    62.5 % (59.7 to 64.8) |
| ESC-50, never seen                                     | 1,960 |   80.1 % |    62.8 % (57.8 to 67.9) |
| UrbanSound8K, never seen, street recordings            | 8,732 |   46.0 % |    50.0 % (46.8 to 53.3) |

Read those with three things in mind.

1. **Every test clip is a clean recording made close to the source.** A phone on a bedside table, with a wall between it and the noise, is a harder problem. I simulated it and the model mostly stops working. I have not measured it on a real phone at all.
2. **Accuracy flatters it.** Always answering "something else" scores 65.3 % on the first row. Macro-F1 weighs the eight categories equally and is the number to look at.
3. **It is bad at construction** (F1 25 %), which is the category a noise diary most wants.

This is a careful measurement of a modest model. The measurement is the part I would defend.

## Contents

- [Data and licences](#data-and-licences)
- [Method](#method)
- [Results](#results)
- [Robustness](#robustness)
- [In the browser](#in-the-browser)
- [Limits](#limits)
- [Reproduce it](#reproduce-it)

Longer documents: the [model card](MODEL_CARD.md), [every table](eval/results/RESULTS.md), the [error analysis](docs/error-analysis.md), the [front-end specification](spec/frontend.md), [privacy](docs/privacy.md), [licences](docs/licences.md), and a [note on using it in noise-log](docs/integration-noise-log.md).

## Data and licences

Three public datasets, all cut from recordings on Freesound.

| Dataset                                            | Its licence                                                        | How I use it                                                           |
| -------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| [FSD50K](https://zenodo.org/records/4060432)       | CC BY 4.0; each clip has its own (CC0, CC BY, CC BY-NC, Sampling+) | Train on the CC0 and CC BY clips of the dev set. Test on the eval set. |
| [ESC-50](https://github.com/karolpiczak/ESC-50)    | CC BY-NC 3.0                                                       | Test only                                                              |
| [UrbanSound8K](https://zenodo.org/records/1203745) | CC BY-NC                                                           | Test only                                                              |

**The model is trained only on clips whose uploaders allowed any use.** 4,616 dev clips are marked non-commercial. Whether training on them would bind the weights is unsettled law. The uploaders' wishes are not unsettled, so I left those clips out. That makes the licences simple:

- Code: MIT.
- Model weights: CC BY 4.0, with the 31,962 training clips credited in [ATTRIBUTION.csv](data/manifests/ATTRIBUTION.csv). See [MODEL_LICENSE.md](MODEL_LICENSE.md).

The reasoning, and what I am unsure of, is in [docs/licences.md](docs/licences.md). I am not a lawyer.

**What the clean set costs.** I measured it. The same recipe trained on all four licences (33,655 clips against 28,994) scored 63.6 % macro-F1 on FSD50K eval against 62.8 %, 63.4 % against 62.5 % on ESC-50, and 52.9 % against 49.5 % on UrbanSound8K. The first two are inside the spread between training seeds. The third may be real. So the clean set costs between nothing and three points, and I think that is a fair price for a licence I can state in one line. I deleted that model's weights after scoring it.

No dataset audio is in this repository. `data/download.py` fetches the archives and checks each against a recorded checksum. The exception is seven public-domain (CC0) clips for the demo, in `web/clips`, listed with their sources.

### Labels

FSD50K has 200 labels. [data/taxonomy.json](data/taxonomy.json) maps every one to a category, to "other", or to "neutral" (too vague to use, like "Domestic sounds"). The file is the reviewed record of that mapping and a test fails if any label is missing from it. A clip counts for a category only if FSD50K's raters marked that sound as the main one, not merely present. I fixed the mapping before training and did not adjust it afterwards.

### Leakage

The usual ways to fool yourself with these datasets, and what I checked. The script is `data/leakage.py`; `tests/test_splits.py` keeps it true.

| Check                                                                                | Result                                                                                                          |
| ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| FSD50K clips in two splits                                                           | 0                                                                                                               |
| Freesound uploaders with clips in both FSD50K dev and eval                           | 0                                                                                                               |
| Uploaders in both train and validation                                               | 926, so temperature and threshold are fitted on the 1,302 validation clips from uploaders with nothing in train |
| FSD50K dev clips that are the source recordings of ESC-50 or UrbanSound8K test clips | 721 found, all removed from training                                                                            |
| Training clips that are near-duplicates of a test clip, by spectrogram distance      | 9 found, one of them byte-identical to its twin; all removed, 0 remain                                          |
| ESC-50 source recordings whose clips fall in two folds                               | 4, upstream                                                                                                     |
| UrbanSound8K source recordings whose clips fall in two folds                         | 5, upstream                                                                                                     |
| ESC-50 clips whose uploader also has training clips                                  | 975 of 2,000, not removed                                                                                       |

The last three rows are worth a sentence each. Both ESC-50 and UrbanSound8K say their folds keep clips from one recording together. That is nearly true: I found 4 and 5 recordings that span two folds. It does not affect me, because I train on neither, but anyone cross-validating on them inherits it. And about half of ESC-50 comes from people who also have recordings in my training set. On that half the model scores 69 % macro-F1; on the other half, 58 %. The smaller number is the fairer one.

## Method

**Front end.** Resample to 16 kHz, 64 log-mel bands from 40 Hz to 7 kHz, windows of 1.96 s, each normalised by its own mean power so the answer does not depend on how loud the recording is. It is specified once, in [spec/frontend.md](spec/frontend.md), and implemented twice: Python for training, TypeScript for the browser. Both include the resampler, so nothing depends on a library's resampling filter.

The two are tested against the same ten waveforms. Stated tolerance: 10⁻⁴ in the log-mel features. Measured: the float32 outputs are identical. End to end, front end plus 8-bit model, the browser's probabilities differ from Python's by about 10⁻¹⁶ on the seven demo clips, in Chromium, Firefox and WebKit.

**Model.** A depthwise-separable CNN with 184,072 parameters. Trained from scratch for 60 epochs with AdamW, about 8 minutes on an Apple M5 Pro. Augmentation: random crops, other clips mixed in as background, a noise floor, random low-pass and high-pass filters, spectrogram masking. An auxiliary loss on FSD50K's 200 fine labels, thrown away after training. The last epoch is the model: the validation set has 10 to 43 clips of the rare categories, and picking a checkpoint on that would be picking on noise.

**Seeds.** Three, fixed. Seed 0 is the released model and I decided that before training any of them. Macro-F1 on FSD50K eval: 62.8 %, 61.6 %, 62.4 %. Differences smaller than about a point between models here mean nothing.

**Comparisons.**

- _Trivial:_ always answer the commonest category.
- _Simple:_ the mean, spread and rate of change of energy in each of 64 frequency bands, into logistic regression. No learned features.
- _Stronger:_ the [Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) pretrained on AudioSet, 86.6 M parameters, with a logistic-regression probe on its embedding, fitted on the same training clips. It is 470 times the size and could not ship in a web page. It is there to show what the data allows. I did not distil from it: AudioSet's provenance is not something I can vouch for, and I wanted the small model's to be simple.

## Results

All tables with intervals are in [eval/results/RESULTS.md](eval/results/RESULTS.md), which a script writes from the raw results. Macro-F1:

|                                         | FSD50K eval |     ESC-50 | UrbanSound8K |
| --------------------------------------- | ----------: | ---------: | -----------: |
| Always "other"                          |       9.9 % |     12.5 % |        3.9 % |
| Band statistics + logistic regression   |      24.1 % |     24.4 % |       23.4 % |
| **noise-kind (shipped, 8-bit, 246 kB)** |  **62.5 %** | **62.8 %** |   **50.0 %** |
| AST + linear probe (86.6 M parameters)  |      69.9 % |     78.8 % |       60.5 % |

Intervals: FSD50K by bootstrap over clips; ESC-50 and UrbanSound8K as a Student-t interval across the datasets' official folds (5 and 10), which I use as separate test samples since nothing is trained on them.

On its own kind of data the small model is 7 points behind a transformer 470 times its size. On other people's data the gap is 10 to 16 points. Pretraining on two million clips buys generality, which is what you would expect.

![F1 per class for the baseline, this model and the reference](eval/figures/per_class.png)

Per category on FSD50K eval:

|              | Clips | Precision | Recall | F1 (95 % interval) |
| ------------ | ----: | --------: | -----: | -----------------: |
| construction |   183 |      31 % |   21 % |    25 % (19 to 32) |
| music        | 1,517 |      83 % |   80 % |    82 % (80 to 83) |
| traffic      |   303 |      49 % |   60 % |    54 % (49 to 58) |
| dog          |    56 |      71 % |   70 % |    70 % (60 to 80) |
| voices       |   572 |      75 % |   83 % |    79 % (76 to 81) |
| alarm        |   147 |      51 % |   53 % |    52 % (45 to 59) |
| aircraft     |    57 |      63 % |   39 % |    48 % (34 to 60) |
| other        | 5,332 |      90 % |   90 % |    90 % (89 to 90) |

![Confusion matrix](eval/figures/confusion.png)

Two thirds of construction clips are called "other". A hammer is a series of thumps, and so is a door. The [error analysis](docs/error-analysis.md) goes through this and the other failures with clips you can listen to.

### Confidence and "not sure"

The model gives a probability, and below a threshold it says "not sure" in place of a category. "Other" is a learned class, and "not sure" is a second way out, for inputs it cannot place.

Temperature scaling halves the calibration error on FSD50K eval, from 7.0 % to 3.6 %.

![Reliability diagram and risk-coverage curve](eval/figures/calibration.png)

I chose the threshold by a rule fixed in advance: the lowest confidence at which answers on the calibration clips are right 90 % of the time. Then I measured it elsewhere.

|                                         | Answers given | Right when it answers |
| --------------------------------------- | ------------: | --------------------: |
| Calibration clips (where it was chosen) |          96 % |                  90 % |
| FSD50K eval                             |          96 % |                  85 % |
| ESC-50                                  |          94 % |                  82 % |
| UrbanSound8K                            |          91 % |                  48 % |

It did not hold. Part of that is 1,302 clips being too few to set a threshold: the other two seeds chose 0.57 where this one chose 0.48. Most of it is that calibration belongs to a dataset, not to a model. On street recordings the model is confident and wrong about half the time. The threshold removes 12 % of errors on FSD50K eval and should be thought of as a filter for the worst cases.

### Quantisation

|                       |       Float32 | 8-bit (shipped) |
| --------------------- | ------------: | --------------: |
| Size                  | 736,021 bytes |   245,952 bytes |
| FSD50K eval macro-F1  |        62.8 % |          62.5 % |
| ESC-50 macro-F1       |        62.5 % |          62.8 % |
| UrbanSound8K macro-F1 |        49.5 % |          50.0 % |

A third of the size, and no difference I can distinguish from seed-to-seed noise. Static quantisation with per-channel weights, calibrated on 2,000 training windows. The 8-bit model agrees with the float one on 97.7 % of individual windows.

**One trap, caught by CI.** My first 8-bit export used the full signed range for weights. It matched the float model on my Mac and in every browser. Then a CI job landed on an older x86 server (an AMD EPYC 7763: AVX2, no VNNI) and the same file gave different answers: probabilities up to 0.78 away, a different category on 3 of 17 test inputs. onnxruntime's AVX2 kernel multiplies unsigned activations by signed weights with an instruction that saturates at 16 bits, and full-range weights overflow it. Its documentation says so; I had not read that part. The fix is to give weights 7 bits (`reduce_range`). It cost nothing measurable, and the shipped model now gives the same probabilities to 10⁻¹⁶ on arm64, on x86 with and without VNNI, on Windows, and in WebAssembly. A model that is right on your machine and wrong on someone else's, with no error, is the worst kind of bug, and the parity test exists for exactly this.

## Robustness

I took the FSD50K eval clips, did to each waveform what a phone or a room might do, and scored the shipped model again. 35 conditions; the table is in [RESULTS.md](eval/results/RESULTS.md#robustness).

![Macro-F1 under each perturbation](eval/figures/robustness.png)

- **Gain** costs under a point, by construction: the front end divides the level out. (What little 30 dB of attenuation costs is quiet windows falling under the silence gate.) A gain that jumps mid-clip costs up to 2 points. Simulated automatic gain control costs 3.
- **Sample rate** from 16 to 48 kHz changes nothing. 8 kHz audio costs 7 points.
- **A phone's frequency response** (200 Hz to 6 kHz) costs about a point. A telephone band (300 Hz to 3.4 kHz) costs 4.
- **Clipping** costs a point at 6 dB over full scale and 10 points at 20 dB over.
- **Room noise** is what hurts. Pink noise 10 dB under the sound costs 10 points; at equal level, 24.

### Through a wall

This is the case the app exists for, so I looked harder.

![Macro-F1 against low-pass corner, with and without a noise floor](eval/figures/wall.png)

A low-pass filter by itself, even at 250 Hz, costs 9 points. That surprised me. The front end normalises level, and the model can evidently still read the rhythm and the low harmonics.

But a wall does not only filter. It makes the sound quiet, and then the room's own noise is part of the signal. Add a noise floor 10 dB under the muffled sound and macro-F1 is 36 to 39 %. Make the wall steeper (24 dB per octave at 250 Hz) and it is 23.8 %: construction 0 % recall, aircraft 0 %, dog 2 %, alarm 5 %, voices 15 %, music 45 %.

Music survives best, which fits experience: bass is what gets through walls.

The worrying part is that the model does not know it is struggling. In that worst case it still gives an answer for 97 % of clips, and the answer is "other" 85 % of the time. Its confidence is not a measure of how good the recording was.

These are simulations. A second-order filter and pink noise are a cartoon of a wall and a room. Real ones have resonances, reverberation and a neighbour's television.

## In the browser

The [demo](https://achultman.github.io/noise-kind/) runs the 8-bit model with onnxruntime-web (WebAssembly, one thread) in a Web Worker. Microphone samples go from an AudioWorklet straight to the worker over a MessagePort and are overwritten two seconds later.

| Engine       | One classification | of which the model | Start-up | WebAssembly memory |
| ------------ | -----------------: | -----------------: | -------: | -----------------: |
| Chromium 161 |             5.8 ms |             1.4 ms |   150 ms |             16 MiB |
| Firefox 162  |             9.3 ms |             1.6 ms |   234 ms |             16 MiB |
| WebKit 27.2  |             5.6 ms |             1.4 ms |   110 ms |             16 MiB |

Mean of 200 runs on 1.96 s of 48 kHz audio, measured with Playwright on an Apple M5 Pro. These are desktop engines on a fast laptop, not phones. Most of the time is the resampler, not the model. The 8-bit model is no faster than the float one in WebAssembly (about 0.5 ms slower); quantising bought size, not speed. The download is dominated by onnxruntime's 14.8 MB WebAssembly runtime, 60 times the size of the model, and the worker holds at least 36 MiB while it runs. Details in [RESULTS.md](eval/results/RESULTS.md#in-the-browser).

WebGPU is not used. A model that runs in 1.4 ms does not need it.

**Nothing leaves.** The page's Content Security Policy has no `connect-src`, so the browser refuses every fetch, XHR, WebSocket and beacon. The model and the WebAssembly runtime are shipped as scripts on the same origin, so the page never needs a connection. A worker loaded from a URL does not inherit a page's `<meta>` policy (I checked: in all three engines it could fetch freely), so the worker is started from a blob, which does. As it finishes loading it tries one request and the page tells you whether the browser refused it. `web/e2e/privacy.spec.ts` records every request in Chromium, Firefox and WebKit and fails if there is one after load.

On-device is not the same as private. The label itself says something about a home, and a log of labels says more. [docs/privacy.md](docs/privacy.md) covers what the output can still leak.

### The package

[`packages/noise-kind`](packages/noise-kind) is the front end and a thin wrapper, with no dependencies. You bring onnxruntime.

```ts
import * as ort from 'onnxruntime-web/wasm';
import { createClassifier } from 'noise-kind';

const classifier = await createClassifier({ ort, model, meta });
const { label, confidence, probabilities } = await classifier.classify(samples, sampleRate);
// label: 'music' | ... | 'other' | 'not_sure' | 'silence'
```

It is not on npm. The release has a tarball.

## Limits

- **Not tested on phones.** Not one test recording is known to come from a phone microphone through a browser. Expect worse than every number above. The [model card](MODEL_CARD.md#what-validating-it-on-phones-would-take) says what a real validation would need.
- **Not evidence.** It guesses a kind of sound. It does not know who or what made it. Its output does not belong in a complaint as if it were an observation.
- **Construction and aircraft are weak.** 499 and 88 training clips.
- **"Traffic" is a catch-all for machinery.** 33 % of UrbanSound8K's air conditioners are called traffic.
- **Confidence is only meaningful on data like the training data,** and does not drop when the input is noisy.
- **Eight categories.** Footsteps overhead and a neighbour's fan, two of the commonest complaints, are both "other".
- **One sound at a time.** Mixtures are not measured.
- **The false-alarm rate in a quiet room is not measured.**
- **Desktop browsers only** for speed and memory. The microphone path is untested in Safari.

## Reproduce it

You need [uv](https://docs.astral.sh/uv/), Node 22 or later, `zip`, `unzip` and `tar`, and ffmpeg for a few UrbanSound8K files. The datasets are a 31 GB download and need about 100 GB of free disk while unpacking (51 GB afterwards if you delete the archives).

```sh
export NOISE_KIND_DATA=/somewhere/with/space
make reproduce
```

That installs pinned dependencies (`uv.lock`, `package-lock.json`), downloads and verifies the datasets, rebuilds the manifests, runs the leakage checks, trains three seeds, exports and quantises seed 0, evaluates everything, and rewrites `eval/results` and `eval/figures`. After the download, about two hours on an Apple M5 Pro: each training run is 8 minutes, and the robustness sweep is the slow part. `make reference` adds the transformer comparison (a 330 MB model download and about 40 minutes).

Seeds are fixed, but training on Apple's GPU backend is not bit-reproducible. Expect the same numbers to within the seed-to-seed spread, not to the last digit. The released weights are in the repository and the release, with checksums, so the evaluation itself can be repeated exactly.

Without any dataset:

```sh
uv sync && uv run pytest            # front end, splits, taxonomy
npm ci && npm run check             # lint, types, parity tests, build
npm run e2e:install && npm run e2e  # the demo in three browsers
```

## Licence

Code: [MIT](LICENSE). Model weights: [CC BY 4.0](MODEL_LICENSE.md). Security and privacy reports: [SECURITY.md](SECURITY.md).
