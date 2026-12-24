# noise-kind

Give it a couple of seconds of sound. It says what kind of noise that is: construction, music, traffic, dog, voices, alarm, aircraft, or other. It runs where you call it, on a quarter-megabyte ONNX model, and makes no network requests.

It was tested on clean recordings made close to the source. How it does on a phone in a bedroom is not measured. Read the [model card](https://github.com/ACHultman/noise-kind/blob/main/MODEL_CARD.md) before you rely on it.

This package is not on npm yet. Install it from the tarball attached to a [release](https://github.com/ACHultman/noise-kind/releases):

```sh
npm install ./noise-kind-0.1.0.tgz onnxruntime-web
```

## Use

```ts
import * as ort from 'onnxruntime-web/wasm';
import { createClassifier } from 'noise-kind';

const classifier = await createClassifier({
  ort,
  model, // Uint8Array: the bytes of model/noise-kind.int8.onnx
  meta, // the parsed model/noise-kind.int8.json
});

const answer = await classifier.classify(samples, sampleRate);
```

`samples` is mono audio in the range -1 to 1, as a `Float32Array` or any array of numbers, at any sample rate from 4 kHz to 384 kHz. The package resamples. Anything from a fraction of a second to two minutes is accepted; two to ten seconds is what it was tested on.

```ts
{
  label: 'music',        // or 'not_sure', or 'silence'
  best: 'music',         // the most probable category, whatever the threshold says
  confidence: 0.91,      // calibrated probability of `best`
  probabilities: { construction: 0.01, music: 0.91, /* ... */ },
  windows: 3,            // how many 1.96 s windows were averaged
}
```

- `label` is `'not_sure'` when `confidence` is under the threshold that ships in the model's JSON file. The threshold was chosen on validation clips so that answers given were right about nine times in ten on that set. Treat `not_sure` as an answer. Do not fall back to `best`.
- `label` is `'silence'` when the input is digital silence or close to it (under about -77 dBFS).
- `other` means "none of the seven", and it is the most common right answer.

In Node, pass `onnxruntime-node` instead. The package itself has no dependencies; you bring the runtime.

## What is in the box

| File                         | What                                                                                                         |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `dist/`                      | The front end (resampler, FFT, mel filter bank) and the classifier wrapper. Under 3 kB minified and gzipped. |
| `model/noise-kind.int8.onnx` | The 8-bit model. Use this one.                                                                               |
| `model/noise-kind.fp32.onnx` | The same model in float, three times the size, for comparison.                                               |
| `model/noise-kind.*.json`    | Labels, temperature, threshold, front-end version. Must travel with its model.                               |
| `model/SHA256SUMS`           | Checksums of the above.                                                                                      |

`noise-kind/frontend` exports the feature code by itself (`features(samples, sampleRate)`), if you want log-mel windows and no model.

## The front end is part of the model

The model was trained on features computed one way. This package computes them the same way, to the bit: on ten test signals its float32 output is identical to the Python implementation's, and the test suite fails if any value differs by more than 1e-4. The specification is in [spec/frontend.md](https://github.com/ACHultman/noise-kind/blob/main/spec/frontend.md). `createClassifier` refuses a model whose front-end version it does not implement.

## Limits

- It names a kind of sound. It does not know who or what made it, and its output is not evidence of anything.
- It will be worse through a wall, with a phone's automatic gain on, or in a noisy room. The repository's robustness table says how much worse under simulation. Nobody has measured it on real phones.
- It knows eight categories. Footsteps, a fan, a slammed door and a washing machine are all "other", and the model sometimes calls them something else.

## Licences

The code is MIT. The model files in `model/` are CC BY 4.0: see `MODEL_LICENSE.md`, which also says what attribution to give.
