# Using noise-kind in noise-log

This is a note, not a patch. I have not changed noise-log. I read its source at v0.1.0 to write this, and the file names below are from that version.

## What it would add

While a measurement runs, noise-log would show a guess at the kind of sound, and preselect the category on the entry form. The person can change it, and their choice is what the log records. Nothing else about the app changes: no audio leaves the phone today, and none would after.

## What has to change in noise-log

**1. The policy needs one more token.** noise-log's `index.html` has `script-src 'self'`. WebAssembly will not compile under that. It needs `script-src 'self' 'wasm-unsafe-eval'`, which permits WebAssembly and nothing else: `eval()` stays blocked. The test in `test/e2e/shell.spec.ts` that pins the policy needs the same edit. This is the only loosening, and it is worth saying so in noise-log's privacy notes.

**2. Samples have to reach a worker.** `src/app/audio/meter.worklet.ts` deliberately posts numbers about the samples and never the samples. The classifier needs two seconds of samples, and running the model on the audio thread would cause dropouts. The way to keep the existing guarantee is a `MessageChannel` from the worklet to a classifier worker, so samples go audio thread to worker and never touch the page's main thread. `web/src/capture.worklet.ts` and `web/src/worker.ts` in this repository do exactly that and are short enough to copy. The worker keeps a ring of the last 1.96 s and classifies twice a second.

The comment in the meter worklet, "Samples never leave this scope", would then be false and needs rewriting to say where they go and that they are overwritten two seconds later.

**3. Start the worker from a blob.** A worker loaded from a URL does not inherit the page's `<meta>` policy. One started from a blob does. See [privacy.md](privacy.md). noise-log allows `connect-src 'self'` for its clock check, so the blob needs `worker-src 'self' blob:`.

**4. Ship the files from noise-log's own origin.** The model (about a quarter of a megabyte), `noise-kind.int8.json`, and onnxruntime-web's `.wasm` (about 15 MB, the single-threaded build is enough). Add them to the service worker's precache list or the feature will not work offline, and load them only when a measurement first starts so the app's first paint is not 15 MB heavier.

**5. Keep the capture constraints as they are.** noise-log already asks for `autoGainControl`, `noiseSuppression` and `echoCancellation` off. That is what the model wants. Where a browser ignores the request and applies them anyway, the answer gets worse: see the gain and band-limit rows of the robustness table.

## Code

```ts
import * as ort from 'onnxruntime-web/wasm';
import { createClassifier } from 'noise-kind';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = '/vendor/ort/'; // same origin

const classifier = await createClassifier({
  ort,
  model: new Uint8Array(await (await fetch('/vendor/noise-kind.int8.onnx')).arrayBuffer()),
  meta: await (await fetch('/vendor/noise-kind.int8.json')).json(),
});

// samples: the last two seconds from the worklet, at the AudioContext's own rate.
const answer = await classifier.classify(samples, audioContext.sampleRate);
// { label: 'music', best: 'music', confidence: 0.91, probabilities: {...}, windows: 1 }
```

`classify` resamples. Do not resample first.

## Mapping to noise-log's categories

noise-log has nine categories. The model has eight. They do not line up one to one.

| noise-kind            | noise-log `Category` | Note                                                                              |
| --------------------- | -------------------- | --------------------------------------------------------------------------------- |
| `construction`        | `construction`       |                                                                                   |
| `music`               | `music`              |                                                                                   |
| `voices`              | `voices`             |                                                                                   |
| `traffic`             | `vehicles`           |                                                                                   |
| `aircraft`            | `vehicles`           | noise-log has no aircraft category                                                |
| `dog`                 | `animals`            | the model knows dogs only                                                         |
| `alarm`               | `alarm`              |                                                                                   |
| `other`               | no suggestion        | "other" here means "none of my seven", not noise-log's "Other"                    |
| `not_sure`, `silence` | no suggestion        |                                                                                   |
| none                  | `impact`             | footsteps and thumps are in the model's "other". It cannot suggest this.          |
| none                  | `machinery`          | fans and ventilation are in the model's "other", and it often calls them traffic. |

The two missing categories matter. Footsteps from upstairs and a neighbour's ventilation are two of the most common reasons to keep a noise log. The model was not trained to name either, and a suggestion box that never offers them would nudge people away from the right answer. I would show no suggestion at all when the answer is `other`, and say on the form that the app can only suggest some categories.

## Rules for showing it

- Show the suggestion only when `label` is one of the seven. Never show `best` when `label` is `not_sure`.
- Take the vote over the whole measurement, not the last window. Sum the per-window probabilities, weighted by level if you like, and suggest only if one category wins clearly.
- Word it as the app's guess: "Sounds like: music (the app's guess)". Preselect, never lock.
- Store the person's choice in `category` as now. If the guess is stored at all, store it in a separate field with the model version, e.g. `suggested: { label, confidence, model: 'noise-kind 0.1.0' }`, and keep it out of the PDF report unless it is labelled as a guess.
- Do not use the output anywhere that reads as a finding. noise-log's reports go to landlords and tribunals. A classifier's label is not evidence of what the sound was, and it says nothing about who made it. The person who heard it is the witness.

## What I would want measured first

The model is untested on phones. Before this ships in noise-log I would want the validation described in the model card: real recordings, in real rooms, from the phones people use, labelled by the person who was there. Until then the feature belongs behind a setting that is off by default and described as experimental.
