# Privacy: why this runs on the device, and what still leaks

## Why on the device

The app this model is for, [noise-log](https://github.com/ACHultman/noise-log), is used in bedrooms at night. A microphone that is open there picks up more than the neighbour's subwoofer: conversations, a television, a child crying, the user's own household. "What kind of noise was that" is a useful thing to know. It is not worth sending bedroom audio to a server to find out.

So the model is small enough to run in the page, and the page is built so it cannot send audio even by mistake:

- **The model and the runtime are files on the page's own origin.** There is no API call. There is nothing to configure wrongly.
- **The page's Content Security Policy grants no `connect-src`.** With `default-src 'none'`, the browser refuses every `fetch`, `XMLHttpRequest`, `WebSocket`, `EventSource` and `sendBeacon` from the document. The model reaches the page as a script (base64 inside a JavaScript module), because scripts are governed by `script-src` and need no connection permission.
- **Audio goes microphone → AudioWorklet → Worker and nowhere else.** An `AudioWorkletGlobalScope` has no network API at all. The worklet hands 50 ms chunks to the worker over a `MessagePort`. The main thread never sees samples.
- **The worker keeps two seconds.** It holds a ring buffer of the last 1.96 s, classifies it every half second, and zeroes it when you stop.
- **A test records every request.** `web/e2e/privacy.spec.ts` runs the page in Chromium, Firefox and WebKit, records every request made by the page and its worker, and fails if any request is made after load, if any request ever goes to another origin, or if a `fetch`, XHR or WebSocket from the page is answered. It also cuts the network after load and checks the page still works.

### The worker, which a `<meta>` policy does not cover by itself

A policy in a `<meta>` tag governs the document. A dedicated worker loaded from a URL takes its policy from its own HTTP response, and GitHub Pages does not let me set response headers. I checked rather than assumed: with the worker loaded the ordinary way, `new Worker('worker.js')`, a `fetch` from inside it succeeded in Chromium 161, Firefox 162 and WebKit 27.2, under a document policy of `default-src 'none'`.

A worker created from a `blob:` URL is different: it inherits the policy of the document that created it. So the page starts its worker from a one-line blob that imports the real script. With that, all three engines refuse the worker's `fetch` as well.

The page does not ask you to take this on trust. As the worker finishes loading it tries one request, for `build.json` on its own origin, and the status line reports what the browser did: refused, or not. If a browser ever did not refuse, the page would say so, and the worker's second layer would still apply: once loaded, it replaces `fetch`, `XMLHttpRequest`, `WebSocket`, `EventSource`, `importScripts` and `sendBeacon` with functions that throw. That layer stops accidents; it is not a security boundary.

`web/e2e/privacy.spec.ts` asserts the refusal in each engine. The cost is `worker-src 'self' blob:` in the policy, where `'self'` alone would have looked tidier and enforced less.

What a static host cannot give you is protection from the host. Whoever controls this repository controls the script your browser runs. To pin a version, build `web/dist` from a tagged release and serve it yourself, and send the policy as a real `Content-Security-Policy` header while you are there.

## What the output still leaks

Classifying on the device keeps the audio private. It does not make the labels harmless. A log of labels with timestamps is a record of a household:

- **"Voices" at 02:10, most nights** says someone is awake, or someone visits.
- **"Dog" stops in March** says the dog is gone.
- **"Music" every Friday from one side** points at a particular neighbour, who is a person with privacy interests of their own.
- **The pattern of "nothing"** shows when a home is empty.
- **Probabilities leak more than labels.** A vector of eight calibrated numbers every half second is a coarse acoustic fingerprint. It will not reconstruct speech, but it can show rhythm: turn-taking in a conversation, a television schedule.

So for anything that adopts this model:

1. Store the label and confidence for an incident, not the stream of per-window probabilities.
2. Treat stored labels like the rest of the log: on the device, exportable only by the user, deletable.
3. If a coarse record is ever shared (noise-log has a design note on that), the label is part of what is shared and needs the same thought as the hour and the area.
4. Say plainly when the microphone is on. The model changes nothing about that.

## What the model must never be presented as

**It is not evidence of who or what made a sound.**

- It answers "which of eight kinds does this most resemble", for clips like those it was trained on. It does not identify a source, a place, a person or a dog.
- "Voices, 91 %" does not mean a person spoke. Televisions, radios and podcasts are voices to it. So, sometimes, are cats.
- "Dog, 88 %" does not mean the neighbour's dog. It does not mean a dog.
- The confidence is calibrated on clean recordings from a public dataset. In a bedroom, through a wall, on a phone, the true error rate is higher and unmeasured. A number that says 90 % is not right nine times in ten there.
- It was never tested for, and must not be used for, recognising speakers, words, languages, or anything about the people heard.

In noise-log the user says what the noise was. The model's label, if adopted, should be a suggestion the user can accept or change, shown as "the app's guess", stored as such, and left out of the declaration a user signs. A report that goes to a landlord or a tribunal should carry what the person heard and wrote. The measured level and the times are the record. A classifier's opinion is not.
