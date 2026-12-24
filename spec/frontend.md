# The front end, version 1

This is the only description of how audio becomes model input. Two programs implement it:

- `noisekind/frontend.py`, used for training and every number in this repository.
- `packages/noise-kind/src/frontend.ts`, used in the browser.

The constants are in [`frontend.json`](frontend.json). Python reads that file. TypeScript reads `src/spec.ts`, which `scripts/sync-spec.mjs` writes from it, and `npm run lint` fails if the two differ.

If the two programs disagree, the model sees different pictures in training and in use, and nothing reports an error. So the agreement is tested. See "Agreement" at the end.

All arithmetic is IEEE 754 double precision. The result is rounded to single precision at the very end.

## Input

Mono samples `x[0..N-1]` as real numbers, nominally in [-1, 1], at an integer sample rate `fs` from 4000 to 384000 Hz. Stereo is averaged to mono before this point. 16-bit PCM is divided by 32768.

## 1. Resample to 16 kHz

Let `g = gcd(fs, 16000)`, `L = 16000 / g`, `M = fs / g`, `S = max(L, M)`, `H = 32 S`.

The prototype low-pass filter, for integer `n` from `-H` to `H`:

```
h[n] = L · (r / S) · sinc(r n / S) · w[n]          r = 0.95
sinc(t) = sin(πt) / (πt),  sinc(0) = 1
w[n] = a0 − a1 cos(2πp) + a2 cos(4πp) − a3 cos(6πp),   p = (n + H) / (2H)
(a0, a1, a2, a3) = (0.35875, 0.48829, 0.14128, 0.01168)   (4-term Blackman-Harris)
```

The output has `K = ceil(N L / M)` samples:

```
y[k] = Σ_n x[n] · h[k M − n L]        k = 0 .. K−1
```

with `x` taken as zero outside `0..N-1` and `h` as zero outside `−H..H`.

This runs even when `fs` is already 16000 (then `L = M = 1` and it is a 65-tap low-pass). Every input therefore gets the same response: flat within 0.01 dB to 6.5 kHz, 0.1 dB down at 7 kHz, 6 dB down at 7.6 kHz, more than 100 dB down from 9 kHz. The mel filters stop at 7 kHz, so nothing that aliases lands in them.

## 2. Short clips

If `K < 31424`, repeat `y` end to end and cut at 31424 samples. An empty input becomes 31424 zeros.

## 3. Frames and power spectrum

Frames of 1024 samples every 320 samples (64 ms every 20 ms), with no padding at either end:

```
T = 1 + floor((K − 1024) / 320)
frame_t[i] = y[320 t + i] · (0.5 − 0.5 cos(2π i / 1024))      i = 0 .. 1023     (periodic Hann)
P_t[b] = |DFT(frame_t)[b]|²                                    b = 0 .. 512
```

No scaling by the window sum. Step 5 removes any constant factor.

## 4. Mel filters

64 triangular filters with peak 1, equally spaced on the HTK mel scale from 40 Hz to 7000 Hz:

```
mel(f) = 2595 log10(1 + f / 700)
e_i = mel⁻¹( mel(40) + i · (mel(7000) − mel(40)) / 65 )        i = 0 .. 65
W[j][b] = max(0, min( (f_b − e_j) / (e_{j+1} − e_j),  (e_{j+2} − f_b) / (e_{j+2} − e_{j+1}) ))     f_b = 15.625 b
m_t[j] = Σ_b W[j][b] · P_t[b]                                   j = 0 .. 63
```

The lowest filter is centred near 68 Hz and spans three or four bins. That is why the frame is 1024 samples and not 512: with 31 Hz bins the bottom filters would be empty, and the product cares about bass.

## 5. Windows, silence, and gain normalisation

A window is 96 consecutive frames: 31424 samples, 1.964 s. Windows start every 48 frames, plus one final window flush with the end if the last regular one does not reach it:

```
starts = 0, 48, 96, … while start + 96 ≤ T;  then T − 96 if it is not already there
```

For each window let `μ` be the mean of its 96 × 64 values of `m`.

- If `μ < 5·10⁻⁵` the window is **silent** and is left out. That level is white noise at about −77 dB relative to full scale: digital silence and little else. If every window is silent, all are kept and the clip is reported as silence, not classified.
- Otherwise the model input is

```
X[j][t] = ln( m_t[j] / max(μ, 10⁻³⁰) + 10⁻⁵ )
```

as a 64 × 96 array of single-precision numbers, mel index first.

Dividing by `μ` makes the input independent of gain. A recording played 30 dB quieter gives the same `X`, up to rounding. Phones apply unknown gain and the app cannot calibrate it, so the model is not allowed to use it. The floor of 10⁻⁵ sits 50 dB under the window's mean.

## 6. Clip probability

The model maps each window to 8 logits. The clip's probabilities are the mean over its windows of `softmax(logits / T)`, with `T` the temperature in the model's metadata.

## Agreement

`tests/make_fixtures.py` writes ten waveforms (noise, a chirp, bass under hiss, clicks, a short tone, a clipped tone, 8 kHz telephone audio, quiet noise, digital silence, and an event followed by digital silence; rates from 8 to 96 kHz) as 16-bit PCM, with the Python front end's resampled signal and features for each.

- `tests/test_frontend.py` checks that the Python code still produces those files, that the fast resampler equals the defining sum above to 10⁻¹², and the filter responses quoted in step 1.
- `packages/noise-kind/test/parity.test.ts` runs the TypeScript front end on the same PCM and compares.

The stated tolerance is **10⁻⁴ in `X`** (natural-log units; 0.0004 dB) and 10⁻⁶ in resampled samples. The measured difference on the fixtures is zero: the single-precision outputs are identical. The two sides sum in different orders and use different FFTs, so identical is luck that the double-precision differences (around 10⁻¹⁴) never straddle a rounding boundary. The tolerance is what I rely on.

A further test runs whole clips through both stacks, front end and ONNX model, and compares probabilities. See `packages/noise-kind/test/classify.test.ts`.

## What is not covered

- Decoding. The browser's `decodeAudioData` and Python's `soundfile` can differ for compressed formats. The fixtures are PCM.
- Resampling done by someone else. If the browser resamples the microphone to the `AudioContext` rate, that happens before this front end, with the browser's filter.
- Streaming. The demo classifies the most recent 2 s as one block every half second. The block's edges see the resampler's zero padding, about 2 ms at each end, which a training clip sees only at its true start and end.
