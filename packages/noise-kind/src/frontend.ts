/**
 * The audio front end described in spec/frontend.md.
 *
 * This file and noisekind/frontend.py are two implementations of one spec.
 * test/parity.test.ts compares them on fixtures written by the Python side.
 * All arithmetic is float64; the log-mel output is float32.
 */
import { SPEC } from './spec.js';

export const SAMPLE_RATE = SPEC.sample_rate;
export const FRAME_LENGTH = SPEC.frame_length;
export const HOP_LENGTH = SPEC.hop_length;
export const N_MELS = SPEC.n_mels;
export const FRAMES_PER_WINDOW = SPEC.frames_per_window;
export const WINDOW_SAMPLES = SPEC.window_samples;
export const WINDOW_HOP_FRAMES = SPEC.window_hop_frames;

const N_BINS = FRAME_LENGTH / 2 + 1;

function gcd(a: number, b: number): number {
  while (b !== 0) {
    [a, b] = [b, a % b];
  }
  return a;
}

interface ResampleFilter {
  h: Float64Array;
  up: number;
  down: number;
  half: number;
}

const filterCache = new Map<number, ResampleFilter>();

/** Prototype low-pass h[-half..half] for sampleRate -> 16 kHz. */
export function resampleFilter(sampleRate: number): ResampleFilter {
  const cached = filterCache.get(sampleRate);
  if (cached) return cached;
  const g = gcd(sampleRate, SAMPLE_RATE);
  const up = SAMPLE_RATE / g;
  const down = sampleRate / g;
  const scale = Math.max(up, down);
  const half = SPEC.resampler.zero_crossings * scale;
  const rolloff = SPEC.resampler.rolloff;
  const [a0, a1, a2, a3] = SPEC.resampler.window_coefficients as [number, number, number, number];
  const h = new Float64Array(2 * half + 1);
  for (let i = 0; i <= 2 * half; i++) {
    const n = i - half;
    const t = (rolloff * n) / scale;
    const sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
    const p = i / (2 * half);
    const w =
      a0 -
      a1 * Math.cos(2 * Math.PI * p) +
      a2 * Math.cos(4 * Math.PI * p) -
      a3 * Math.cos(6 * Math.PI * p);
    h[i] = up * (rolloff / scale) * sinc * w;
  }
  const filter = { h, up, down, half };
  if (filterCache.size >= 8) filterCache.clear();
  filterCache.set(sampleRate, filter);
  return filter;
}

/** y[k] = sum_n x[n] h[k*down - n*up], with x zero outside its range. */
export function resample(x: ArrayLike<number>, sampleRate: number): Float64Array {
  if (!Number.isInteger(sampleRate) || sampleRate < 4000 || sampleRate > 384000) {
    throw new RangeError(`sampleRate must be an integer from 4000 to 384000, got ${sampleRate}`);
  }
  const { h, up, down, half } = resampleFilter(sampleRate);
  const nIn = x.length;
  const nOut = Math.ceil((nIn * up) / down);
  const y = new Float64Array(nOut);
  for (let k = 0; k < nOut; k++) {
    const c = k * down;
    const lo = Math.max(0, Math.ceil((c - half) / up));
    const hi = Math.min(nIn - 1, Math.floor((c + half) / up));
    let acc = 0;
    let j = c - lo * up + half;
    for (let n = lo; n <= hi; n++, j -= up) {
      acc += (x[n] as number) * (h[j] as number);
    }
    y[k] = acc;
  }
  return y;
}

function hzToMel(f: number): number {
  return 2595 * Math.log10(1 + f / 700);
}

function melToHz(m: number): number {
  return 700 * (10 ** (m / 2595) - 1);
}

interface SparseFilter {
  start: number;
  weights: Float64Array;
}

let melFilters: SparseFilter[] | undefined;

/** Triangular HTK mel filters, peak 1, stored as the non-zero run of each. */
export function melFilterbank(): SparseFilter[] {
  if (melFilters) return melFilters;
  const lo = hzToMel(SPEC.f_min);
  const hi = hzToMel(SPEC.f_max);
  const edges = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    edges[i] = melToHz(lo + (i * (hi - lo)) / (N_MELS + 1));
  }
  const filters: SparseFilter[] = [];
  for (let j = 0; j < N_MELS; j++) {
    const e0 = edges[j] as number;
    const e1 = edges[j + 1] as number;
    const e2 = edges[j + 2] as number;
    const dense = new Float64Array(N_BINS);
    let first = -1;
    let last = -1;
    for (let k = 0; k < N_BINS; k++) {
      const f = (k * SAMPLE_RATE) / FRAME_LENGTH;
      const w = Math.max(0, Math.min((f - e0) / (e1 - e0), (e2 - f) / (e2 - e1)));
      dense[k] = w;
      if (w > 0) {
        if (first < 0) first = k;
        last = k;
      }
    }
    filters.push(
      first < 0
        ? { start: 0, weights: new Float64Array(0) }
        : { start: first, weights: dense.slice(first, last + 1) },
    );
  }
  melFilters = filters;
  return filters;
}

let hann: Float64Array | undefined;
let cosTable: Float64Array | undefined;
let sinTable: Float64Array | undefined;
let bitrev: Uint32Array | undefined;

function fftTables(): void {
  const n = FRAME_LENGTH;
  hann = new Float64Array(n);
  for (let i = 0; i < n; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  cosTable = new Float64Array(n / 2);
  sinTable = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cosTable[i] = Math.cos((2 * Math.PI * i) / n);
    sinTable[i] = Math.sin((2 * Math.PI * i) / n);
  }
  bitrev = new Uint32Array(n);
  const bits = Math.log2(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    bitrev[i] = r >>> 0;
  }
}

/** In-place radix-2 FFT of length FRAME_LENGTH. */
function fft(re: Float64Array, im: Float64Array): void {
  const n = FRAME_LENGTH;
  const cos = cosTable as Float64Array;
  const sin = sinTable as Float64Array;
  for (let size = 2; size <= n; size *= 2) {
    const halfSize = size / 2;
    const step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let j = 0, t = 0; j < halfSize; j++, t += step) {
        const a = start + j;
        const b = a + halfSize;
        const wr = cos[t] as number;
        const wi = -(sin[t] as number);
        const xr = (re[b] as number) * wr - (im[b] as number) * wi;
        const xi = (re[b] as number) * wi + (im[b] as number) * wr;
        re[b] = (re[a] as number) - xr;
        im[b] = (im[a] as number) - xi;
        re[a] = (re[a] as number) + xr;
        im[a] = (im[a] as number) + xi;
      }
    }
  }
}

/**
 * Mel power for a 16 kHz signal: row-major Float64Array of frames x N_MELS.
 * No padding. frames = 1 + floor((length - FRAME_LENGTH) / HOP_LENGTH).
 */
export function melPower(y: ArrayLike<number>): { data: Float64Array; frames: number } {
  if (!hann) fftTables();
  const window = hann as Float64Array;
  const rev = bitrev as Uint32Array;
  const filters = melFilterbank();
  if (y.length < FRAME_LENGTH) return { data: new Float64Array(0), frames: 0 };
  const frames = 1 + Math.floor((y.length - FRAME_LENGTH) / HOP_LENGTH);
  const data = new Float64Array(frames * N_MELS);
  const re = new Float64Array(FRAME_LENGTH);
  const im = new Float64Array(FRAME_LENGTH);
  const power = new Float64Array(N_BINS);
  for (let t = 0; t < frames; t++) {
    const offset = t * HOP_LENGTH;
    for (let i = 0; i < FRAME_LENGTH; i++) {
      re[rev[i] as number] = (y[offset + i] as number) * (window[i] as number);
    }
    im.fill(0);
    fft(re, im);
    for (let k = 0; k < N_BINS; k++) {
      power[k] = (re[k] as number) * (re[k] as number) + (im[k] as number) * (im[k] as number);
    }
    for (let j = 0; j < N_MELS; j++) {
      const { start, weights } = filters[j] as SparseFilter;
      let acc = 0;
      for (let i = 0; i < weights.length; i++)
        acc += (power[start + i] as number) * (weights[i] as number);
      data[t * N_MELS + j] = acc;
    }
  }
  return { data, frames };
}

/** Clips shorter than one window are repeated end to end until they fill one. */
export function tileToWindow(y: Float64Array): Float64Array {
  if (y.length >= WINDOW_SAMPLES) return y;
  const out = new Float64Array(WINDOW_SAMPLES);
  if (y.length === 0) return out;
  for (let i = 0; i < WINDOW_SAMPLES; i++) out[i] = y[i % y.length] as number;
  return out;
}

/** Frame offsets of the analysis windows for a clip of `frames` frames. */
export function windowStarts(frames: number): number[] {
  const last = frames - FRAMES_PER_WINDOW;
  const starts: number[] = [];
  for (let s = 0; s <= last; s += WINDOW_HOP_FRAMES) starts.push(s);
  if (starts[starts.length - 1] !== last) starts.push(last);
  return starts;
}

/**
 * One window of mel power (FRAMES_PER_WINDOW x N_MELS, from `start`) to the
 * model input layout N_MELS x FRAMES_PER_WINDOW: ln(m / mean(m) + floor).
 */
export function logMelWindow(
  mel: Float64Array,
  start: number,
  out: Float32Array,
  outOffset: number,
): void {
  const cells = FRAMES_PER_WINDOW * N_MELS;
  const base = start * N_MELS;
  let sum = 0;
  for (let i = 0; i < cells; i++) sum += mel[base + i] as number;
  const mean = Math.max(sum / cells, SPEC.mean_floor);
  for (let t = 0; t < FRAMES_PER_WINDOW; t++) {
    for (let j = 0; j < N_MELS; j++) {
      out[outOffset + j * FRAMES_PER_WINDOW + t] = Math.log(
        (mel[base + t * N_MELS + j] as number) / mean + SPEC.log_floor,
      );
    }
  }
}

export interface Features {
  /** windows x N_MELS x FRAMES_PER_WINDOW, row-major. */
  data: Float32Array;
  /** Windows in `data`. Silent windows are left out unless every window is silent. */
  windows: number;
  /** True when every window was below the silence floor. `data` then holds all of them. */
  allSilent: boolean;
}

function windowMean(mel: Float64Array, start: number): number {
  const cells = FRAMES_PER_WINDOW * N_MELS;
  const base = start * N_MELS;
  let sum = 0;
  for (let i = 0; i < cells; i++) sum += mel[base + i] as number;
  return sum / cells;
}

/** Samples at any rate to model input. The whole front end. */
export function features(samples: ArrayLike<number>, sampleRate: number): Features {
  const y = tileToWindow(resample(samples, sampleRate));
  const { data: mel, frames } = melPower(y);
  const all = windowStarts(frames);
  const loud = all.filter((s) => windowMean(mel, s) >= SPEC.silence_mean_mel_power);
  const starts = loud.length > 0 ? loud : all;
  const size = N_MELS * FRAMES_PER_WINDOW;
  const data = new Float32Array(starts.length * size);
  starts.forEach((s, w) => {
    logMelWindow(mel, s, data, w * size);
  });
  return { data, windows: starts.length, allSilent: loud.length === 0 };
}
