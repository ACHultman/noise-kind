import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  createClassifier,
  LABELS,
  pool,
  type Classifier,
  type ModelMeta,
  type OrtLike,
} from '../src/index.js';

/**
 * The whole stack against Python: same waveform in, same probabilities out.
 * tests/fixtures/classify/expected.json is written by export/write_meta.py with the
 * Python front end and Python onnxruntime. Here the TypeScript front end feeds
 * onnxruntime-node. The browser tests repeat this with onnxruntime-web.
 */
const root = fileURLToPath(new URL('../../../', import.meta.url));
const modelDir = `${root}packages/noise-kind/model/`;

interface Answer {
  sample_rate: number;
  label: string;
  best: string | null;
  confidence: number;
  probabilities: Record<string, number>;
  windows: number;
}

const expected = JSON.parse(
  readFileSync(`${root}tests/fixtures/classify/expected.json`, 'utf8'),
) as Record<'int8' | 'fp32', Record<string, Answer>>;

function loadMeta(variant: string): ModelMeta {
  return JSON.parse(readFileSync(`${modelDir}noise-kind.${variant}.json`, 'utf8')) as ModelMeta;
}

function samplesFor(id: string): Float64Array {
  if (id.startsWith('fixture:')) {
    const b = readFileSync(`${root}tests/fixtures/frontend/${id.slice(8)}.pcm16`);
    return Float64Array.from(
      new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2),
      (v) => v / 32768,
    );
  }
  const wav = readFileSync(`${root}web/clips/${id.slice(5)}.wav`);
  const body = wav.subarray(44);
  return Float64Array.from(
    new Int16Array(body.buffer, body.byteOffset, body.byteLength / 2),
    (v) => v / 32768,
  );
}

// Same model file, different front-end implementation, and whatever CPU this runs on.
// The 8-bit tolerance was 5e-3 until CI ran on an x86 CPU without VNNI and the answers moved
// by far more than that: see the note on reduce_range in export/export_onnx.py. Since the fix
// the measured difference is 1e-16 on arm64, x86 with and without VNNI, and WebAssembly.
const TOLERANCE = { fp32: 1e-4, int8: 1e-3 };

for (const variant of ['int8', 'fp32'] as const) {
  describe(`${variant} model through the TypeScript package`, () => {
    let classifier: Classifier;
    let worst = 0;

    beforeAll(async () => {
      classifier = await createClassifier({
        ort: ort,
        model: readFileSync(`${modelDir}noise-kind.${variant}.onnx`),
        meta: loadMeta(variant),
      });
    });

    for (const [id, want] of Object.entries(expected[variant])) {
      it(`${id} matches Python`, async () => {
        if (id.startsWith('clip:') && !existsSync(`${root}web/clips/${id.slice(5)}.wav`)) return;
        const got = await classifier.classify(samplesFor(id), want.sample_rate);
        expect(got.label).toBe(want.label);
        expect(got.best).toBe(want.best);
        expect(got.windows).toBe(want.windows);
        for (const label of LABELS) {
          const d = Math.abs(got.probabilities[label] - (want.probabilities[label] ?? NaN));
          worst = Math.max(worst, d);
          expect(d).toBeLessThanOrEqual(TOLERANCE[variant]);
        }
      });
    }

    it('reports the measured worst case', () => {
      console.log(
        `${variant}: worst probability difference from Python ${worst.toExponential(2)} (tolerance ${TOLERANCE[variant]})`,
      );
      expect(worst).toBeLessThanOrEqual(TOLERANCE[variant]);
    });
  });
}

describe('classify', () => {
  let classifier: Classifier;
  const meta = loadMeta('int8');
  const model = readFileSync(`${modelDir}noise-kind.int8.onnx`);

  beforeAll(async () => {
    classifier = await createClassifier({ ort: ort, model, meta });
  });

  it('returns probabilities that sum to one and a confidence equal to the largest', async () => {
    const r = await classifier.classify(samplesFor('fixture:chirp-44k1'), 44100);
    const values = Object.values(r.probabilities);
    expect(values.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(r.confidence).toBeCloseTo(Math.max(...values), 12);
    expect(Object.keys(r.probabilities)).toEqual([...LABELS]);
  });

  it('is unchanged by gain', async () => {
    const x = samplesFor('fixture:white-noise-48k');
    const a = await classifier.classify(x, 48000);
    const b = await classifier.classify(
      x.map((v) => v * 0.01),
      48000,
    );
    for (const label of LABELS)
      expect(b.probabilities[label]).toBeCloseTo(a.probabilities[label], 3);
  });

  it('says not_sure below the threshold and keeps the best guess', async () => {
    const strict = await createClassifier({ ort: ort, model, meta: { ...meta, threshold: 1 } });
    const r = await strict.classify(samplesFor('fixture:chirp-44k1'), 44100);
    expect(r.label).toBe('not_sure');
    expect(LABELS).toContain(r.best);
    const lax = await createClassifier({ ort: ort, model, meta: { ...meta, threshold: 0 } });
    expect((await lax.classify(samplesFor('fixture:chirp-44k1'), 44100)).label).toBe(r.best);
  });

  it('reports silence without running the model', async () => {
    const r = await classifier.classify(new Float32Array(32000), 16000);
    expect(r).toEqual({
      label: 'silence',
      best: null,
      confidence: 0,
      probabilities: Object.fromEntries(LABELS.map((l) => [l, 0])),
      windows: 0,
    });
  });

  it('accepts a plain array, a Float32Array and a very short clip', async () => {
    const x = Array.from(samplesFor('fixture:short-tone-tiled-48k'));
    const a = await classifier.classify(x, 48000);
    const b = await classifier.classify(Float32Array.from(x), 48000);
    expect(a.windows).toBe(1);
    expect(b.best).toBe(a.best);
  });

  it('refuses bad input', async () => {
    await expect(classifier.classify([0.1, 0.2], 44100.5)).rejects.toThrow(RangeError);
    await expect(classifier.classify([0.1, 0.2], 100)).rejects.toThrow(RangeError);
    await expect(classifier.classify(new Float32Array(16000 * 121), 16000)).rejects.toThrow(
      /longer than/,
    );
    const bad = new Float32Array(32000).fill(0.1);
    bad[100] = NaN;
    await expect(classifier.classify(bad, 16000)).rejects.toThrow(/NaN/);
  });

  it('refuses metadata it does not understand', async () => {
    const o = ort as unknown as OrtLike;
    await expect(
      createClassifier({ ort: o, model, meta: { ...meta, frontend_version: 2 } }),
    ).rejects.toThrow(/front end version/);
    await expect(
      createClassifier({ ort: o, model, meta: { ...meta, labels: ['a'] } }),
    ).rejects.toThrow(/labels/);
    await expect(
      createClassifier({ ort: o, model, meta: { ...meta, temperature: 0 } }),
    ).rejects.toThrow(/temperature/);
  });
});

describe('pool', () => {
  it('averages softmax over windows with temperature', () => {
    const logits = new Float32Array(16);
    logits[0] = 10; // window 0 is sure of class 0
    logits[8 + 1] = 10; // window 1 is sure of class 1
    const p = pool(logits, 2, 1);
    expect(p[0]).toBeCloseTo(0.5, 3);
    expect(p[1]).toBeCloseTo(0.5, 3);
    const flat = pool(logits, 2, 100);
    expect(flat[0]).toBeCloseTo(1 / 8, 1);
    expect([...p].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
  });
});
