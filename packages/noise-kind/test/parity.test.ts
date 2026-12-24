import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { features, N_MELS, FRAMES_PER_WINDOW, resample } from '../src/frontend.js';

/**
 * The fixtures are written by tests/make_fixtures.py from the Python reference
 * front end. These tests are the train/serve skew guard: the stated tolerance
 * is 1e-4 in natural-log mel units, and the measured error is printed.
 */
const dir = fileURLToPath(new URL('../../../tests/fixtures/frontend/', import.meta.url));

interface Case {
  name: string;
  sample_rate: number;
  samples: number;
  resampled: number;
  windows: number;
  all_silent: boolean;
}

const index = JSON.parse(readFileSync(`${dir}index.json`, 'utf8')) as Case[];

function f32(path: string): Float32Array {
  const b = readFileSync(path);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4).slice();
}

function pcm(path: string): Float64Array {
  const b = readFileSync(path);
  const i16 = new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2);
  return Float64Array.from(i16, (v) => v / 32768);
}

export const FEATURE_TOLERANCE = 1e-4;
export const RESAMPLE_TOLERANCE = 1e-6;

describe('front end matches the Python reference', () => {
  let worstFeature = 0;
  let worstResample = 0;

  for (const c of index) {
    it(`${c.name} (${c.sample_rate} Hz)`, () => {
      const x = pcm(`${dir}${c.name}.pcm16`);
      expect(x.length).toBe(c.samples);

      const y = resample(x, c.sample_rate);
      const yRef = f32(`${dir}${c.name}.resampled.f32`);
      expect(y.length).toBe(c.resampled);
      let dr = 0;
      for (let i = 0; i < y.length; i++) dr = Math.max(dr, Math.abs(Math.fround(y[i]!) - yRef[i]!));
      worstResample = Math.max(worstResample, dr);
      expect(dr).toBeLessThanOrEqual(RESAMPLE_TOLERANCE);

      const f = features(x, c.sample_rate);
      const ref = f32(`${dir}${c.name}.features.f32`);
      expect(f.windows).toBe(c.windows);
      expect(f.allSilent).toBe(c.all_silent);
      expect(f.data.length).toBe(c.windows * N_MELS * FRAMES_PER_WINDOW);
      expect(ref.length).toBe(f.data.length);
      let df = 0;
      for (let i = 0; i < ref.length; i++) df = Math.max(df, Math.abs(f.data[i]! - ref[i]!));
      worstFeature = Math.max(worstFeature, df);
      expect(df).toBeLessThanOrEqual(FEATURE_TOLERANCE);
    });
  }

  it('reports the measured worst case', () => {
    console.log(
      `front-end parity: worst log-mel difference ${worstFeature.toExponential(2)} (tolerance ${FEATURE_TOLERANCE}), worst resampled-sample difference ${worstResample.toExponential(2)} (tolerance ${RESAMPLE_TOLERANCE})`,
    );
    expect(worstFeature).toBeGreaterThanOrEqual(0);
  });
});
