/** Clips made in the page from arithmetic, so the demo has sounds with no licence at all. */

export interface Clip {
  id: string;
  title: string;
  credit: string;
  sampleRate: number;
  samples: Float32Array;
}

function noise(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
}

const RATE = 16000;

function siren(): Float32Array {
  const out = new Float32Array(RATE * 4);
  let phase = 0;
  for (let i = 0; i < out.length; i++) {
    const t = i / RATE;
    const f = 950 + 450 * Math.sin(2 * Math.PI * 0.8 * t);
    phase += (2 * Math.PI * f) / RATE;
    out[i] = 0.3 * (Math.sin(phase) + 0.4 * Math.sin(2 * phase) + 0.2 * Math.sin(3 * phase));
  }
  return out;
}

function bass(): Float32Array {
  const out = new Float32Array(RATE * 4);
  const beat = RATE / 2;
  const notes = [55, 55, 65.4, 49];
  for (let i = 0; i < out.length; i++) {
    const inBeat = (i % beat) / RATE;
    const kick =
      Math.sin(2 * Math.PI * (45 + 60 * Math.exp(-inBeat * 30)) * inBeat) * Math.exp(-inBeat * 9);
    const note = notes[Math.floor(i / (2 * beat)) % notes.length] as number;
    const line = 0.5 * Math.sin((2 * Math.PI * note * i) / RATE);
    out[i] = 0.45 * kick + 0.25 * line;
  }
  return out;
}

function hiss(): Float32Array {
  const out = new Float32Array(RATE * 3);
  const r = noise(7);
  let low = 0;
  for (let i = 0; i < out.length; i++) {
    low = 0.98 * low + 0.02 * r();
    out[i] = 0.15 * r() + 2 * low;
  }
  return out;
}

export function syntheticClips(): Clip[] {
  return [
    {
      id: 'synth-siren',
      title: 'Siren (synthetic)',
      credit: 'synthesised in this page',
      sampleRate: RATE,
      samples: siren(),
    },
    {
      id: 'synth-bass',
      title: 'Kick and bass (synthetic)',
      credit: 'synthesised in this page',
      sampleRate: RATE,
      samples: bass(),
    },
    {
      id: 'synth-hiss',
      title: 'Hiss (synthetic)',
      credit: 'synthesised in this page',
      sampleRate: RATE,
      samples: hiss(),
    },
  ];
}

/**
 * The same simulation as the 'wall250-f10'-style rows of the robustness table,
 * at 400 Hz: a 12 dB/octave Butterworth low-pass, then pink-ish noise 15 dB under.
 */
export function muffle(samples: Float32Array, sampleRate: number): Float32Array {
  const w = Math.tan((Math.PI * 400) / sampleRate);
  const norm = 1 / (1 + Math.SQRT2 * w + w * w);
  const b0 = w * w * norm;
  const a1 = 2 * (w * w - 1) * norm;
  const a2 = (1 - Math.SQRT2 * w + w * w) * norm;
  const out = new Float32Array(samples.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  let power = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i] as number;
    const y = b0 * (x + 2 * x1 + x2) - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x;
    y2 = y1;
    y1 = y;
    out[i] = y;
    power += y * y;
  }
  const rms = Math.sqrt(power / Math.max(1, out.length));
  const r = noise(99);
  let low = 0;
  let noisePower = 0;
  const floor = new Float32Array(out.length);
  for (let i = 0; i < out.length; i++) {
    low = 0.95 * low + 0.05 * r();
    floor[i] = r() * 0.3 + low * 3;
    noisePower += (floor[i] as number) ** 2;
  }
  const scale = (rms * 10 ** (-15 / 20)) / Math.sqrt(noisePower / Math.max(1, out.length) + 1e-20);
  for (let i = 0; i < out.length; i++) out[i] = (out[i] as number) + (floor[i] as number) * scale;
  return out;
}
