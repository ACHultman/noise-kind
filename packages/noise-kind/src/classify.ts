import { features, FRAMES_PER_WINDOW, N_MELS } from './frontend.js';
import { SPEC } from './spec.js';

export const LABELS = [
  'construction',
  'music',
  'traffic',
  'dog',
  'voices',
  'alarm',
  'aircraft',
  'other',
] as const;

export type Label = (typeof LABELS)[number];

/** The JSON file shipped next to the model. Written by export/export_onnx.py. */
export interface ModelMeta {
  name: string;
  version: string;
  frontend_version: number;
  labels: readonly string[];
  /** Softmax temperature fitted on held-out validation clips. */
  temperature: number;
  /** Below this calibrated confidence the answer is 'not_sure'. Chosen on validation clips. */
  threshold: number;
  input: string;
  output: string;
}

/** The two things this package needs from onnxruntime-web or onnxruntime-node. */
export interface OrtLike {
  InferenceSession: {
    create(model: Uint8Array, options?: Record<string, unknown>): Promise<SessionLike>;
  };
  Tensor: new (type: 'float32', data: Float32Array, dims: readonly number[]) => unknown;
}

export interface SessionLike {
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown }>>;
  release?(): Promise<void>;
}

export interface Classification {
  /**
   * The category, or 'not_sure' when the calibrated confidence is under the
   * model's threshold, or 'silence' when there was nothing to classify.
   */
  label: Label | 'not_sure' | 'silence';
  /** The most probable category, whatever the threshold says. Null for silence. */
  best: Label | null;
  /** Calibrated probability of `best`, 0 to 1. 0 for silence. */
  confidence: number;
  /** Calibrated probability of every category. All 0 for silence. */
  probabilities: Record<Label, number>;
  /** How many 1.96 s windows were averaged. */
  windows: number;
}

export interface Classifier {
  /**
   * Classify mono samples in [-1, 1] at any sample rate from 4 kHz to 384 kHz.
   * Clips shorter than 1.96 s are repeated to fill one window; longer clips are
   * cut into half-overlapping windows whose probabilities are averaged.
   */
  classify(samples: ArrayLike<number>, sampleRate: number): Promise<Classification>;
  readonly meta: ModelMeta;
  release(): Promise<void>;
}

export interface ClassifierOptions {
  /** `import * as ort from 'onnxruntime-web'` (or onnxruntime-node). */
  ort: OrtLike;
  /** The bytes of noise-kind.int8.onnx or noise-kind.fp32.onnx. */
  model: Uint8Array;
  /** The parsed noise-kind.json that came with the model. */
  meta: ModelMeta;
  /** Passed to InferenceSession.create. */
  sessionOptions?: Record<string, unknown>;
  /** Longest input accepted, in seconds. Default 120. */
  maxSeconds?: number;
}

function zeroProbabilities(): Record<Label, number> {
  return Object.fromEntries(LABELS.map((l) => [l, 0])) as Record<Label, number>;
}

/** Mean over windows of softmax(logits / T). Exported for tests. */
export function pool(logits: Float32Array, windows: number, temperature: number): Float64Array {
  const k = LABELS.length;
  const mean = new Float64Array(k);
  for (let w = 0; w < windows; w++) {
    let max = -Infinity;
    for (let c = 0; c < k; c++) max = Math.max(max, (logits[w * k + c] as number) / temperature);
    let sum = 0;
    const e = new Float64Array(k);
    for (let c = 0; c < k; c++) {
      e[c] = Math.exp((logits[w * k + c] as number) / temperature - max);
      sum += e[c] as number;
    }
    for (let c = 0; c < k; c++) mean[c] = (mean[c] as number) + (e[c] as number) / sum / windows;
  }
  return mean;
}

export async function createClassifier(options: ClassifierOptions): Promise<Classifier> {
  const { ort, meta } = options;
  const maxSeconds = options.maxSeconds ?? 120;
  if (meta.frontend_version !== SPEC.version) {
    throw new Error(
      `model was trained with front end version ${meta.frontend_version}, this package implements version ${SPEC.version}`,
    );
  }
  if (meta.labels.length !== LABELS.length || meta.labels.some((l, i) => l !== LABELS[i])) {
    throw new Error('model labels do not match this package');
  }
  if (!(meta.temperature > 0) || !(meta.threshold >= 0 && meta.threshold <= 1)) {
    throw new Error('model metadata has an invalid temperature or threshold');
  }
  const session = await ort.InferenceSession.create(options.model, options.sessionOptions);

  return {
    meta,
    async classify(samples, sampleRate) {
      if (samples.length > maxSeconds * sampleRate) {
        throw new RangeError(`input is longer than ${maxSeconds} s`);
      }
      const f = features(samples, sampleRate);
      for (let i = 0; i < f.data.length; i++) {
        if (!Number.isFinite(f.data[i])) throw new RangeError('samples contain NaN or infinity');
      }
      if (f.allSilent) {
        return {
          label: 'silence',
          best: null,
          confidence: 0,
          probabilities: zeroProbabilities(),
          windows: 0,
        };
      }
      const input = new ort.Tensor('float32', f.data, [f.windows, 1, N_MELS, FRAMES_PER_WINDOW]);
      const result = await session.run({ [meta.input]: input });
      const logits = result[meta.output]?.data;
      if (!(logits instanceof Float32Array) || logits.length !== f.windows * LABELS.length) {
        throw new Error('model returned an unexpected output');
      }
      const p = pool(logits, f.windows, meta.temperature);
      let top = 0;
      for (let c = 1; c < LABELS.length; c++) if ((p[c] as number) > (p[top] as number)) top = c;
      const best = LABELS[top] as Label;
      const confidence = p[top] as number;
      const probabilities = zeroProbabilities();
      LABELS.forEach((l, c) => {
        probabilities[l] = p[c] as number;
      });
      return {
        label: confidence >= meta.threshold ? best : 'not_sure',
        best,
        confidence,
        probabilities,
        windows: f.windows,
      };
    },
    async release() {
      await session.release?.();
    },
  };
}
