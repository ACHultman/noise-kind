import type { Classification, ModelMeta } from '../../packages/noise-kind/src/index.js';

/** Main thread to worker. */
export type ToWorker =
  | { type: 'init'; variant: 'int8' | 'fp32' }
  | { type: 'classify'; id: number; samples: Float32Array; sampleRate: number }
  | { type: 'stream-start'; port: MessagePort; sampleRate: number }
  | { type: 'stream-stop' }
  | { type: 'bench'; runs: number };

export interface Timing {
  /** Front end and model together, milliseconds, for this input on this device. */
  totalMs: number;
}

export interface BenchResult {
  runs: number;
  /** One classification of 1.96 s of 48 kHz audio, front end and model, per run. */
  classifyMs: number[];
  /** The front end by itself on the same input, per run. */
  featuresMs: number[];
  /** Each loop timed on one pair of clock readings, so a coarse clock costs at most 1 ms in total. */
  classifyTotalMs: number;
  featuresTotalMs: number;
  loadMs: number;
  wasmMemoryBytes: number | null;
  modelBytes: number;
  wasmBytes: number;
}

/** Worker to main thread. */
export type FromWorker =
  | { type: 'ready'; meta: ModelMeta; loadMs: number; modelBytes: number; networkBlocked: boolean }
  | { type: 'result'; id: number; result: Classification; timing: Timing }
  | { type: 'stream-result'; result: Classification; timing: Timing; level: number }
  | { type: 'bench-result'; bench: BenchResult }
  | { type: 'error'; message: string };
