/**
 * The classifier worker. Loads onnxruntime-web's WebAssembly build and the
 * model from scripts on this origin, then answers classify requests and
 * classifies a microphone stream every half second.
 */
import * as ort from 'onnxruntime-web/wasm';
import {
  createClassifier,
  features,
  WINDOW_SAMPLES,
  SAMPLE_RATE,
  type Classifier,
  type ModelMeta,
} from '../../packages/noise-kind/src/index.js';
import type { BenchResult, FromWorker, Timing, ToWorker } from './protocol.js';

declare const self: DedicatedWorkerGlobalScope;

function send(message: FromWorker): void {
  self.postMessage(message);
}

function decodeBase64(text: string): Uint8Array {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

// Remember the WebAssembly memory so its size can be reported. Browsers give a
// page no other portable way to see what the runtime holds.
let wasmMemory: WebAssembly.Memory | null = null;
const instantiate = WebAssembly.instantiate.bind(WebAssembly);
WebAssembly.instantiate = (async (
  source: BufferSource | WebAssembly.Module,
  imports?: WebAssembly.Imports,
) => {
  const result = (await instantiate(source as BufferSource, imports)) as
    WebAssembly.WebAssemblyInstantiatedSource | WebAssembly.Instance;
  const instance = 'instance' in result ? result.instance : result;
  // The memory is exported by a single-threaded build and imported by a threaded one.
  const candidates: unknown[] = [...Object.values(instance.exports)];
  for (const module of Object.values(imports ?? {})) candidates.push(...Object.values(module));
  for (const value of candidates) {
    if (value instanceof WebAssembly.Memory) wasmMemory = value;
  }
  return result;
}) as typeof WebAssembly.instantiate;

/**
 * Once everything is loaded the worker has no further use for the network.
 * Replace the ways of reaching it with functions that throw. This is a second
 * layer, not a security boundary: the first is the page's policy, which this
 * worker inherits because it is started from a blob (see main.ts), and the
 * check is the request-recording test.
 */
function dropNetwork(): void {
  const refuse = (name: string) => () => {
    throw new Error(`${name} is disabled in this worker`);
  };
  const scope = self as unknown as Record<string, unknown>;
  for (const name of [
    'fetch',
    'XMLHttpRequest',
    'WebSocket',
    'EventSource',
    'importScripts',
    'WebTransport',
  ]) {
    try {
      Object.defineProperty(scope, name, {
        value: refuse(name),
        writable: false,
        configurable: false,
      });
    } catch {
      scope[name] = refuse(name);
    }
  }
  const nav = self.navigator as unknown as Record<string, unknown>;
  if ('sendBeacon' in nav) nav['sendBeacon'] = refuse('sendBeacon');
}

let classifier: Classifier | null = null;
let modelBytes = 0;
let wasmBytes = 0;
let loadMs = 0;

async function init(variant: 'int8' | 'fp32'): Promise<void> {
  const t0 = performance.now();
  const [wasmModule, modelModule] = await Promise.all([
    import(new URL('./assets/ort-wasm.js', import.meta.url).href) as Promise<{ default: string }>,
    import(new URL(`./assets/model-${variant}.js`, import.meta.url).href) as Promise<{
      default: string;
      meta: ModelMeta;
    }>,
  ]);
  const wasm = decodeBase64(wasmModule.default);
  const model = decodeBase64(modelModule.default);
  wasmBytes = wasm.byteLength;
  modelBytes = model.byteLength;
  ort.env.wasm.wasmBinary = wasm.buffer;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  classifier = await createClassifier({
    ort: ort,
    model,
    meta: modelModule.meta,
    sessionOptions: { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
  });
  // One run so the first real answer is not slowed by lazy initialisation.
  await classifier.classify(new Float32Array(WINDOW_SAMPLES).fill(0.01), SAMPLE_RATE);
  loadMs = performance.now() - t0;
  // Self-check, as the last step of loading: ask for a small file on this origin. The page's
  // policy should make the browser refuse. If the browser answers, the policy is not being
  // applied to this worker, and the page says so.
  let networkBlocked = false;
  try {
    await fetch(new URL('./build.json', import.meta.url), { cache: 'no-store' });
  } catch {
    networkBlocked = true;
  }
  dropNetwork();
  send({ type: 'ready', meta: classifier.meta, loadMs, modelBytes, networkBlocked });
}

async function timed(samples: Float32Array, sampleRate: number) {
  if (!classifier) throw new Error('the model is not loaded');
  const t0 = performance.now();
  const result = await classifier.classify(samples, sampleRate);
  const timing: Timing = { totalMs: performance.now() - t0 };
  return { result, timing };
}

// Microphone stream: keep the last window's worth of samples, classify every half second.
let stream: {
  port: MessagePort;
  ring: Float32Array;
  write: number;
  total: number;
  since: number;
  rate: number;
} | null = null;
let busy = false;

function onChunk(chunk: Float32Array): void {
  const s = stream;
  if (!s) return;
  for (let i = 0; i < chunk.length; i++) {
    s.ring[s.write] = chunk[i] as number;
    s.write = (s.write + 1) % s.ring.length;
  }
  s.total += chunk.length;
  s.since += chunk.length;
  if (s.total < s.ring.length || s.since < s.rate / 2 || busy) return;
  s.since = 0;
  const window = new Float32Array(s.ring.length);
  window.set(s.ring.subarray(s.write));
  window.set(s.ring.subarray(0, s.write), s.ring.length - s.write);
  let energy = 0;
  for (let i = 0; i < window.length; i++) energy += (window[i] as number) ** 2;
  const level = 10 * Math.log10(energy / window.length + 1e-12);
  busy = true;
  timed(window, s.rate)
    .then(({ result, timing }) => {
      if (stream) send({ type: 'stream-result', result, timing, level });
    })
    .catch((error: unknown) => {
      send({ type: 'error', message: String(error) });
    })
    .finally(() => {
      busy = false;
    });
}

async function bench(runs: number): Promise<BenchResult> {
  if (!classifier) throw new Error('the model is not loaded');
  // Two seconds of 48 kHz noise, as a phone microphone would deliver it.
  const n = Math.ceil((WINDOW_SAMPLES * 48000) / SAMPLE_RATE);
  const samples = new Float32Array(n);
  let seed = 12345;
  for (let i = 0; i < n; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    samples[i] = (seed / 4294967296 - 0.5) * 0.2;
  }
  const warmUp = 10;
  const classifyMs: number[] = [];
  let started = 0;
  for (let i = 0; i < runs + warmUp; i++) {
    if (i === warmUp) started = performance.now();
    const t0 = performance.now();
    await classifier.classify(samples, 48000);
    if (i >= warmUp) classifyMs.push(performance.now() - t0);
  }
  const classifyTotalMs = performance.now() - started;
  const featuresMs: number[] = [];
  for (let i = 0; i < runs + warmUp; i++) {
    if (i === warmUp) started = performance.now();
    const t0 = performance.now();
    features(samples, 48000);
    if (i >= warmUp) featuresMs.push(performance.now() - t0);
  }
  const featuresTotalMs = performance.now() - started;
  return {
    runs,
    classifyMs,
    featuresMs,
    classifyTotalMs,
    featuresTotalMs,
    loadMs,
    wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : null,
    modelBytes,
    wasmBytes,
  };
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const message = event.data;
  const fail = (error: unknown) => {
    send({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  };
  switch (message.type) {
    case 'init':
      init(message.variant).catch(fail);
      break;
    case 'classify':
      timed(message.samples, message.sampleRate)
        .then(({ result, timing }) => {
          send({ type: 'result', id: message.id, result, timing });
        })
        .catch(fail);
      break;
    case 'stream-start': {
      const length = Math.ceil((WINDOW_SAMPLES * message.sampleRate) / SAMPLE_RATE);
      stream = {
        port: message.port,
        ring: new Float32Array(length),
        write: 0,
        total: 0,
        since: 0,
        rate: message.sampleRate,
      };
      message.port.onmessage = (e: MessageEvent<Float32Array>) => {
        onChunk(e.data);
      };
      break;
    }
    case 'stream-stop':
      if (stream) {
        stream.port.onmessage = null;
        stream.port.close();
        stream.ring.fill(0);
      }
      stream = null;
      break;
    case 'bench':
      bench(message.runs)
        .then((result) => {
          send({ type: 'bench-result', bench: result });
        })
        .catch(fail);
      break;
  }
};
