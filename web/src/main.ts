import {
  LABELS,
  type Classification,
  type Label,
  type ModelMeta,
} from '../../packages/noise-kind/src/index.js';
import type { BenchResult, FromWorker, Timing, ToWorker } from './protocol.js';
import { muffle, syntheticClips, type Clip } from './synth.js';

const NAMES: Record<Label, string> = {
  construction: 'Construction',
  music: 'Music',
  traffic: 'Traffic',
  dog: 'Dog',
  voices: 'Voices',
  alarm: 'Alarm',
  aircraft: 'Aircraft',
  other: 'Something else',
};

// The caller names the element type it wrote in index.html.
// eslint-disable-next-line @typescript-eslint/no-unnecessary-type-parameters
function el<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing #${id}`);
  return found as T;
}

const status = el('status');
const clipsBox = el('clips');
const micButton = el<HTMLButtonElement>('mic');
const micBanner = el('mic-banner');
const micSettings = el('mic-settings');
const resultBox = el('result');
const labelEl = el('label');
const confidenceEl = el('confidence');
const detailEl = el('detail');
const barsEl = el('bars');
const timingEl = el('timing');
const muffleBox = el<HTMLInputElement>('muffle');
const playBox = el<HTMLInputElement>('play');

const params = new URLSearchParams(location.search);
const variant = params.get('model') === 'fp32' ? 'fp32' : 'int8';

// A worker started from a URL takes its Content Security Policy from its own HTTP response, and
// a static host sends none, so such a worker would not be bound by this page's policy. A worker
// started from a blob inherits the policy of the document that made it. So the worker is a
// one-line blob that imports the real script, and the browser applies "no connections" to it too.
const workerUrl = new URL('./worker.js', import.meta.url).href;
const bootstrap = URL.createObjectURL(
  new Blob([`import ${JSON.stringify(workerUrl)};`], { type: 'text/javascript' }),
);
const worker = new Worker(bootstrap, { type: 'module' });
function post(message: ToWorker, transfer: Transferable[] = []): void {
  worker.postMessage(message, transfer);
}

let meta: ModelMeta | null = null;
let nextId = 1;
const pending = new Map<number, (value: { result: Classification; timing: Timing }) => void>();
let benchWaiter: ((bench: BenchResult) => void) | null = null;

const rows = new Map<Label, { row: HTMLTableRowElement; fill: HTMLElement; value: HTMLElement }>();
for (const label of LABELS) {
  const row = document.createElement('tr');
  const name = document.createElement('th');
  name.scope = 'row';
  name.textContent = NAMES[label];
  const barCell = document.createElement('td');
  const track = document.createElement('span');
  track.className = 'track';
  const fill = document.createElement('span');
  fill.className = 'fill';
  const mark = document.createElement('span');
  mark.className = 'mark';
  track.append(fill, mark);
  barCell.append(track);
  const value = document.createElement('td');
  value.className = 'value';
  row.append(name, barCell, value);
  barsEl.append(row);
  rows.set(label, { row, fill, value });
}

function percent(p: number): string {
  return `${Math.round(p * 100)}%`;
}

function render(result: Classification, timing: Timing, source: string): void {
  resultBox.hidden = false;
  resultBox.dataset['label'] = result.label;
  resultBox.dataset['best'] = result.best ?? '';
  resultBox.dataset['confidence'] = result.confidence.toFixed(4);
  resultBox.dataset['probabilities'] = JSON.stringify(result.probabilities);
  resultBox.dataset['source'] = source;
  if (result.label === 'silence') {
    labelEl.textContent = 'Silence';
    confidenceEl.textContent = '';
    detailEl.textContent = 'There was nothing to classify.';
  } else if (result.label === 'not_sure') {
    labelEl.textContent = 'Not sure';
    confidenceEl.textContent = '';
    detailEl.textContent = `Best guess: ${NAMES[result.best as Label].toLowerCase()} at ${percent(result.confidence)}, under the ${percent(meta?.threshold ?? 0)} threshold.`;
  } else {
    labelEl.textContent = NAMES[result.label];
    confidenceEl.textContent = percent(result.confidence);
    detailEl.textContent =
      result.windows > 1
        ? `Averaged over ${result.windows} overlapping two-second windows.`
        : 'One two-second window.';
  }
  for (const label of LABELS) {
    const r = rows.get(label);
    if (!r) continue;
    const p = result.probabilities[label];
    r.fill.style.setProperty('--p', p.toFixed(4));
    r.value.textContent = percent(p);
    r.row.classList.toggle('top', label === result.best);
  }
  timingEl.textContent = `Classified in ${timing.totalMs.toFixed(1)} ms, in this browser on this device.`;
}

worker.onmessage = (event: MessageEvent<FromWorker>) => {
  const message = event.data;
  switch (message.type) {
    case 'ready':
      meta = message.meta;
      document.documentElement.style.setProperty('--threshold', String(meta.threshold));
      status.textContent =
        `Model loaded (${meta.name} ${meta.version}, ${Math.round(message.modelBytes / 1024)} kB) in ${Math.round(message.loadMs)} ms. ` +
        (message.networkBlocked
          ? 'Checked just now: the browser refuses network requests from this page and from its classifier.'
          : 'This browser did not block a test request from the classifier, so the classifier has removed its own network functions.');
      status.dataset['ready'] = 'true';
      status.dataset['networkBlocked'] = String(message.networkBlocked);
      URL.revokeObjectURL(bootstrap);
      el('version').textContent = `${meta.name} ${meta.version}`;
      for (const button of clipsBox.querySelectorAll('button')) button.disabled = false;
      micButton.disabled = false;
      break;
    case 'result':
      pending.get(message.id)?.(message);
      pending.delete(message.id);
      break;
    case 'stream-result':
      render(message.result, message.timing, 'microphone');
      break;
    case 'bench-result':
      benchWaiter?.(message.bench);
      break;
    case 'error':
      status.textContent = `Something went wrong: ${message.message}`;
      status.dataset['error'] = message.message;
      break;
  }
};
worker.onerror = (event) => {
  status.textContent = `The classifier failed to start: ${event.message}`;
  status.dataset['error'] = event.message || 'worker error';
};

function classify(
  samples: Float32Array,
  sampleRate: number,
): Promise<{ result: Classification; timing: Timing }> {
  return new Promise((resolve) => {
    const id = nextId++;
    pending.set(id, resolve);
    const copy = samples.slice();
    post({ type: 'classify', id, samples: copy, sampleRate }, [copy.buffer]);
  });
}

// For the browser tests: classify arbitrary samples and run the benchmark.
declare global {
  interface Window {
    noiseKind: {
      classify: (samples: number[] | Float32Array, sampleRate: number) => Promise<Classification>;
      bench: (runs: number) => Promise<BenchResult>;
      clips: () => { id: string; sampleRate: number; samples: number[] }[];
    };
  }
}

// One AudioContext for playback and capture, made at load so the capture worklet's script is
// fetched then and not on the first tap. It stays suspended until a tap resumes it.
const audio = new AudioContext();
const workletReady = audio.audioWorklet.addModule(new URL('./capture.worklet.js', import.meta.url));
workletReady.catch(() => undefined);
let playing: AudioBufferSourceNode | null = null;

function stopPlayback(): void {
  try {
    playing?.stop();
  } catch {
    // already stopped
  }
  playing = null;
}

function play(samples: Float32Array, sampleRate: number): void {
  stopPlayback();
  void audio.resume();
  const buffer = audio.createBuffer(1, samples.length, sampleRate);
  buffer.getChannelData(0).set(samples);
  const source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  source.start();
  playing = source;
}

const allClips: Clip[] = [];

async function loadClips(): Promise<void> {
  const bundled = (await import(new URL('./assets/clips.js', import.meta.url).href)) as {
    default: { id: string; title: string; credit: string; sampleRate: number; pcm16: string }[];
  };
  for (const c of bundled.default) {
    const binary = atob(c.pcm16);
    const samples = new Float32Array(binary.length / 2);
    for (let i = 0; i < samples.length; i++) {
      const v = binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8);
      samples[i] = (v >= 32768 ? v - 65536 : v) / 32768;
    }
    allClips.push({
      id: c.id,
      title: c.title,
      credit: c.credit,
      sampleRate: c.sampleRate,
      samples,
    });
  }
  allClips.push(...syntheticClips());
  for (const clip of allClips) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = clip.title;
    button.title = clip.credit;
    button.dataset['clip'] = clip.id;
    button.disabled = meta === null;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => {
      void runClip(clip, button);
    });
    clipsBox.append(button);
  }
}

async function runClip(clip: Clip, button: HTMLButtonElement): Promise<void> {
  if (listening) stopListening();
  for (const other of clipsBox.querySelectorAll('button'))
    other.setAttribute('aria-pressed', 'false');
  button.setAttribute('aria-pressed', 'true');
  const samples = muffleBox.checked ? muffle(clip.samples, clip.sampleRate) : clip.samples;
  if (playBox.checked) play(samples, clip.sampleRate);
  const { result, timing } = await classify(samples, clip.sampleRate);
  render(result, timing, clip.id + (muffleBox.checked ? '+muffled' : ''));
}

let listening: {
  stream: MediaStream;
  node: AudioWorkletNode;
  source: MediaStreamAudioSourceNode;
} | null = null;

function reported(value: unknown): string {
  return value === true ? 'on' : value === false ? 'off' : 'not reported';
}

async function startListening(): Promise<void> {
  stopPlayback();
  for (const other of clipsBox.querySelectorAll('button'))
    other.setAttribute('aria-pressed', 'false');
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: false,
      autoGainControl: false,
      noiseSuppression: false,
      channelCount: 1,
    },
  });
  const context = audio;
  await workletReady;
  await context.resume();
  const source = context.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(context, 'capture', { numberOfInputs: 1, numberOfOutputs: 0 });
  // The worklet talks straight to the worker. Samples never pass through this thread.
  const channel = new MessageChannel();
  node.port.postMessage({ port: channel.port1 }, [channel.port1]);
  post({ type: 'stream-start', port: channel.port2, sampleRate: context.sampleRate }, [
    channel.port2,
  ]);
  source.connect(node);
  listening = { stream, node, source };
  const settings = stream.getAudioTracks()[0]?.getSettings() ?? {};
  micSettings.textContent = `The browser reports: automatic gain ${reported(settings.autoGainControl)}, noise suppression ${reported(settings.noiseSuppression)}, echo cancellation ${reported(settings.echoCancellation)}, ${context.sampleRate} Hz.`;
  micBanner.hidden = false;
  micButton.textContent = 'Stop listening';
  micButton.setAttribute('aria-pressed', 'true');
  document.documentElement.dataset['mic'] = 'on';
}

function stopListening(): void {
  const l = listening;
  listening = null;
  if (!l) return;
  post({ type: 'stream-stop' });
  l.node.port.postMessage({ stop: true });
  l.source.disconnect();
  for (const track of l.stream.getTracks()) track.stop();
  micBanner.hidden = true;
  micButton.textContent = 'Start listening';
  micButton.setAttribute('aria-pressed', 'false');
  document.documentElement.dataset['mic'] = 'off';
}

micButton.setAttribute('aria-pressed', 'false');
micButton.addEventListener('click', () => {
  if (listening) {
    stopListening();
    return;
  }
  startListening().catch((error: unknown) => {
    listening = null;
    micBanner.hidden = true;
    status.textContent = `The microphone could not be opened: ${error instanceof Error ? error.message : String(error)}`;
  });
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && listening) stopListening();
});

window.noiseKind = {
  classify: async (samples, sampleRate) =>
    (await classify(Float32Array.from(samples), sampleRate)).result,
  bench: (runs) =>
    new Promise((resolve) => {
      benchWaiter = resolve;
      post({ type: 'bench', runs });
    }),
  clips: () =>
    allClips.map((c) => ({ id: c.id, sampleRate: c.sampleRate, samples: Array.from(c.samples) })),
};

post({ type: 'init', variant });
void loadClips();
