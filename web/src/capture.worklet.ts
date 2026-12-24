/**
 * Forwards microphone samples to the classifier worker in 50 ms chunks.
 * An AudioWorklet has no fetch, XHR or WebSocket at all, so this half of the
 * pipeline cannot send audio anywhere but its message port.
 */
declare const sampleRate: number;
declare function registerProcessor(name: string, ctor: unknown): void;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
}

class Capture extends AudioWorkletProcessor {
  private out: MessagePort | null = null;
  private readonly size = Math.round(sampleRate / 20);
  private chunk = new Float32Array(this.size);
  private filled = 0;

  constructor() {
    super();
    this.port.onmessage = (event: MessageEvent<{ port?: MessagePort; stop?: boolean }>) => {
      if (event.data.port) this.out = event.data.port;
      if (event.data.stop) this.out = null;
    };
  }

  process(inputs: Float32Array[][]): boolean {
    const channel = inputs[0]?.[0];
    if (!channel || !this.out) return true;
    for (let i = 0; i < channel.length; i++) {
      this.chunk[this.filled++] = channel[i] as number;
      if (this.filled === this.size) {
        // Transferring detaches the buffer, so start a fresh one.
        const full = this.chunk;
        this.chunk = new Float32Array(this.size);
        this.filled = 0;
        this.out.postMessage(full, [full.buffer]);
      }
    }
    return true;
  }
}

registerProcessor('capture', Capture);
