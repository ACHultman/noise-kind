// Builds the static demo into web/dist. Everything the page needs is a file on
// its own origin, loaded as a script, a stylesheet or an image:
//   main.js, worker.js, capture.worklet.js   bundled from web/src
//   assets/ort-wasm.js                       onnxruntime-web's WebAssembly binary as base64
//   assets/model-int8.js, model-fp32.js      the ONNX models as base64, with their metadata
//   assets/clips.js                          the demo clips as base64 16-bit PCM
// Base64 in a script is how the page gets binary data without connect-src.
import { build } from 'esbuild';
import { createHash } from 'node:crypto';
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const web = fileURLToPath(new URL('.', import.meta.url));
const root = fileURLToPath(new URL('..', import.meta.url));
const dist = `${web}dist/`;
const require = createRequire(import.meta.url);

rmSync(dist, { recursive: true, force: true });
mkdirSync(`${dist}assets`, { recursive: true });

const common = {
  bundle: true,
  minify: true,
  target: 'es2022',
  legalComments: 'none',
  logLevel: 'warning',
};
await build({
  ...common,
  entryPoints: { main: `${web}src/main.ts`, worker: `${web}src/worker.ts` },
  outdir: dist,
  format: 'esm',
});
await build({
  ...common,
  entryPoints: [`${web}src/capture.worklet.ts`],
  outfile: `${dist}capture.worklet.js`,
  format: 'iife',
});

const b64 = (bytes) => Buffer.from(bytes).toString('base64');
const wasmPath = require.resolve('onnxruntime-web/ort-wasm-simd-threaded.wasm');
writeFileSync(`${dist}assets/ort-wasm.js`, `export default "${b64(readFileSync(wasmPath))}";\n`);

const modelDir = `${root}packages/noise-kind/model/`;
for (const variant of ['int8', 'fp32']) {
  const bytes = readFileSync(`${modelDir}noise-kind.${variant}.onnx`);
  const meta = JSON.parse(readFileSync(`${modelDir}noise-kind.${variant}.json`, 'utf8'));
  if (createHash('sha256').update(bytes).digest('hex') !== meta.sha256) {
    throw new Error(`noise-kind.${variant}.onnx does not match the checksum in its metadata`);
  }
  writeFileSync(
    `${dist}assets/model-${variant}.js`,
    `export const meta = ${JSON.stringify(meta)};\nexport default "${b64(bytes)}";\n`,
  );
}

const clips = JSON.parse(readFileSync(`${web}clips/clips.json`, 'utf8')).map((clip) => {
  const wav = readFileSync(`${web}clips/${clip.file}`);
  // Canonical 44-byte header, 16-bit mono PCM, as written by web/make_clips.py.
  if (
    wav.readUInt16LE(22) !== 1 ||
    wav.readUInt16LE(34) !== 16 ||
    wav.toString('ascii', 36, 40) !== 'data'
  ) {
    throw new Error(`${clip.file}: expected 16-bit mono PCM with a 44-byte header`);
  }
  return {
    id: clip.id,
    title: clip.title,
    credit: clip.credit,
    sampleRate: wav.readUInt32LE(24),
    pcm16: b64(wav.subarray(44)),
  };
});
writeFileSync(`${dist}assets/clips.js`, `export default ${JSON.stringify(clips)};\n`);

for (const file of ['index.html', 'styles.css', 'icon.svg'])
  cpSync(`${web}${file}`, `${dist}${file}`);
const commit = process.env.GITHUB_SHA ?? 'local';
writeFileSync(
  `${dist}build.json`,
  JSON.stringify({
    commit,
    onnxruntimeWeb: JSON.parse(
      readFileSync(`${root}node_modules/onnxruntime-web/package.json`, 'utf8'),
    ).version,
  }) + '\n',
);
writeFileSync(`${dist}.nojekyll`, '');
console.log(`built web/dist (${commit})`);
