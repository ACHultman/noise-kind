import { expect, test } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/**
 * Latency and memory of one classification, per engine and per model variant.
 * `npm run bench` writes eval/results/browser/<engine>-<variant>.json.
 * Desktop engines on the build machine, not phones.
 */
const out = fileURLToPath(new URL('../../eval/results/browser/', import.meta.url));

function quantile(sorted: number[], q: number): number {
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? NaN;
}

for (const variant of ['int8', 'fp32'] as const) {
  test(`benchmark ${variant}`, async ({ page, browserName, browser }) => {
    await page.goto(`./?model=${variant}`);
    await expect(page.locator('#status')).toHaveAttribute('data-ready', 'true', {
      timeout: 120_000,
    });
    const bench = await page.evaluate(() => window.noiseKind.bench(200));
    const classify = [...bench.classifyMs].sort((x, y) => x - y);
    const features = [...bench.featuresMs].sort((x, y) => x - y);
    const classifyMean = bench.classifyTotalMs / bench.runs;
    const featuresMean = bench.featuresTotalMs / bench.runs;
    let jsHeap: number | null = null;
    if (browserName === 'chromium') {
      const session = await page.context().newCDPSession(page);
      await session.send('Performance.enable');
      const { metrics } = await session.send('Performance.getMetrics');
      jsHeap = metrics.find((m) => m.name === 'JSHeapUsedSize')?.value ?? null;
    }
    const summary = {
      engine: browserName,
      version: browser.version(),
      variant,
      runs: bench.runs,
      classify_ms: {
        mean: classifyMean,
        median: quantile(classify, 0.5),
        p95: quantile(classify, 0.95),
      },
      features_ms: {
        mean: featuresMean,
        median: quantile(features, 0.5),
        p95: quantile(features, 0.95),
      },
      // The model's share: what is left of a classification after the front end.
      model_ms: { mean: classifyMean - featuresMean },
      load_ms: bench.loadMs,
      wasm_memory_bytes: bench.wasmMemoryBytes,
      main_thread_js_heap_bytes: jsHeap,
      model_bytes: bench.modelBytes,
      runtime_wasm_bytes: bench.wasmBytes,
      timer_note:
        'performance.now() in a worker; Firefox and WebKit round it to 1 ms without cross-origin isolation',
    };
    mkdirSync(out, { recursive: true });
    writeFileSync(`${out}${browserName}-${variant}.json`, JSON.stringify(summary, null, 1) + '\n');
    console.log(JSON.stringify(summary));
    expect(summary.classify_ms.mean).toBeLessThan(200);
  });
}
