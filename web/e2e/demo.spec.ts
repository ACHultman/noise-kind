import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { ready, result } from './helpers.js';

interface Expected {
  int8: Record<
    string,
    { best: string; label: string; confidence: number; probabilities: Record<string, number> }
  >;
}

const expected = JSON.parse(
  readFileSync(
    fileURLToPath(new URL('../../tests/fixtures/classify/expected.json', import.meta.url)),
    'utf8',
  ),
) as Expected;

// How far the browser's probabilities may be from Python's on the same clip. Both run the
// same 8-bit model, but onnxruntime's WebAssembly and native kernels round differently.
const BROWSER_TOLERANCE = 1e-3;

test('every bundled clip gets the answer Python gets', async ({ page }) => {
  await ready(page);
  let worst = 0;
  for (const [id, want] of Object.entries(expected.int8)) {
    if (!id.startsWith('clip:')) continue;
    const clip = id.slice('clip:'.length);
    await page.locator('#play').uncheck();
    await page.locator(`#clips button[data-clip="${clip}"]`).click();
    await expect(page.locator('#result')).toHaveAttribute('data-source', clip);
    const got = await result(page);
    expect(got.best, clip).toBe(want.best);
    expect(got.label, clip).toBe(want.label);
    for (const [name, p] of Object.entries(want.probabilities)) {
      worst = Math.max(worst, Math.abs((got.probabilities[name] ?? 0) - p));
    }
  }
  console.log(`browser against Python, worst probability difference: ${worst.toExponential(2)}`);
  expect(worst).toBeLessThanOrEqual(BROWSER_TOLERANCE);
});

test('the answer is shown in words, with every probability', async ({ page }) => {
  await ready(page);
  await page.locator('#play').uncheck();
  await page.locator('#clips button[data-clip="dog"]').click();
  await expect(page.locator('#label')).toHaveText('Dog');
  await expect(page.locator('#confidence')).toHaveText(/^\d+%$/);
  await expect(page.locator('#bars tr')).toHaveCount(8);
  await expect(page.locator('#bars tr.top th')).toHaveText('Dog');
  await expect(page.locator('#timing')).toContainText('Classified in');
});

test('muffling changes the input and the page says which was classified', async ({ page }) => {
  await ready(page);
  await page.locator('#play').uncheck();
  await page.locator('#clips button[data-clip="dog"]').click();
  await expect(page.locator('#result')).toHaveAttribute('data-source', 'dog');
  const clean = await result(page);
  await page.locator('#muffle').check();
  await page.locator('#clips button[data-clip="dog"]').click();
  await expect(page.locator('#result')).toHaveAttribute('data-source', 'dog+muffled');
  const muffled = await result(page);
  expect(muffled.probabilities['dog']).not.toBe(clean.probabilities['dog']);
});

test('digital silence is reported as silence, not classified', async ({ page }) => {
  await ready(page);
  const r = await page.evaluate(() => window.noiseKind.classify(new Float32Array(48000), 48000));
  expect(r.label).toBe('silence');
  expect(r.best).toBeNull();
});

test('a low-confidence input says not sure and names its best guess', async ({ page }) => {
  await ready(page);
  const threshold = await page.evaluate(() =>
    Number(getComputedStyle(document.documentElement).getPropertyValue('--threshold')),
  );
  expect(threshold).toBeGreaterThan(0);
  expect(threshold).toBeLessThan(1);
  // Find any clip, muffled or not, that lands under the threshold; the page must then say so.
  await page.locator('#play').uncheck();
  let seen = false;
  for (const muffle of [false, true]) {
    await page.locator('#muffle').setChecked(muffle);
    for (const button of await page.locator('#clips button').all()) {
      const id = (await button.getAttribute('data-clip')) ?? '';
      await button.click();
      await expect(page.locator('#result')).toHaveAttribute(
        'data-source',
        id + (muffle ? '+muffled' : ''),
      );
      const r = await result(page);
      if (r.confidence < threshold) {
        expect(r.label).toBe('not_sure');
        await expect(page.locator('#label')).toHaveText('Not sure');
        await expect(page.locator('#detail')).toContainText('Best guess');
        seen = true;
      } else {
        expect(r.label).toBe(r.best);
      }
    }
  }
  expect(seen, 'no bundled input fell under the threshold, so this test proved nothing').toBe(true);
});

for (const scheme of ['light', 'dark'] as const) {
  test(`no accessibility violations, ${scheme}`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await ready(page);
    await page.locator('#play').uncheck();
    await page.locator('#clips button[data-clip="dog"]').click();
    await expect(page.locator('#result')).toBeVisible();
    const report = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
      .analyze();
    expect(report.violations.map((v) => `${v.id}: ${v.help}`)).toEqual([]);
  });
}

test('works from the keyboard', async ({ page, browserName }) => {
  test.skip(
    browserName === 'webkit',
    'WebKit does not tab to buttons unless a system setting is on',
  );
  await ready(page);
  await page.locator('#play').uncheck();
  await page.locator('#clips button').first().focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('#result')).toBeVisible();
  await expect(page.locator('#clips button').first()).toHaveAttribute('aria-pressed', 'true');
});
