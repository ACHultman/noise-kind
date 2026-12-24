import { expect, test } from '@playwright/test';
import { ready, recordRequests, recordResponses, result } from './helpers.js';

/**
 * The claim on the page is "no audio leaves your device". These tests are what backs it.
 */

test('the policy grants no connect-src and nothing off this origin', async ({ page }) => {
  await page.goto('./');
  const policy =
    (await page.locator('meta[http-equiv="Content-Security-Policy"]').getAttribute('content')) ??
    '';
  const directives = new Map(
    policy.split(';').map((d) => {
      const [name, ...values] = d.trim().split(/\s+/);
      return [name ?? '', values] as const;
    }),
  );
  expect(directives.get('default-src')).toEqual(["'none'"]);
  expect(directives.has('connect-src')).toBe(false);
  for (const [name, values] of directives) {
    for (const value of values) {
      expect(
        ["'none'", "'self'", "'wasm-unsafe-eval'", ...(name === 'worker-src' ? ['blob:'] : [])],
        `${name} ${value}`,
      ).toContain(value);
    }
  }
  expect(policy).not.toContain('unsafe-inline');
  expect(policy).not.toMatch(/'unsafe-eval'/);
});

test('the browser refuses a fetch, an XHR, a WebSocket and a beacon from the page', async ({
  page,
}) => {
  await ready(page);
  const requests = recordRequests(page);
  const responses = recordResponses(page);
  const outcome = await page.evaluate(async () => {
    const out: Record<string, string> = {};
    try {
      await fetch('./build.json');
      out['fetch'] = 'allowed';
    } catch {
      out['fetch'] = 'blocked';
    }
    out['xhr'] = await new Promise((resolve) => {
      const x = new XMLHttpRequest();
      x.onload = () => {
        resolve('allowed');
      };
      x.onerror = () => {
        resolve('blocked');
      };
      try {
        x.open('GET', './build.json');
        x.send();
      } catch {
        resolve('blocked');
      }
    });
    out['websocket'] = await new Promise((resolve) => {
      try {
        const ws = new WebSocket(`ws://${location.host}/`);
        ws.onopen = () => {
          resolve('allowed');
        };
        ws.onerror = () => {
          resolve('blocked');
        };
      } catch {
        resolve('blocked');
      }
    });
    try {
      out['beacon'] = navigator.sendBeacon('./build.json', 'x') ? 'queued' : 'blocked';
    } catch {
      out['beacon'] = 'blocked';
    }
    return out;
  });
  expect(outcome['fetch']).toBe('blocked');
  expect(outcome['xhr']).toBe('blocked');
  expect(outcome['websocket']).toBe('blocked');
  await page.waitForTimeout(500);
  // The browser may log an attempt before it applies the policy, and sendBeacon may return
  // true. What matters is that every attempt failed and none was answered.
  expect(responses).toEqual([]);
  for (const r of requests) expect(r.failure(), r.url()).not.toBeNull();
});

test('the browser applies the policy to the classifier worker too', async ({ page }) => {
  const responses = recordResponses(page);
  await ready(page);
  // The worker tries one request as it finishes loading and reports what the browser did.
  await expect(page.locator('#status')).toHaveAttribute('data-network-blocked', 'true');
  await expect(page.locator('#status')).toContainText('the browser refuses network requests');
  expect(responses.filter((r) => r.endsWith('build.json'))).toEqual([]);
});

test('loading asks only this origin, and classifying asks for nothing at all', async ({
  page,
  baseURL,
}) => {
  const requests = recordRequests(page);
  await ready(page);
  const origin = new URL(baseURL ?? '').origin;
  expect(requests.length).toBeGreaterThan(5);
  for (const r of requests) expect(new URL(r.url()).origin, r.url()).toBe(origin);
  // The worker's self-check may still be settling; let it, then count.
  await page.waitForTimeout(300);
  const duringLoad = requests.length;

  // Now use it: every clip, clean and muffled, with playback on.
  for (const muffle of [false, true]) {
    await page.locator('#muffle').setChecked(muffle);
    for (const button of await page.locator('#clips button').all()) {
      const id = (await button.getAttribute('data-clip')) ?? '';
      await button.click();
      await expect(page.locator('#result')).toHaveAttribute(
        'data-source',
        id + (muffle ? '+muffled' : ''),
      );
    }
  }
  await page.waitForTimeout(1000);
  expect(requests.slice(duringLoad).map((r) => `${r.method()} ${r.url()}`)).toEqual([]);
});

test('the microphone path asks for nothing, and stops the track', async ({ page, browserName }) => {
  test.skip(
    browserName === 'webkit',
    "Playwright's WebKit has no microphone to give; this path is untested there",
  );
  const requests = recordRequests(page);
  await ready(page);
  const before = requests.length;
  await page.locator('#mic').click();
  await expect(page.locator('#mic-banner')).toBeVisible();
  await expect(page.locator('#mic-settings')).toContainText('The browser reports');
  await expect(page.locator('#result')).toHaveAttribute('data-source', 'microphone', {
    timeout: 30_000,
  });
  const first = await result(page);
  expect(Object.keys(first.probabilities)).toHaveLength(8);
  await page.waitForTimeout(2500);
  await page.locator('#mic').click();
  await expect(page.locator('#mic-banner')).toBeHidden();
  await expect(page.locator('html')).toHaveAttribute('data-mic', 'off');
  await page.waitForTimeout(500);
  expect(requests.slice(before).map((r) => r.url())).toEqual([]);
  const live = await page.evaluate(() =>
    navigator.mediaDevices.enumerateDevices().then(() => document.documentElement.dataset['mic']),
  );
  expect(live).toBe('off');
});

test('with the network cut after load, everything still works', async ({ page, context }) => {
  await ready(page);
  await context.setOffline(true);
  await page.locator('#play').uncheck();
  await page.locator('#clips button[data-clip="synth-siren"]').click();
  await expect(page.locator('#result')).toHaveAttribute('data-source', 'synth-siren');
  expect((await result(page)).best).not.toBe('');
});
