import { defineConfig } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const base = process.env['BASE_URL'] ?? 'http://127.0.0.1:47631/';
const local = process.env['BASE_URL'] === undefined;
const phone = { viewport: { width: 390, height: 844 }, hasTouch: true, deviceScaleFactor: 2 };
const barkWav = fileURLToPath(new URL('./web/clips/dog.wav', import.meta.url));

export default defineConfig({
  testDir: 'web/e2e',
  testIgnore: /bench/,
  timeout: 90_000,
  expect: { timeout: 20_000 },
  fullyParallel: true,
  forbidOnly: process.env['CI'] !== undefined,
  retries: process.env['CI'] !== undefined ? 1 : 0,
  reporter: process.env['CI'] !== undefined ? [['github'], ['list']] : 'list',
  use: { baseURL: base, trace: 'retain-on-failure' },
  projects: [
    {
      name: 'chromium',
      use: {
        ...phone,
        browserName: 'chromium',
        permissions: ['microphone'],
        launchOptions: {
          args: [
            '--autoplay-policy=no-user-gesture-required',
            '--use-fake-ui-for-media-stream',
            '--use-fake-device-for-media-stream',
            `--use-file-for-fake-audio-capture=${barkWav}`,
          ],
        },
      },
    },
    {
      name: 'firefox',
      use: {
        ...phone,
        browserName: 'firefox',
        launchOptions: {
          firefoxUserPrefs: {
            'media.autoplay.default': 0,
            'media.autoplay.blocking_policy': 0,
            'media.navigator.streams.fake': true,
            'media.navigator.permission.disabled': true,
          },
        },
      },
    },
    { name: 'webkit', use: { ...phone, browserName: 'webkit' } },
  ],
  ...(local
    ? {
        webServer: {
          command: 'npm run build:web && npm run preview',
          url: base,
          reuseExistingServer: false,
          timeout: 120_000,
        },
      }
    : {}),
});
