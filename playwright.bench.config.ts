import { defineConfig } from '@playwright/test';

// Latency and memory in each engine. Serial, one worker, so runs do not compete.
const base = 'http://127.0.0.1:47631/';

export default defineConfig({
  testDir: 'web/e2e',
  testMatch: /bench/,
  timeout: 300_000,
  workers: 1,
  fullyParallel: false,
  reporter: 'list',
  use: { baseURL: base },
  projects: [
    { name: 'chromium', use: { browserName: 'chromium' } },
    { name: 'firefox', use: { browserName: 'firefox' } },
    { name: 'webkit', use: { browserName: 'webkit' } },
  ],
  webServer: {
    command: 'npm run build:web && npm run preview',
    url: base,
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
