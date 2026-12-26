import { defineConfig } from '@playwright/test';

// Tests run against the production build on its own port, so a preview left
// running on 4322 does not get in the way.
export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 180_000,
  expect: { timeout: 60_000 },
  workers: 1,
  reporter: [['list']],
  use: { baseURL: 'http://127.0.0.1:4399/', browserName: 'chromium', headless: true, viewport: { width: 1360, height: 900 } },
  webServer: {
    command: 'npx vite preview --port 4399 --strictPort --host 127.0.0.1 --bypass-lock',
    url: 'http://127.0.0.1:4399/',
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
