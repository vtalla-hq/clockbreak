import { defineConfig } from "@playwright/test";

// Real service, real build, SYNTHETIC record. First: npm run build, and python -m api.demo data/demo-record
const port = 8123;
export default defineConfig({
  testDir: "e2e",
  workers: 2,
  forbidOnly: !!process.env.CI,
  use: { baseURL: `http://127.0.0.1:${port}`, browserName: "chromium" },
  projects: [
    { name: "phone light", use: { viewport: { width: 360, height: 740 }, colorScheme: "light", hasTouch: true } },
    { name: "phone dark", use: { viewport: { width: 360, height: 740 }, colorScheme: "dark", hasTouch: true } },
    { name: "desktop light", use: { viewport: { width: 1280, height: 800 }, colorScheme: "light" } },
    { name: "desktop dark", use: { viewport: { width: 1280, height: 800 }, colorScheme: "dark" } },
  ],
  webServer: {
    command: `python -m uvicorn api.app:from_env --factory --port ${port}`,
    cwd: "..",
    env: { CLOCKBREAK_RECORD_DIR: process.env.CLOCKBREAK_RECORD_DIR ?? "data/demo-record" },
    url: `http://127.0.0.1:${port}/health`,
    timeout: 60_000,
  },
});
