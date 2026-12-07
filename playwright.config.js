import { defineConfig } from "@playwright/test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
const port = Number(process.env.INSIDE_TEST_PORT || 18741);
export default defineConfig({
  testDir: "./tests/browser",
  workers: 1,
  timeout: 180000,
  expect: { timeout: 60000 },
  use: {
    baseURL: "http://127.0.0.1:" + port,
    viewport: { width: 1350, height: 900 },
  },
  webServer: {
    command: "./start.sh",
    url: "http://127.0.0.1:" + port + "/api/state",
    reuseExistingServer: false,
    env: {
      PORT: String(port),
      INSIDE_HOME: mkdtempSync(join(tmpdir(), "inside-browser-")),
      HF_HUB_OFFLINE: "1",
    },
    timeout: 30000,
  },
});
