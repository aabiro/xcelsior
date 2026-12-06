import { defineConfig, devices } from "@playwright/test";
import { SESSION_FILE, settings } from "./lib/env";

/**
 * The synthetic monitor: production, from outside, as a customer uses it.
 *
 * Every file in checks/ is one check, named by its file (site, login, jobs, …).
 * `api/scripts/synthetic_alerts.py` reads the JSON report and decides, across
 * runs, whether anyone is told. Nothing here alerts by itself.
 *
 * One retry inside the run: a single failure is a retry, not an alarm. The
 * alert script then needs the check to fail on consecutive runs as well.
 *
 *   SYNTHETIC_EMAIL=… SYNTHETIC_PASSWORD=… npx playwright test
 */

// The installed Chrome, not a Playwright download: hosted runners ship one, and
// it is the browser customers actually use. XCELSIOR_PLAYWRIGHT_EXECUTABLE_PATH
// points at another binary where the system one cannot run Playwright.
const browser = process.env.XCELSIOR_PLAYWRIGHT_EXECUTABLE_PATH?.trim()
  ? { launchOptions: { executablePath: process.env.XCELSIOR_PLAYWRIGHT_EXECUTABLE_PATH.trim() } }
  : { channel: "chrome" as const };

const desktop = { ...devices["Desktop Chrome"], ...browser };

export default defineConfig({
  testDir: "./checks",
  outputDir: `${settings.outputDir}/artifacts`,
  fullyParallel: false,
  // One worker: the suite is small, and one session per run is gentler on the
  // per-IP auth limit than several logging in at once.
  workers: 1,
  retries: 1,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: [["list"], ["json", { outputFile: `${settings.outputDir}/report.json` }]],
  use: {
    baseURL: settings.baseUrl,
    screenshot: "only-on-failure",
    // Never a trace: it records cookies and response bodies, and a public
    // repository's run artifacts are readable by anyone signed in to GitHub.
    trace: "off",
    video: "off",
    extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1" },
  },
  projects: [
    {
      name: "outside",
      testMatch: /(site|tls|inventory|serverless|boundaries|jobs|billing|mcp|drill)\.spec\.ts/,
      use: desktop,
    },
    { name: "login", testMatch: /login\.setup\.ts/, use: desktop },
    {
      name: "console",
      testMatch: /console\.spec\.ts/,
      dependencies: ["login"],
      use: { ...desktop, storageState: SESSION_FILE },
    },
  ],
});
