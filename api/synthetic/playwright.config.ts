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
  // The repository is public, and so are its Actions logs: in CI the console
  // gets check names and outcomes only (lib/terse-reporter.ts). What failed and
  // why goes to Telegram and the alert ledger, which are private.
  reporter: [
    process.env.CI ? ["./lib/terse-reporter.ts"] : ["list"],
    ["json", { outputFile: `${settings.outputDir}/report.json` }],
  ],
  use: {
    baseURL: settings.baseUrl,
    screenshot: "only-on-failure",
    // Never a trace: it records cookies and response bodies, and a public
    // repository's run artifacts are readable by anyone signed in to GitHub.
    trace: "off",
    video: "off",
    extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1" },
  },
  // Each pattern is anchored to a whole file name: unanchored, "pages" also
  // matched admin-pages.spec.ts and ran it without its signed-in session.
  // Three lanes, picked with --project. The vital lane (every ten minutes) is
  // `outside` and `console`; the sweep lane (every fifteen) is `sweep` and
  // `sweep-console`; the canary lane (every thirty minutes) is `canary`, the checks that
  // make and remove real resources. The sweep and the canary run `site` too, so that a site outage explains
  // its failures instead of alerting under each. The deploy gate picks its
  // own set (below); a run with no --project runs everything, the gate's
  // exposure and payments twice.
  projects: [
    {
      name: "outside",
      testMatch:
        /\/(site|tls|security|inventory|signup|latency|session|jobs|billing|credentials|mcp|serverless|boundaries|drill)\.spec\.ts$/,
      use: desktop,
    },
    { name: "login", testMatch: /\/login\.setup\.ts$/, use: desktop },
    {
      name: "console",
      testMatch: /\/console\.spec\.ts$/,
      dependencies: ["login"],
      use: { ...desktop, storageState: SESSION_FILE },
    },
    // No whole-test retry in the sweep: its tests make hundreds of calls each,
    // and a retry doubled the lane to fifteen minutes on 2026-12-06. Each call
    // that fails is asked again on its own instead (lib/sweep.ts `call`), and
    // the alerting still needs consecutive failing runs.
    { name: "sweep", testMatch: /\/(site|exposure|payments|tenancy|api|pages|hardening)\.spec\.ts$/, retries: 0, use: desktop },
    {
      name: "sweep-console",
      testMatch: /\/(dashboard|admin-pages)\.spec\.ts$/,
      dependencies: ["login"],
      retries: 0,
      use: { ...desktop, storageState: SESSION_FILE },
    },
    // No retry: a retry would make a second real resource. Sign-in runs too,
    // so that a sign-in outage explains the canary's failures.
    { name: "canary", testMatch: /\/(site|volumes|launch|registration|topup|inference)\.spec\.ts$/, dependencies: ["login"], retries: 0, use: desktop },
    // The deploy gate (api/scripts/deploy.sh) runs the vital lane and these:
    // the sweep's critical checks, so a deploy that opens a route, breaks a
    // payment webhook or shows a customer admin data fails before anyone
    // relies on it. The sweep's warnings (every page, every route's health)
    // are left to the sweep lane.
    { name: "gate-sweep", testMatch: /\/(exposure|payments|tenancy)\.spec\.ts$/, retries: 0, use: desktop },
    {
      name: "gate-console",
      testMatch: /\/admin-pages\.spec\.ts$/,
      dependencies: ["login"],
      retries: 0,
      use: { ...desktop, storageState: SESSION_FILE },
    },
  ],
});
