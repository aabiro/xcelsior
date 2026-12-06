# Synthetic monitor

A small Playwright suite that uses the live site the way a customer does, from
outside our network, every ten minutes. It is the check that answers "is
Xcelsior working right now?", and it is what a deploy must pass before it
counts as done.

Every check asserts content, not only status codes: a page with no prices, a
wallet whose numbers do not add up, or an MCP tool that answers with the wrong
GPUs counts as down, even when every response is a 200.

## What it checks

| Check | File | What a pass means |
| --- | --- | --- |
| `site` | `checks/site.spec.ts` | The homepage renders as a page (no error boundary, no same-origin 5xx, no CSP violation) and links to sign-up; `/api/status` says every required service is operational; `/healthz` answers. |
| `tls` | `checks/tls.spec.ts` | `xcelsior.ca` and `mcp.xcelsior.ca` present valid certificates with at least 7 days left. |
| `inventory` | `checks/inventory.spec.ts` | The public GPU inventory and rate card are well-formed and priced, `/pricing` shows the rate card's GPUs and prices, and `/gpu-availability` shows exactly what the inventory offers (or says there is none). |
| `login` | `checks/login.setup.ts` | The test account signs in through the real login form and lands on its dashboard, and the API agrees who is signed in. |
| `console` | `checks/console.spec.ts` | Signed in: the dashboard, billing (showing the same balance the API holds), instances and marketplace pages render. |
| `jobs` | `checks/jobs.spec.ts` | A launch plan is created for an offered GPU at the advertised price, read back, and revoked; the instance list holds only this account's instances. |
| `billing` | `checks/billing.spec.ts` | The wallet is this account's, in integer micros, and adds up; history and invoices answer; an hourly rate is quoted. |
| `mcp` | `checks/mcp.spec.ts` | Anonymous calls get the OAuth challenge; with the account's Quick Connect key an agent initializes, lists the tools, and `list_available_gpus` / `get_wallet_balance` return the same facts as the API. |
| `serverless` | `checks/serverless.spec.ts` | The serverless catalog is open and every preset is priced; every running endpoint on the account answers `/models` and a real chat completion. |
| `boundaries` | `checks/boundaries.spec.ts` | Garbage, expired, unsigned and tampered tokens get 401; another customer's wallet is refused; a revoked launch cannot be approved or executed; malformed and oversized requests get a quick 4xx. |
| `drill` | `checks/drill.spec.ts` | Skipped unless a run asks for it. Used to prove the alert path end to end. |

**Not covered, on purpose.** Paying (no card on the test account; no check
creates a charge), starting a real GPU instance (it costs money and a host),
and serverless output while the test account runs no endpoint: a standing
endpoint costs a GPU and tokens, so that is the owner's call. The serverless
check covers it automatically as soon as an endpoint is running on the account.

## The test account and its data

The suite signs in as the dedicated audit account (`site-audit@xcelsior.ca`,
provisioned by `api/scripts/provision_audit_user.sh`). It is a plain submitter
with no admin rights. Its profile is filled with obvious test data ("1 Test
Account Way", "Synthetic monitor test data, not a customer").

The only thing any check creates is a launch *plan* (a quote: no hold, no
charge, no instance), named `synthetic-monitor-*`, and the check revokes it in
a `finally` block whether it passed or not. Every request carries the header
`X-Xcelsior-Synthetic: 1` and the user agent `XcelsiorSyntheticMonitor/1.0`, so
the traffic can be told apart from customers'. Analytics calls from the pages
are answered locally and never reach PostHog.

Re-provisioning the audit account sets a new password. Update the repository
secret after doing that (`gh secret set SYNTHETIC_PASSWORD`), or the sign-in
check reports the old password being refused.

## When it runs

* **Every ten minutes**, from GitHub's hosted runners (`.github/workflows/synthetic.yml`),
  while the repository variables `HOSTED_ACTIONS` and `SYNTHETIC_MONITOR` are
  both `enabled`.
* **After every production deploy**, from `api/scripts/deploy.sh`, as a gate:
  a failed check fails the deploy and alerts at once (there is no next run to
  wait for).
* **By hand**: Actions → Synthetic monitor → Run workflow. The `drill` input
  runs the alert drill (below).

## How results become alerts

`api/scripts/synthetic_alerts.py` turns each run's Playwright JSON report into
alerts, carrying state between runs in the Actions cache. The settings are in
`alerting.json`; `tests/test_synthetic_alerts.py` holds the rules:

* A failing test is retried once inside the run. A check must then fail on
  **2 consecutive runs** (about 20 minutes) to go DOWN, and pass on 2
  consecutive runs to be RECOVERED. A single bad run never alerts.
* **State changes only.** One message when a check goes down, one when it
  recovers, nothing in between.
* **One incident, one message.** Everything that changed in a run is one
  message, and a check whose parent is down (`console` under `login`, `login`
  under `site`) is listed under the parent rather than announced separately.
* A run that could not check anything (the runner had no internet, the suite
  did not start) changes no check. Only when that happens on 3 runs in a row is
  "the synthetic monitor itself" reported down.
* A message Telegram does not accept is kept and sent on the next run.
* Each message says what failed and what was observed, since when, when it was
  detected, and links to the run's logs.

**Soak.** Until **2026-12-13 14:00 UTC** alerts are recorded, not sent: each
would-be alert appears in the run summary and in the daily digest, so false
positives can be found before anyone relies on the alerts. The first run after
the soak sends one "alerts are live" message. The drill is never held back.

**Daily digest.** At 13:00 UTC, one message with what stayed below the alert
threshold in the last 24 hours (checks that failed once, checks that passed
only on retry, runs that could not check anything, would-be alerts during the
soak). No digest is sent on a quiet day.

**Delivery.** Telegram, through the monitor's own bot: the secret
`XCELSIOR_TG_MONITOR_TOKEN`, to `XCELSIOR_TG_MONITOR_CHAT_ID` (or
`XCELSIOR_TG_CHAT_ID`). It never uses the scheduler's or Alertmanager's bot.

**Who watches the watcher.** If the workflow stops running (Actions disabled,
the schedule paused, the repository variable unset), the production Prometheus
notices: a timer on the server records when the last scheduled run finished
(`api/scripts/synthetic_heartbeat.py`), and the `XcelsiorSyntheticMonitorSilent`
rule alerts after an hour without one.

The workflow run itself stays green when checks fail: the alerting decides who
hears about it, and GitHub's failure emails would only repeat it without the
thresholds.

## The alert drill

To prove the whole path (suite → state → Telegram), run the workflow by hand
twice with `drill: fail`, then twice with `drill: pass`. The second failing run
sends one DOWN message for "Alert drill (a deliberate failure)", and the second
passing run sends one RECOVERED. Scheduled runs in between skip the drill and
leave its state alone.

## Running it locally

```bash
cd api/synthetic
npm ci
set -a && . ../../.env.audit && set +a
SYNTHETIC_EMAIL="$AUDIT_EMAIL" SYNTHETIC_PASSWORD="$AUDIT_PASSWORD" npx playwright test
# What would be sent, without sending it:
python3 ../scripts/synthetic_alerts.py evaluate --report results/report.json --dry-run
```

It uses the system Chrome (`channel: "chrome"`); set
`XCELSIOR_PLAYWRIGHT_EXECUTABLE_PATH` to use another Chromium. Sign-in is
limited to 10 attempts per five minutes per IP, so leave a few minutes between
repeated local runs. Results go to `results/` (gitignored); no trace or session
file is ever uploaded, and the workflow keeps failure screenshots of public
pages only, for three days.

## Adding a check

Keep the suite small: a check belongs here only if its failure means customers
are affected now. Add the spec under `checks/`, add it to `alerting.json` with a
title and the parent whose failure would explain it, and list it in the
`outside` project's `testMatch` in `playwright.config.ts`. The tests fail until
`alerting.json` and `checks/` agree.
