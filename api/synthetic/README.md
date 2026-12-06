# Synthetic monitor

A Playwright suite that uses the live site the way a customer does, from
outside our network, all day. It answers "is Xcelsior working right now, and
is anything open that should not be?", and it is what a deploy must pass
before it counts as done.

Every check asserts content, not only status codes: a page with no prices, a
wallet whose ledger does not add up, or an MCP tool that answers with the wrong
GPUs counts as down, even when every response is a 200.

## Two lanes

| Lane | Workflow | Every | Projects | What |
| --- | --- | --- | --- | --- |
| vital | `.github/workflows/synthetic.yml` | 10 min | `outside`, `console` | the journeys customers take, end to end (about a minute) |
| sweep | `.github/workflows/synthetic-sweep.yml` | 15 min | `sweep`, `sweep-console` | every page and every GET route in the code, against what production answered when it was learned (about nine minutes) |

Each lane keeps its own alert state and alerts only on its own checks. The
sweep runs `site` and `login` too, only so that a site or sign-in outage
explains its failures instead of alerting under each.

## What it checks

**Vital lane** (critical unless marked):

| Check | File | What a pass means |
| --- | --- | --- |
| `site` | `checks/site.spec.ts` | The homepage renders as a page (no error boundary, no same-origin 5xx, no CSP violation) and links to sign-up; `/api/status` says every required service is operational; `/healthz` answers. |
| `tls` | `checks/tls.spec.ts` | `xcelsior.ca` and `mcp.xcelsior.ca` present valid certificates with at least 7 days left. |
| `security` | `checks/security.spec.ts` | Pages carry HSTS (a year or more), `frame-ancestors 'self'`, `nosniff`, a safe `Referrer-Policy`, and no version in `Server` or `X-Powered-By`; plain HTTP redirects to HTTPS; CORS lets no other origin read the API with cookies; a cross-site POST is refused by the CSRF origin check. |
| `inventory` | `checks/inventory.spec.ts` | The public GPU inventory and rate card are well-formed and priced, `/pricing` shows the rate card, and `/gpu-availability` shows exactly what the inventory offers. |
| `signup` | `checks/signup.spec.ts` | `/register` renders a form that can be filled in; registering an address that has an account is refused with 409; registering with `role: admin` is refused with 403. Uses the test account's own address, so no account is ever created. |
| `latency` (warning) | `checks/latency.spec.ts` | The calls every visit makes answer within their budgets, judged on the middle of three timings. |
| `login` | `checks/login.setup.ts` | The test account signs in through the real login form and lands on its dashboard, and the API agrees who is signed in. |
| `session` | `checks/session.spec.ts` | A fresh sign-in sets an `xcelsior_session` cookie that is `Secure`, `HttpOnly` and `SameSite`; signing out makes the token answer 401. |
| `console` | `checks/console.spec.ts` | Signed in: the dashboard, billing (the same balance the API holds), instances and marketplace (every GPU on offer) pages render. |
| `jobs` | `checks/jobs.spec.ts` | A launch plan is created for an offered GPU at the advertised price, read back and revoked; the instance list holds only this account's instances; the scheduler can place every GPU the inventory offers. |
| `billing` | `checks/billing.spec.ts` | The wallet is this account's, in integer micros, and adds up; the history is a ledger whose running balance ends at the wallet balance with no break in the chain; every invoice's subtotal and tax make its total; an hourly rate is quoted. |
| `credentials` | `checks/credentials.spec.ts` | An OAuth client is created, gets a `client_credentials` token, the token works within its scope and is refused the wallet and interactive-only routes, and stops working once the client is deleted. |
| `mcp` | `checks/mcp.spec.ts` | Anonymous calls get the OAuth challenge; with the account's Quick Connect key an agent initializes, lists the tools, and `list_available_gpus` / `get_wallet_balance` return the same facts as the API. |
| `serverless` | `checks/serverless.spec.ts` | The serverless catalog is open and every preset is priced; every running endpoint on the account answers `/models` and a real chat completion. |
| `boundaries` | `checks/boundaries.spec.ts` | Garbage, expired, unsigned and tampered tokens get 401; another customer's wallet is refused; a revoked launch cannot be approved or executed; malformed and oversized requests get a quick 4xx. |
| `drill` | `checks/drill.spec.ts` | Skipped unless a run asks for it. Proves the alert path end to end. |

**Sweep lane:**

| Check | File | What a pass means |
| --- | --- | --- |
| `exposure` (critical) | `checks/exposure.spec.ts` | Every GET route, called as a stranger, refuses as it did; every admin and machine route refuses the test account; every route with an id refuses it an id that belongs to nobody. |
| `payments` (critical) | `checks/payments.spec.ts` | The Stripe, Stripe Connect and PayPal webhooks refuse an unsigned event with 400 (503 means the provider is not configured: payments would never be credited; 2xx means anyone could credit any wallet); the Wise webhook refuses cleanly. |
| `api` (warning) | `checks/api.spec.ts` | Every user and public GET route answers the test account (and every public one a stranger) as it did: no 5xx, nothing that worked now refused or missing, no 15 s timeout. |
| `pages` (warning) | `checks/pages.spec.ts` | Every page of the website (every `page.tsx`) renders: a heading, no error boundary, no uncaught error, no failing same-origin request, no CSP violation, no text like `undefined`. Pages with a parameter are opened at a real path; pages reached from an email are opened without their token and must say so. The documentation site renders. |
| `dashboard` (warning) | `checks/dashboard.spec.ts` | The same for every signed-in page, and the admin pages, opened by the customer, load no admin data. |
| `hardening` (warning) | `checks/hardening.spec.ts` | API and MCP answers say `nosniff`; no host names its server version; every host sends HSTS. |

The sweep's lists are generated from the code
(`api/scripts/generate_synthetic_manifest.py` → `manifest/pages.json`,
`manifest/routes.json`), so a new page or route is swept from its first
deploy; `tests/test_synthetic_manifest.py` fails while the manifest is stale.
Only GET is swept: a write probe would change production.

**Not covered, on purpose.** Paying (no card on the test account; no check
creates a charge), creating an account (the sign-up probes stop at the
refusals), starting a real GPU instance, creating a volume, and serverless
output while the test account runs no endpoint: each costs money or leaves
something behind, so each is the owner's call. The serverless check covers
output as soon as an endpoint is running on the account. A real cross-tenant
probe (reading a record that belongs to a second test account, rather than to
nobody) needs a second test tenant.

## The test account and its data

The suite signs in as the dedicated audit account (`site-audit@xcelsior.ca`,
provisioned by `api/scripts/provision_audit_user.sh`). It is a plain submitter
with no admin rights. Its profile is filled with obvious test data ("1 Test
Account Way", "Synthetic monitor test data, not a customer").

What the checks create, each removed by the check that made it, in a `finally`
block whether it passed or not:

* launch *plans* (a quote: no hold, no charge, no instance), named
  `synthetic-monitor-*`, revoked (`jobs`, `dashboard`);
* one OAuth client, `synthetic-monitor-*`, deleted (`credentials`; a crashed
  run's client is deleted by the next run).

Every request carries the header `X-Xcelsior-Synthetic: 1` and the user agent
`XcelsiorSyntheticMonitor/1.0`, so the traffic can be told apart from
customers'. Analytics calls from the pages are answered locally and never
reach PostHog. The probes that write (the sign-up refusals, the unsigned
webhook events, the cross-site POST) are all ones production must refuse.

Sign-in is limited to 10 per five minutes per IP, and the API counts
registrations too. A vital run spends about five (the login form, the session
check's own sign-in, the two sign-up probes, the API session, which is cached
for the run); a sweep run one or two.

Re-provisioning the audit account sets a new password. Update the repository
secret after doing that (`gh secret set SYNTHETIC_PASSWORD`), or the sign-in
check reports the old password being refused.

## When it runs

* **Vital, every ten minutes, and the sweep, every fifteen**, from GitHub's
  hosted runners, while the repository variables `HOSTED_ACTIONS` and
  `SYNTHETIC_MONITOR` are both `enabled`.
* **After every production deploy**, from `api/scripts/deploy.sh`, as a gate:
  the vital lane plus the sweep's critical checks (project `gate-sweep`:
  `exposure` and `payments`), about four minutes. A failed critical check
  fails the deploy and alerts at once (there is no next run to wait for); a
  failed warning is reported without failing it.
* **By hand**: Actions → Synthetic monitor (or Synthetic sweep) → Run
  workflow. The vital workflow's `drill` input runs the alert drill (below).

## How results become alerts

`api/scripts/synthetic_alerts.py --lane vital|sweep` turns each run's
Playwright JSON report into alerts, carrying state between runs in the Actions
cache. The settings are in `alerting.json`, what to do for each check in
`RUNBOOK.md`; `tests/test_synthetic_alerts.py` holds the rules:

* A check must fail on **2 consecutive runs** to go DOWN, and pass on 2
  consecutive runs to be RECOVERED. A single bad run never alerts. Inside a
  run, a vital test is retried once; the sweep instead asks each failing call
  or page once more (a whole-test retry would repeat hundreds of calls).
* **Severity.** A `critical` check going down is a Telegram message, with its
  runbook link. A `warning` check never sends one: it is recorded in the alert
  ledger and listed in the daily digest until it passes again.
* **State changes only.** One message when a check goes down, one when it
  recovers. Nothing in between, except:
* **A known failure never hides a new one.** A check that is already down and
  finds something new (a second route open, a further test failing) on 2
  consecutive runs sends a WORSE message naming only the new problem. Checks
  name what they found as `problem` annotations (`lib/problems.ts`); timings,
  ids and long numbers are blanked so the same problem reads the same every run.
* **One incident, one message.** Everything that changed in a run is one
  message, and a check whose parent is down (`console` under `login`, `login`
  under `site`) is listed under the parent rather than announced separately.
* A run that could not check anything (the runner had no internet, the suite
  did not start) changes no check. Only when that happens on 3 runs in a row is
  "the synthetic monitor itself" reported down.
* A message Telegram does not accept is kept and sent on the next run.
* Each message says what failed and what was observed, since when, when it was
  detected, links to the run's logs and to the check's runbook section.

**Soak.** Until **2026-12-13 14:00 UTC** alerts are recorded, not sent: each
would-be alert appears in the run summary and in the daily digest, so false
positives can be found before anyone relies on the alerts. The first run after
the soak sends one "alerts are live" message. The drill is never held back.

**The alert ledger.** Every run posts its lane's state to
`POST /api/ops/synthetic/episodes` (bearer `XCELSIOR_SYNTHETIC_INGEST_TOKEN`,
the same value as a repository secret and in production's environment). Each
outage is a row in `ops_alerts`, source `synthetic`, that stays untriaged
until someone records what it was (`python api/scripts/alert_queue.py`, or the
admin control-plane page's Alert Ledger tab). A check that failed under a
parent already down is recorded as explained by the parent's row.

**Daily digest.** At 13:00 UTC, one message per lane with what stayed below
the alert threshold in the last 24 hours (checks that failed once, checks that
passed only on retry, runs that could not check anything, open warnings,
would-be alerts during the soak). No digest is sent on a quiet day.

**Delivery.** Telegram, through the monitor's own bot: the secret
`XCELSIOR_TG_MONITOR_TOKEN`, to `XCELSIOR_TG_MONITOR_CHAT_ID` (or
`XCELSIOR_TG_CHAT_ID`). It never uses the scheduler's or Alertmanager's bot.

**The public log says nothing.** The repository is public, and so are its
Actions logs and summaries. In CI the console gets check names and outcomes
only (`lib/terse-reporter.ts`), the summary table has no error text, and the
alert script prints the first line of each message. What failed and why goes
to Telegram and the ledger.

**Who watches the watcher.** If either workflow stops running (Actions
disabled, the schedule paused, the repository variable unset), the production
Prometheus notices: a timer on the server records when the quieter lane last
finished a scheduled run (`api/scripts/synthetic_heartbeat.py`), and the
`XcelsiorSyntheticMonitorSilent` rule alerts after an hour without one.

The workflow run itself stays green when checks fail: the alerting decides who
hears about it, and GitHub's failure emails would only repeat it without the
thresholds.

## Learning what production answers

The sweep judges each route against `manifest/expected-status.json`: what
production answered, per persona, when it was last learned. A route that
refused and now answers is an exposure; one that answered and now refuses, or
fails, is a health problem. A route not yet learned is only reported when it
lets in a stranger or answers for someone else's id.

To learn again (after routes changed on purpose):

```bash
cd api/synthetic
SYNTHETIC_LEARN=1 SYNTHETIC_EMAIL=… SYNTHETIC_PASSWORD=… \
  npx playwright test --project=sweep checks/exposure.spec.ts checks/api.spec.ts
# twice, a few minutes apart: an answer that differs between runs is kept as a list
```

That writes `results/learned.json`. Review it before copying it over
`manifest/expected-status.json`: `tests/test_synthetic_manifest.py` refuses an
expectation that lets a stranger into a guarded route, or a customer into an
admin route or another tenant's record, unless that route is named in the
test with the reason it is intended. Never learn a hole as normal: the
privacy routes found open on 2026-12-06 are expected 403, the fixed answer,
so the sweep reports them until the fix is deployed.

## The alert drill

To prove the whole path (suite → state → Telegram), run the vital workflow by
hand twice with `drill: fail`, then twice with `drill: pass`. The second
failing run sends one DOWN message for "Alert drill (a deliberate failure)",
and the second passing run sends one RECOVERED. Scheduled runs in between skip
the drill and leave its state alone.

## The fault drill

`faults/run.py` proves the checks catch what they exist to catch. It puts a
local proxy (`faults/proxy.py`, mitmproxy) between the monitor and production
and, one at a time, breaks what each entry in `faults/catalogue.json` stands
for: a 500 on registration, a ledger entry with the wrong amount, an admin
route answering a customer, a webhook accepting an unsigned event, and so on.
Production is never changed: the proxy rewrites answers on their way back, and
answers every write a fault is about itself. Each fault is scored caught,
escaped, or not exercised (the monitor never made the call), and each caught
fault is replayed through the alerting to show the message it would send.

```bash
set -a && . ./.env.audit && set +a
python3 api/synthetic/faults/run.py --out /tmp/fault-drill     # about 45 minutes
```

Run it after changing a check, and add a fault to the catalogue with every new
check. What a proxy cannot break (the TLS check, HSTS and the HTTP redirect,
the documentation site) is listed under `cannot_be_injected`.

Last result, 2026-12-06: all 49 faults caught. Getting there needed two
faults fixed (placement read the wrong fields, and the admin-data fault broke
a call a customer's admin pages never make), and the proxy taught to stream
event streams and to leave HTML alone. Until then, its own artifacts made the
dashboard time out and /blog fail. A fault in a warning check (api, pages,
dashboard, hardening, latency) is caught as a ledger row and the digest, not
a message: a route answering who it must refuse is the exposure check's, and
that one sends.

## Running it locally

```bash
cd api/synthetic
npm ci
set -a && . ../../.env.audit && set +a
export SYNTHETIC_EMAIL="$AUDIT_EMAIL" SYNTHETIC_PASSWORD="$AUDIT_PASSWORD"
npx playwright test --project=outside --project=console        # the vital lane
npx playwright test --project=sweep --project=sweep-console    # the sweep
# What would be sent, without sending it:
python3 ../scripts/synthetic_alerts.py evaluate --lane vital --report results/report.json --dry-run
```

It uses the system Chrome (`channel: "chrome"`); set
`XCELSIOR_PLAYWRIGHT_EXECUTABLE_PATH` to use another Chromium. Leave a few
minutes between repeated local runs (the sign-in limit). Results go to
`results/` (gitignored); no trace or session file is ever uploaded, and the
workflows keep failure screenshots of public pages only, for three days.

## Adding a check

A check belongs here only if its failure means customers are affected, or
exposed, now. Add the spec under `checks/`; add it to `alerting.json` with a
title, its lane, its severity and the parent whose failure would explain it;
add a section to `RUNBOOK.md`; list it in its lane's project `testMatch` in
`playwright.config.ts` (and in `gate-sweep` if it is a critical sweep check);
report what it finds with `expectNone` (`lib/problems.ts`); and add a fault for
it to `faults/catalogue.json`. `tests/test_synthetic_alerts.py` fails until the
config, the projects, the runbook and `checks/` agree.
