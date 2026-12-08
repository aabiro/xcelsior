# Synthetic monitor

A Playwright suite that uses the live site the way a customer does, from
outside our network, all day. It answers "is Xcelsior working right now, and
is anything open that should not be?", and it is what a deploy must pass
before it counts as done.

Every check asserts content, not only status codes: a page with no prices, a
wallet whose ledger does not add up, or an MCP tool that answers with the wrong
GPUs counts as down, even when every response is a 200.

## Three lanes

| Lane | Workflow | Every | Projects | What |
| --- | --- | --- | --- | --- |
| vital | `.github/workflows/synthetic.yml` | 10 min | `outside`, `console` | the journeys customers take, end to end (about a minute) |
| sweep | `.github/workflows/synthetic-sweep.yml` | 15 min | `sweep`, `sweep-console` | every page and every GET route in the code, against what production answered when it was learned (about nine minutes) |
| canary | `.github/workflows/synthetic-canary.yml` | 30 min | `canary` | real resources made, checked and removed on the test account (under a minute; a GPU launch every 6 h once switched on; a new account every 3 h once its key is set) |

Each lane keeps its own alert state and alerts only on its own checks. The
sweep and the canary run `site` and `login` too, only so that a site or
sign-in outage explains their failures instead of alerting under each.

## What it checks

**Vital lane** (critical unless marked):

| Check | File | What a pass means |
| --- | --- | --- |
| `site` | `checks/site.spec.ts` | The homepage renders as a page (no error boundary, no same-origin 5xx, no CSP violation) and links to sign-up; `/api/status` says every required service is operational; `/healthz` answers. |
| `tls` | `checks/tls.spec.ts` | `xcelsior.ca`, `mcp.xcelsior.ca` and `docs.xcelsior.ca` present valid certificates for their own names with at least 7 days left. |
| `security` | `checks/security.spec.ts` | Pages carry HSTS (a year or more), `frame-ancestors 'self'`, `nosniff`, a safe `Referrer-Policy`, and no version in `Server` or `X-Powered-By`; plain HTTP redirects to HTTPS; CORS lets no other origin read the API with cookies; a cross-site POST is refused by the CSRF origin check. |
| `inventory` | `checks/inventory.spec.ts` | The public GPU inventory and rate card are well-formed and priced, `/pricing` shows the rate card, and `/gpu-availability` shows exactly what the inventory offers. |
| `signup` | `checks/signup.spec.ts` | `/register` renders a form that can be filled in; registering an address that has an account is refused with 409; registering with `role: admin` is refused with 403. Uses the test account's own address, so no account is ever created. |
| `latency` (warning) | `checks/latency.spec.ts` | The calls every visit makes answer within their budgets, judged on the middle of three timings. |
| `login` | `checks/login.setup.ts` | The test account signs in through the real login form and lands on its dashboard, and the API agrees who is signed in. |
| `session` | `checks/session.spec.ts` | A fresh sign-in sets an `xcelsior_session` cookie that is `Secure`, `HttpOnly` and `SameSite`, and returns a token; signing out makes the token answer 401; a wrong password gets 401 and no session. |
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
| `payments` (critical) | `checks/payments.spec.ts` | The Stripe, Stripe Connect and PayPal webhooks refuse an unsigned event with 400 (503 means the provider is not configured: payments would never be credited; 2xx means anyone could credit any wallet); the Wise webhook refuses cleanly; and PayPal and Wise themselves say the webhook is registered here (`/api/billing/webhooks/health`: the PayPal webhook id exists, points at our URL and gets the top-up events; Wise, once configured, has a transfer subscription to our URL). |
| `tenancy` | `checks/tenancy.spec.ts` | A second test customer (`site-audit-b@xcelsior.ca`) makes a launch plan; the test account then calls, with that customer's real ids, every customer route that refuses a stranger's id (wallet, ledger, invoices, usage, free credits, privacy consent and configuration, the plan) and must be refused everywhere; it tries to revoke the other customer's plan and must be refused, with the plan unchanged. The other customer reads the same URLs first, so a route nobody can read is listed as unproven, never passed. |
| `api` (warning) | `checks/api.spec.ts` | Every user and public GET route answers the test account (and every public one a stranger) as it did: no 5xx, nothing that worked now refused or missing, no 15 s timeout. |
| `pages` (warning) | `checks/pages.spec.ts` | Every page of the website (every `page.tsx`) renders: a heading, no error boundary, no uncaught error, no failing same-origin request, no CSP violation, no text like `undefined`. Pages with a parameter are opened at a real path; pages reached from an email are opened without their token and must say so. The documentation site renders. |
| `dashboard` (warning) | `checks/dashboard.spec.ts` | The same for every signed-in page. |
| `admin-pages` | `checks/admin-pages.spec.ts` | Every admin page, opened by the customer, loads no admin data: no admin API call answers it 2xx (or 5xx). |
| `hardening` (warning) | `checks/hardening.spec.ts` | API and MCP answers say `nosniff`; no host names its server version; every host sends HSTS; no host completes a TLS 1.0 or 1.1 handshake. |

**Canary lane:**

| Check | File | What a pass means |
| --- | --- | --- |
| `volumes` (critical) | `checks/volumes.spec.ts` | A 1 GB encrypted volume is created on the test account and comes back `available`, reads back, is in the account's list, is deleted and then reads back 404. First, every `synthetic-canary-*` volume an earlier run left (older than ten minutes) is deleted; more than two is a failure (deletes are not taking). Costs under a millionth of a dollar a run. |
| `launch` (critical) | `checks/launch.spec.ts` | A real GPU instance, end to end, the way an agent launches one: a launch plan from the console's quick-start template (`SYNTHETIC_LAUNCH_TEMPLATE`, default `ubuntu`) with a ten-minute spending limit, approved and executed; the instance reaches `running`, its boot log shows the GPU it was sold, its SSH port on the gateway answers with an SSH banner, it is terminated, and within one billing tick its receipt is final, reconciled, charged and within the limit. A failure quotes the instance's own error. An instance an earlier run left running is terminated first. **Off until the owner switches it on:** it runs only when the repository variable `SYNTHETIC_LAUNCH_GPU` names a GPU model (e.g. `RTX 2060`), every `SYNTHETIC_LAUNCH_EVERY_HOURS` hours (default 6, first half of the hour) and on every run started by hand. Costs a few cents a run and holds that provider's GPU for a few minutes. |
| `registration` (critical) | `checks/registration.spec.ts` | A new customer, end to end: an account is signed up through `/api/auth/register` with a `synthetic-canary+<id>@example.com` address, cannot sign in before its address is verified, is verified through `/api/auth/verify-email`, reads back as itself with an empty wallet of its own, is deleted, and its session stops working within three minutes. The server's synthetic key (`XCELSIOR_SYNTHETIC_SIGNUP_KEY`, the repository secret `SYNTHETIC_SIGNUP_KEY`) with that address marks the account as the monitor's (`core/synthetic_accounts.py`): no Telegram alert, live-feed event, email or Meta event, and the verification token comes back instead of being mailed. An account a dead run left is deleted by the server two hours on. **Off until the key is set**; every `SYNTHETIC_SIGNUP_EVERY_HOURS` hours (default 3, first half of the hour) and on every run started by hand. Costs nothing. |
| `topup` (critical) | `checks/topup.spec.ts` | A customer can pay: a new synthetic account (as `registration` makes) saves a billing address, asks `/api/billing/payment-intent` for a $5 top-up, pays it with Stripe's test Visa (`pm_card_visa`) through Stripe's API with the test-mode publishable key, and its wallet is credited by Stripe's webhook within three minutes; then the account is deleted. **No money moves**: for a synthetic account, and only for one, the server creates the payment in Stripe's test mode and applies that account's test-mode webhook (`stripe_for_customer` in `billing/stripe_connect.py`), recording the credit as a credit, never a deposit (not revenue, not counted toward FINTRAC's 24-hour total). The check pays only after the server said the payment is in test mode, and refuses a live publishable key. **Off until** the secret `SYNTHETIC_SIGNUP_KEY` and the variable `SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY` are set; every `SYNTHETIC_TOPUP_EVERY_HOURS` hours (default 6, an hour after `registration`'s, first half of the hour) and on every run started by hand. Costs nothing. |
| `inference` (critical) | `checks/inference.spec.ts` | A serverless endpoint answers from a cold start: the test account makes the `BAAI/bge-m3` embeddings preset on `SYNTHETIC_SERVERLESS_GPU` with no warm worker (`min_workers` 0), sends its first request, retries while the API answers 503 (worker warming) for up to twelve minutes, expects two 1,024-number vectors and a token count, and deletes the endpoint (a dead run's `synthetic-monitor-inference-*` endpoint is deleted by the next run). **Off until** the variable `SYNTHETIC_SERVERLESS_GPU` names a GPU model (the owner's RTX 2060); every `SYNTHETIC_SERVERLESS_EVERY_HOURS` hours (default 6, three hours after `launch`'s, which uses the same GPU, first half of the hour) and on every run started by hand. Holds that GPU while it runs; bills the test account the worker's seconds and a few tokens. |

The sweep's lists are generated from the code
(`api/scripts/generate_synthetic_manifest.py` → `manifest/pages.json`,
`manifest/routes.json`), so a new page or route is swept from its first
deploy; `tests/test_synthetic_manifest.py` fails while the manifest is stale.
Only GET is swept: a write probe would change production.

**Not covered yet.** Paying (no card on the test account; no check creates a
charge), and serverless output while the test account runs no endpoint. A
top-up creates a live Stripe payment and tax calculation, so its canary waits
on a decision about where it may pay. The serverless check covers output as
soon as an endpoint is running on the account.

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
* one launch plan on the second test customer, `synthetic-monitor-tenancy`,
  revoked by that customer (`tenancy`).
* one new account per `registration` run,
  `synthetic-canary+<id>@example.com`, deleted by the run; one a dead run left
  is deleted by the server two hours after it was made.
* one new account per `topup` run, the same kind, with a $5 test-mode credit
  and a Stripe test-mode customer and payment (test data, no money).
* one serverless endpoint per `inference` run,
  `synthetic-monitor-inference-*`, deleted by the run (or the next one).

Every request carries the header `X-Xcelsior-Synthetic: 1` and the user agent
`XcelsiorSyntheticMonitor/1.0`, so the traffic can be told apart from
customers'. Analytics calls from the pages are answered locally and never
reach PostHog. The probes that write (the sign-up refusals, the unsigned
webhook events, the cross-site POST) are all ones production must refuse.

Sign-in is limited to 10 per five minutes per IP, and the API counts
registrations too. A vital run spends about five (the login form, the session
check's own sign-in, the two sign-up probes, the API session, which is cached
for the run); a sweep run one or two.

**The second test customer** (`site-audit-b@xcelsior.ca`, tenant B) exists
only so that the tenancy check has a real other customer's ids to try. It was
provisioned like the first (`AUDIT_EMAIL=site-audit-b@xcelsior.ca` through
`api/scripts/ensure_audit_user.py`); its credentials are the repository
secrets `SYNTHETIC_TENANT_B_EMAIL` and `SYNTHETIC_TENANT_B_PASSWORD` and, for
the deploy gate and the fault drill, the gitignored `.env.audit-b`
(`AUDIT_B_EMAIL`, `AUDIT_B_PASSWORD`). It costs one more sign-in per sweep run.

Re-provisioning the audit account sets a new password. Update the repository
secret after doing that (`gh secret set SYNTHETIC_PASSWORD`), or the sign-in
check reports the old password being refused.

## When it runs

* **Vital, every ten minutes, and the sweep, every fifteen**, from GitHub's
  hosted runners, while the repository variables `HOSTED_ACTIONS` and
  `SYNTHETIC_MONITOR` are both `enabled`.
* **After every production deploy**, from `api/scripts/deploy.sh`, as a gate:
  the vital lane plus the sweep's critical checks (projects `gate-sweep`:
  `exposure` and `payments`, and `gate-console`: `admin-pages`), about four
  minutes. A failed critical check fails the deploy and alerts at once (there
  is no next run to wait for); a failed warning is reported without failing
  it.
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
* **Confirmed a minute later, not a cadence later.** When a scheduled run
  ends with a critical check one failure away from a message (DOWN or WORSE),
  the same job waits `confirm_after_seconds` (60) and runs just those check
  files again (`synthetic_alerts.py confirm-targets`, with the checks that
  failed under the same parent, so the message can name them). That rerun is
  the next run: if it fails too, the message goes out from this job, about
  three minutes after the outage began instead of ten to fifteen. If it
  passes, nobody hears about it and the daily digest counts one failure. The
  rerun never counts as a run of its own in the digest. The drill keeps the
  two scheduled runs it is meant to prove.
* **Severity.** A `critical` check going down is a Telegram message, with its
  runbook link. A `warning` check never sends one: it is recorded in the alert
  ledger and listed in the daily digest until it passes again.
* **Many pages at once is an outage.** A warning check with `critical_at` in
  `alerting.json` (`pages` 5, `dashboard` 5, `api` 10) that fails on at least
  that many distinct pages or routes at once, on 2 consecutive runs, becomes
  critical for that outage: a DOWN message saying how many are broken, and a
  RECOVERED message when it passes again. A page's several problems count as
  one page. One broken page stays a ledger row; half the site broken pages
  someone. Once critical, the outage stays critical until it recovers.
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
set -a && . ./.env.audit && . ./.env.audit-b && set +a
python3 api/synthetic/faults/run.py --out /tmp/fault-drill     # about two hours
python3 api/synthetic/faults/run.py --out /tmp/fault-drill --only cert_expiring,wallet_negative
```

Certificate faults (`"tls"` in the catalogue) need no proxy: the drill serves
a broken certificate (expiring, for another name, self-signed, or one that
still speaks TLS 1.1) from a local TLS server, trusted through
`NODE_EXTRA_CA_CERTS` like a real CA, and points the TLS checks at it with
`SYNTHETIC_TLS_HOSTS`. The baseline meets a good certificate on the same
server, so the fault is the only change.

Run it after changing a check, and add a fault to the catalogue with every new
check. What cannot be broken locally (HSTS and the HTTP redirect, the
documentation site) is listed under `cannot_be_injected`.

Last result, 2026-12-07: all 148 faults caught, over runs of the new faults
and of the 49 older ones against the changed checks. The first run of the new
ones missed four, each a check that was wrong rather than a fault: the token
check altered a character the API never reads (its tokens are opaque), the
malformed-JSON probe was sent as valid JSON (Playwright encodes a string
body), a dashboard page that bounces through /login was not seen because the
login page sends a signed-in visitor straight back, and the admin-crash fault
broke a call no customer page makes (it now belongs to the exposure check).
Two signup faults once "escaped" because the drill's own registrations met
the API's sign-in limit after another drill on the same IP; the pacing is now
shared by every drill on a machine, and a run that still meets the limit is
run again, or scored void, never escaped.

A fault in a warning check (api, pages, dashboard, hardening, latency) that
breaks one or two things is caught as a ledger row and the digest, not a
message: a route answering who it must refuse is the exposure check's, and
that one sends. A fault that breaks many pages or routes at once must be
caught as a DOWN.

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
`playwright.config.ts` (and in `gate-sweep` or `gate-console` if it is a
critical sweep check);
report what it finds with `expectNone` (`lib/problems.ts`); and add a fault for
it to `faults/catalogue.json`. `tests/test_synthetic_alerts.py` fails until the
config, the projects, the runbook and `checks/` agree.
