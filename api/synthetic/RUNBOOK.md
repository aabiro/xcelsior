# Synthetic monitor runbook

One section per check. Every alert links here (`Runbook:` in the Telegram
message, the `runbook` label on its alert-ledger row). Each section says what
a customer is going through, where to look first and what usually causes it.

**Critical** checks send a Telegram message when they fail on two runs in a
row, and a **WORSE** message when a check that is already down finds
something new on two runs in a row (`New:` names only that; the rest is what
the DOWN message said). **Warning** checks never send one: they open a row in the alert ledger and
appear in the daily digest until they pass again. Either way the episode is a
row in the ledger (`python api/scripts/alert_queue.py`, or the admin
control-plane page's Alert Ledger tab, source `synthetic`), and stays
untriaged until someone records what it was:
`python api/scripts/alert_queue.py triage <id> --state fixed --note "<what was wrong>" --by <you>`.

Before anything else:

* **Is it the monitor?** Open the run (the `Logs:` link). A run that could not
  reach the internet changes nothing; a check that fails while
  `curl -sS https://xcelsior.ca/healthz` from your own machine is fine may be
  the test account (a changed password, a full wallet) rather than the site.
* **What does the check see?** The run log is public, so it holds outcomes
  only. The cause is in the Telegram message (`Observed:`) and the ledger
  row's `description`. To see everything, run the check yourself:
  `cd api/synthetic && SYNTHETIC_EMAIL=… SYNTHETIC_PASSWORD=… npx playwright test checks/<check>.spec.ts`.
* **Production access** is in `api/runbooks/prod-hetzner.md`. The API's logs:
  `docker compose -f /opt/xcelsior/docker-compose.yml logs --since 30m api api-blue`.
* **After a deploy:** roll back with `api/scripts/deploy.sh --rollback` first
  and investigate second.

## site

Homepage and status report (critical). The homepage does not render as a page,
`/api/status` says a required service is down, or `/healthz` fails. Every
visitor sees it. Look at `/api/status` (it names the service), then the
frontend and API containers (`docker compose ps`). Everything else hangs off
this check: while it is down, its children are recorded as explained by it.

## tls

TLS certificates (critical). A certificate is invalid, for the wrong name, or
has under seven days left. Renewal should happen a month ahead, so this means
it has been failing for weeks. `api/runbooks/prod-hetzner.md` → Certificates.

## security

Browser protections (critical). One of: HSTS gone or short, pages that can be
framed (CSP `frame-ancestors`), no `nosniff`, a weak `Referrer-Policy`, a
`Server` or `X-Powered-By` header naming a version, plain HTTP not redirected,
CORS allowing another origin to read the API, or a cross-site POST getting past
the CSRF origin check (`csrf_origin_check` in `api/api.py`). The headers come
from nginx (`api/nginx/xcelsior.conf`), Next.js (`api/frontend/next.config.ts`)
and the API. Usually a config change; revert it.

## inventory

GPU inventory and pricing pages (critical). The public inventory or rate card
is empty, unpriced or malformed, or `/pricing` and `/gpu-availability`
disagree with the API. Check `/api/v2/gpu/available` and
`/api/pricing/reference` directly, then whether hosts are online
(admin → control plane).

## signup

Sign-up (critical). The `/register` form does not render, an address that
already has an account is not refused with 409, or registering with
`role: admin` is not refused with 403 before anything else. The last one is a
privilege escalation: stop sign-ups (`api/routes/auth.py` `api_auth_register`)
until it is fixed. The probes use the test account's own address, so they
never create an account.

## latency

Response times (warning). The middle of three timings of a call every visit
makes is over its budget (`checks/latency.spec.ts`). Look at the API's
latency in Grafana and the database's slow queries; a single slow call usually
points at one query.

## login

Sign-in (critical). The test account cannot sign in through the form. If
customers can (ask, or try your own account), the test account is the cause:
re-provision it with `api/scripts/provision_audit_user.sh` and update the
`SYNTHETIC_PASSWORD` secret. A 429 means the sign-in limit (10 per five
minutes per IP) was spent, by the monitor's own retries or by an attack.

## session

Session cookie and sign-out (critical). The session cookie lost `Secure`,
`HttpOnly` or `SameSite`, or a token still works after signing out. Either is
an account-takeover risk. Cookie flags are set by `_set_auth_cookie` in
`api/routes/_deps.py`; revocation is the session store.

## console

Signed-in dashboard (critical). A dashboard page shows its error boundary, a
same-origin request fails, the billing page shows a different balance from the
API, or the marketplace leaves out a GPU on offer. Open the page signed in
with the browser console open.

## jobs

Plan, place, read back and cancel a launch (critical). A launch plan cannot be
created at the advertised price, read back or revoked; the instance list shows
another account's instance (a tenancy breach: treat as an incident); or the
scheduler cannot place a GPU the inventory offers, so every launch of it
fails. For the last, compare `/api/v1/placements/simulate` with the host's
admission state in the control plane.

## billing

Wallet, ledger, invoices and quotes (critical). The wallet is not in integer
micros or does not add up, the history's running balance does not end at the
wallet balance (a lost or doubled charge), an invoice's subtotal and tax do
not make its total, or a GPU has no hourly rate. Money: do not "fix" balances
by hand; find the transaction that broke the chain (`Observed:` names it) and
reconcile it through billing.

## credentials

OAuth clients and scoped machine tokens (critical). Creating a client,
getting a `client_credentials` token, scope enforcement or revocation broke.
Every SDK, Terraform and CI integration authenticates this way. A token that
reads outside its scope, or still works after its client is deleted, is a
security incident. The check deletes its own client; a crashed run's
`synthetic-monitor-*` client is deleted by the next run.

## mcp

MCP endpoint and tool calls (critical). Agents cannot connect to
`mcp.xcelsior.ca`, list tools, or get the same GPUs and balance as the API.
`api/runbooks/mcp-edge.md`.

## serverless

Serverless catalog and endpoints (critical). The catalog is off, a preset has
no token price, or a running endpoint on the test account does not answer.

## boundaries

Auth and permission boundaries (critical). A garbage, expired, unsigned or
tampered token was not refused with 401; another customer's wallet answered;
a revoked launch could be approved or executed; or a malformed or 2 MB request
got a 5xx. Each is a security or abuse hole: treat as an incident.

## exposure

Every route refuses who it must (critical, sweep). A GET route that refused a
stranger now answers one, a route nobody reviewed answers a stranger, an admin
or machine route answers a customer, or a guarded route fails with a 5xx for a
stranger. `Observed:` names the route and the status. Find the handler in
`api/docs/generated/endpoint-inventory.md` and check its guard. If the change
was intended (a route made public on purpose), learn it again (README →
Learning) and commit the new expectation; otherwise roll back.

## payments

Payment webhooks verify signatures (critical, sweep). A Stripe, Stripe Connect
or PayPal webhook answered an unsigned event with something other than a 400.
A 503 means the provider is not configured on production (a missing
`STRIPE_WEBHOOK_SECRET` or the provider's equivalent): customers pay and are never credited.
A 2xx means an unsigned event was accepted: anyone can credit any wallet;
disable the webhook route now. Stripe retries for three days, so after fixing
a 503 the missed events arrive by themselves; check the Stripe dashboard's
webhook log.

`paypal webhook: <verdict>` comes from PayPal itself (the server asks it,
at most every ten minutes). `unset`: `PAYPAL_WEBHOOK_ID` is missing from the
production `.env`. `unknown_id`: PayPal does not know that id in this app (a
sandbox id in live, or a webhook deleted in the dashboard). `wrong_url`: the
id belongs to a webhook pointing elsewhere. `missing_events`: it is not
subscribed to CHECKOUT.ORDER.APPROVED, CHECKOUT.ORDER.COMPLETED and
PAYMENT.CAPTURE.COMPLETED. Fix it in the PayPal developer dashboard (Apps &
Credentials → the live app → Webhooks): the webhook for
`https://xcelsior.ca/api/billing/paypal/webhook`, its Webhook ID copied into
`PAYPAL_WEBHOOK_ID` on the server, then restart the API. `wise webhook:
not_subscribed`: run step 5 of `api/docs/WISE_PAYOUTS_RUNBOOK.md`.
`unreachable`: the provider's API did not answer the server; it is asked again
within about a minute.

## tenancy

One customer cannot reach another's records (critical, sweep). The test
account read, or failed instead of refusing, a record of the second test
customer through a route that refuses a stranger's id; or revoked that
customer's launch plan. This is a cross-tenant data leak: treat it as a
security incident. `Observed:` names the route. The guard on that route checks
that a record exists but not whose it is; compare it with
`_require_customer_access` in `api/routes/_deps.py`. If the check says no
route was proven, the second customer could not read its own records: its
account or credentials changed (README → The test account and its data).

## api

Every API route answers as it did (warning, sweep). A user or public GET route
answers differently from when it was learned: a 5xx, a route that answered
200 now refused or missing, or no answer in 15 s. `Observed:` lists them. A
route that now answers differently on purpose is learned again (README →
Learning).

## pages

Every public page renders (warning, sweep). A page of the website (every
`page.tsx`, from `manifest/pages.json`) shows its error boundary, no heading,
an uncaught error, a failing same-origin request, a CSP violation or broken
text; or the documentation site does not render. A page production does not
serve at all is left out with its reason (`UNSERVED_PAGES` in
`api/scripts/generate_synthetic_manifest.py`); each of those is a finding to
fix, not a page that is fine.

## dashboard

Every dashboard page renders (warning, sweep). The same, for every signed-in
page. Five or more pages broken at once on two runs is an outage and is sent
as one (README → Many pages at once).

## admin-pages

Admin pages show a customer nothing (critical, sweep). An admin page, opened
in the test customer's browser session, made an admin API call that answered
2xx: admin data reached a customer's browser, whatever the page showed. This
is a data leak: treat it as a security incident. First, find the route in
`Observed:` and check its guard (`_require_admin` or the router dependency) in
`api/routes/`; the exposure check usually fails on the same route. A 5xx
means the route got past its guard far enough to fail: look at the API's log
for that path.

## hardening

Header hardening on every host (warning, sweep). An API or MCP answer without
`X-Content-Type-Options: nosniff`, a host naming its server version, a host
without HSTS, or a host that still completes a TLS 1.0 or 1.1 handshake. Not an
emergency; fix in nginx (`api/nginx/`) or the API (`api/api.py`) and deploy.
xcelsior.ca's TLS is Cloudflare's edge: its old protocols are switched off in
the Cloudflare dashboard (xcelsior.ca → SSL/TLS → Edge Certificates → Minimum
TLS Version: 1.2), not in nginx.

## volumes

Make and remove a storage volume (critical, canary). Creating a 1 GB encrypted
volume on the test account failed, came back in `error`, was missing from the
account's list, or still read back after it was deleted. Customers cannot make
volumes, or a deleted one is still there and billed. `Observed:` says which
step. A volume in `error` is the storage server: the API provisions it over SSH
(`XCELSIOR_NFS_*`, `api/docs/VOLUMES_RUNBOOK.md`), so check that server's disk,
its LUKS tools and the API's SSH to it, then `POST /api/v2/volumes/{id}/retry`
or delete it. "Volumes earlier runs left behind" means deletes are not taking:
the account's `synthetic-canary-*` volumes pile up until creating hits the
per-account limit.

## launch

Launch, use and stop a GPU instance (critical, canary; only while
`SYNTHETIC_LAUNCH_GPU` is set). An instance launched through a launch plan, as
agents launch, did not reach `running`, could not see its GPU, did not answer
SSH on the gateway, would not terminate, or was billed wrongly. `Observed:`
says which step and quotes the instance's own error. Customers' launches are
failing or being billed for something else:

- Not running: read the job's error (`GET /instance/{id}`, or `job_logs` on
  the box). "invalid literal for int() with base 16" was a plan job id the
  worker could not turn into an SSH port (fixed 2026-12-07); an image pull or a
  read-only file system is the host or the image. "No reason recorded" with
  the job failed seconds after its lease: read the worker's own log on the
  host (`journalctl -u xcelsior-worker`); a launch without an image fails
  there ("has no image specified") and reports nothing back.
- No SSH banner: the SSH gateway on the box (`hosts/ssh_gateway.py`) routes a
  job only on the port its id derives; check the gateway's routes and the
  host's tunnel.
- Billing: the receipt (`GET /api/instances/{id}/receipt`) shows the meter,
  the cycles and the wallet debit side by side. The final slice is charged at
  the next billing tick (every five minutes), so they differ for that long;
  longer than that is the billing loop (`_settle_terminal_gpu_periods`).

The instance is terminated in a `finally`, and its spending limit stops it at
ten minutes regardless. To turn the check off, delete the repository variable
`SYNTHETIC_LAUNCH_GPU`.

## registration

Sign up, verify, use and delete an account (critical, canary; only while the
secret `SYNTHETIC_SIGNUP_KEY` is set). A new account made through the real
endpoints could not be created, verified, signed in, read, or deleted, or the
server took the monitor's sign-up for a real one. New customers may be unable
to sign up:

- "took the sign-up as a real one": the server's `XCELSIOR_SYNTHETIC_SIGNUP_KEY`
  and the repository secret `SYNTHETIC_SIGNUP_KEY` differ, or the server has
  none (it must be at least 32 characters). That run's sign-up alerted on
  Telegram like a customer's; set the two to the same value.
- Sign-up or verification refused: read the API's log for `/api/auth/register`
  and `/api/auth/verify-email`; a 429 is the sign-in limit (ten attempts per IP
  per five minutes), which a run started by hand right after another can meet.
- An unverified account signed in: the login's verification check is broken.
  Every account can sign in without owning its address.
- Still signed in three minutes after deletion: the deletion workflow is not
  running (`privacy_deletion_requests` in the background worker, every 30 s) or
  does not revoke sessions. A customer who deleted their account is still in.

A run that dies before deleting its account leaves it marked synthetic; the
background worker's `synthetic_account_janitor` deletes it two hours later. To
turn the check off, delete the repository secret `SYNTHETIC_SIGNUP_KEY`.

## topup

Pay by card and see the wallet credited (critical, canary; only while the
secret `SYNTHETIC_SIGNUP_KEY` and the variable
`SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY` are set). A new synthetic account could
not pay $5 by card, or paid and was not credited. Customers may be unable to
add funds, or may be paying without being credited:

- "made this synthetic account's payment in live mode": the account was not
  recognised as synthetic (see registration) and nothing was paid. Fix that
  before anything else: a real account in this state would be charged.
- `/api/billing/payment-intent` answered 503 "no test-mode key": the server's
  `XCELSIOR_STRIPE_SANDBOX_SECRET_KEY` is unset or not an `sk_test_` key. 503
  "Tax could not be calculated": Stripe Tax failed; customers cannot pay either.
- Stripe refused the confirmation: the publishable key is not the same
  account's test-mode key, or the test card was declined (Stripe's message is
  in the failure).
- Not credited within three minutes: Stripe's test-mode webhook did not reach
  production or did not verify. In Stripe (test mode) → Developers → Webhooks,
  the endpoint to `https://xcelsior.ca/api/providers/webhook` must exist and be
  enabled, and its signing secret must be the server's
  `XCELSIOR_STRIPE_SANDBOX_WEBHOOK_SECRET`. On the server,
  `stripe_event_inbox` shows the event: `ignored` means it was not recognised
  as the synthetic account's (no `payment_intents` row), `failed` names the
  error. A live webhook failing the same way leaves customers charged and not
  credited.

The account is deleted by the run, or by the janitor two hours on. Its wallet
keeps the test credit, recorded as a credit. To turn the check off, delete the
variable `SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY`.

## inference

A serverless endpoint answers from a cold start (critical, canary; only while
the variable `SYNTHETIC_SERVERLESS_GPU` names a GPU). An embeddings endpoint
made with no warm worker never answered, answered wrongly, or could not be made
or deleted. A customer's endpoint that scaled to zero may not come back:

- Making the endpoint answered 400 "needs about N GB": the preset's size
  (`_PRESET_VRAM_FLOORS_GB` in api/serverless/service.py) no longer fits that GPU.
- 503 for twelve minutes: no worker got ready. Admin → Serverless shows the
  endpoint's worker: never placed means no host with that GPU is online (the
  2060 is the owner's laptop: asleep or off the network); placed but failed,
  read the worker's log on the host (`journalctl -u xcelsior-worker` there,
  and the container's log: image pull, model download from Hugging Face,
  vLLM start).
- Any other status on the first request, or vectors of the wrong size: the
  proxy or the engine is broken for every embeddings endpoint.

An endpoint a dead run left is deleted by the next run; until then it holds no
GPU (no warm worker) but is listed on the test account. To turn the check off,
delete the variable `SYNTHETIC_SERVERLESS_GPU`.

## The monitor itself

A lane's runs have produced nothing three times in a row (the suite did not
start, or the runner had no internet). Nothing is being checked. Look at the
workflow runs (Actions → Synthetic monitor / Synthetic sweep / Synthetic canary). If the workflow
has stopped running altogether, Prometheus says so instead
(`XcelsiorSyntheticMonitorSilent`).
