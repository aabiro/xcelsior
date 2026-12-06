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
page, plus: an admin page opened by a customer loaded admin data (an admin API
call answered 2xx). That last one is a data leak even though the check is a
warning: treat it as an incident.

## hardening

Header hardening on every host (warning, sweep). An API or MCP answer without
`X-Content-Type-Options: nosniff`, a host naming its server version, or a host
without HSTS. Not an emergency; fix in nginx (`api/nginx/`) or the API
(`api/api.py`) and deploy.

## The monitor itself

A lane's runs have produced nothing three times in a row (the suite did not
start, or the runner had no internet). Nothing is being checked. Look at the
workflow runs (Actions → Synthetic monitor / Synthetic sweep). If the workflow
has stopped running altogether, Prometheus says so instead
(`XcelsiorSyntheticMonitorSilent`).
