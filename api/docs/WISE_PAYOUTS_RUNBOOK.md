# Wise payouts runbook

Wise is the third provider payout rail, beside Stripe Connect and PayPal. Code: `billing/wise_payouts.py`, `api/routes/wise.py`, migration `159`. Tests: `tests/test_wise_payouts.py`.

It runs on a Wise **business** account with a personal API token. No partner agreement is involved.

## How a payout moves

1. A provider withdraws its balance to Wise: `POST /api/providers/{id}/withdrawals` with `{"method": "wise"}`, from the earnings page, or the automatic withdrawal on its tier's payout days. Once the withdrawal is past its hold or review, the balance's rows move to the Wise rail as `queued` (`provider_payouts._hand_to_wise`). The amounts come from the ledger. The per-job `POST /api/providers/{id}/payout` is retired and answers 410.
2. Once a day (or when an admin calls `POST /api/admin/wise/payouts/batch`) each provider's queued rows are added up into one `wise_payouts` row, `pending_approval`. Nothing has been sent to Wise.
3. An admin approves it: `POST /api/admin/wise/payouts/{id}/approve`.
4. Within two minutes the worker creates a quote and a transfer at Wise. The payout is `awaiting_funding`.
5. A person funds the transfer in the Wise app (default), or the worker funds it from the Wise balance (`XCELSIOR_WISE_AUTO_FUND=1`).
6. Wise reports `outgoing_payment_sent`. The payout is `sent` and its ledger rows are `paid`.

The provider bears Wise's fee: the transfer's source amount is the provider's share, and Wise takes its fee from that. The fee quoted is stored on the payout (`fee_micros`).

## Funding and top-ups

Wise gives a personal token no way to pull money into the balance. The balance is topped up by a person: in the Wise app, or by bank transfer to the account details Wise shows for the CAD balance.

What is automatic:

- Every two minutes the worker compares the CAD balance with the payouts that are approved or already created at Wise. When the balance is short it emails the admin address the exact amount to add. It says so again only if the shortfall grows, or after six hours.
- `GET /api/admin/wise/status` shows `balance_cad`, `committed_cad`, `top_up_needed_cad` and `top_up_needed_if_all_approved_cad`, so the amount is known before approving.
- With `XCELSIOR_WISE_AUTO_FUND=1`, a transfer whose amount the balance covers is funded without a person. A transfer the balance does not cover waits; it is funded on a later pass once the balance is topped up. Default is off: a person funds each transfer in the Wise app.

## Controls

| Control | Where | Default |
|---|---|---|
| Kill switch | `XCELSIOR_WISE_PAYOUTS_ENABLED` | off |
| Funding by a person in the Wise app | `XCELSIOR_WISE_AUTO_FUND` | manual |
| Cool-off after a destination is set or changed | `XCELSIOR_WISE_RECIPIENT_COOLOFF_HOURS` | 72 h; production never below 24 h |
| Cap per payout | `XCELSIOR_WISE_MAX_PAYOUT_CAD` | 2000 |
| Cap on approvals in 24 h | `XCELSIOR_WISE_DAILY_CAP_CAD` | 5000 |
| Minimum payout | `pricing_configs.payout_minimum_micros`, the one minimum every rail uses (migration 224; changed with `POST /api/admin/price-book/configs`) | $20, between $12 and $20 |
| Who may approve, link, reject or release | a platform admin signed in to the dashboard | API keys, the master token, agent keys and connector tokens are refused |
| Destination check before every transfer | Wise's recipient is read back and compared with the fingerprint stored at batching | always |
| Webhook signature | RSA-SHA256 against Wise's published key, pinned in source | always |

Bank details are never stored. A destination is Wise's recipient id, a masked hint and a fingerprint.

## First-time setup

1. In Wise, create a personal API token on the business account. Restrict it to the API server's IP address. Put it in the server's `.env` as `XCELSIOR_WISE_API_TOKEN`. Do not paste it anywhere else.
2. Find the business profile id and set `XCELSIOR_WISE_PROFILE_ID`:

   ```bash
   curl -s -H "Authorization: Bearer $XCELSIOR_WISE_API_TOKEN" https://api.wise.com/v2/profiles
   ```

3. Set `XCELSIOR_WISE_ENV=production`. Leave `XCELSIOR_WISE_PAYOUTS_ENABLED=0` for now.
4. Apply migration 159 and deploy.
5. Subscribe the webhook (once per environment):

   ```bash
   curl -s -X POST -H "Authorization: Bearer $XCELSIOR_WISE_API_TOKEN" -H "Content-Type: application/json" "https://api.wise.com/v3/profiles/$XCELSIOR_WISE_PROFILE_ID/subscriptions" -d '{"name":"xcelsior-transfers","trigger_on":"transfers#state-change","delivery":{"version":"4.0.0","url":"https://xcelsior.ca/api/billing/wise/webhook"}}'
   ```

   Wise sends a test delivery; it is recorded in `wise_webhook_inbox` with outcome `test`. The poller covers a missed delivery, so the webhook is an accelerator, not a dependency.
6. Check the Wise payouts card on the admin revenue page (or `GET /api/admin/wise/status`): it shows the switches, the caps, the balance and how much to add.
7. Set `XCELSIOR_WISE_PAYOUTS_ENABLED=1` and restart the API and the background worker.

If payment approvals are configured on the Wise account, transfers created by API are refused ("missing approval"). The payout stops at `needs_review` with that message.

## Adding a provider

Providers enter their own bank details on the earnings page (`XCELSIOR_WISE_BANK_DETAILS`, on by default):

1. The provider picks the currency they receive. The form's fields are Wise's account requirements for that currency (`GET /api/providers/{id}/wise/bank-requirements`, which asks Wise `GET /v1/account-requirements` for the largest payout). A field Wise marks as changing the form, such as person or business, or the country, asks Wise again (`POST` to the same route). The form's own words are in the dashboard's language (English or French); field names, choices and Wise's error messages are Wise's, asked for in that language with `Accept-Language`. Wise documents the header for other endpoints, not this one, and answers in English where it does not apply it.
2. On save (`POST /api/providers/{id}/wise/bank-recipient`), the details go to Wise as a new recipient on the business profile. Wise validates them; a refusal comes back to the field Wise names. Xcelsior stores only the recipient id Wise returns, read back with its hash, and Wise's masked summary ("EUR account ending in 3000"). The bank details are not stored or logged.
3. The provider is emailed at their address on file, the change is in the audit log (`provider.wise.destination_set`, method `bank_details`), and the cool-off starts. A payout not yet approved is put back in the queue; once one is approved the destination cannot change until it is paid or released.

Only a person at a dashboard session can do this: API keys, agent keys, client credentials and connector tokens are refused. Each provider has a rate limit on these routes.

When support sets a provider up instead, on the admin revenue page (Wise payouts, "Link a recipient") or by API:

1. In Wise, add the provider as a recipient (Wise collects and checks the bank details, or use their Wise email or Wisetag).
2. Copy the recipient id and link it: `POST /api/admin/wise/providers/{provider_id}/recipient` with `{"recipient_id": …}`.
3. The provider is emailed at their address on file. The cool-off starts.

Set `XCELSIOR_WISE_BANK_DETAILS=0` to take the provider form away; destinations already set keep working.

Provider self-service by Wise email (`POST /api/providers/{id}/wise/recipient`) is off unless `XCELSIOR_WISE_EMAIL_RECIPIENTS=1`. Wise asks to be contacted before email recipients are used, they are not available on every route, and they cannot be tested in sandbox.

## When something goes wrong

| Payout status | Meaning | What to do |
|---|---|---|
| `unknown` | Wise did not answer, or answered 5xx, when the transfer was created | Nothing. The worker retries with the same idempotency id, so there is at most one transfer. |
| `awaiting_funding` with an error | Auto-fund was refused or the balance is short | Top up the CAD balance or fund the transfer in the Wise app. Wise cancels an unfunded transfer after 14 days. |
| `needs_review`, transfer `cancelled` or `funds_refunded` | The money is back in the balance | `POST …/{id}/release`. The rows return to the queue and are batched again. |
| `needs_review`, transfer `bounced_back` | Wise is still deciding: it redelivers or refunds | Wait. If it is redelivered, the payout returns to `sent` on its own. Release is refused until Wise says cancelled or refunded. |
| `needs_review`, no transfer id | Wise refused the transfer outright | Search Wise for reference `XCL-<payout id>`. If there is none, release with `{"confirm_no_transfer": true}`. |
| `needs_review`, "destination no longer matches" | The recipient was edited or deactivated at Wise after approval | Confirm the change with the provider out of band, link the recipient again, release. |

A provider with a payout in `needs_review` gets no new payout until it is released.

To stop everything: set `XCELSIOR_WISE_PAYOUTS_ENABLED=0` and restart. Nothing is approved or created after that. Transfers already created at Wise are cancelled in the Wise app.

## Sandbox

`XCELSIOR_WISE_ENV=sandbox` uses `api.wise-sandbox.com` and the sandbox signing key. Wise notes the sandbox is most stable for GBP, USD and EUR; CAD may misbehave. Transfer states are advanced with `GET /v1/simulation/transfers/{id}/{processing|funds_converted|outgoing_payment_sent|bounced_back|funds_refunded}`.

`api/scripts/wise_sandbox_check.py` makes the rail's own Wise calls against the sandbox, in a payout's order: the bank form for EUR, GBP and USD in English and French, a refused IBAN, a recipient read back with its hash, a quote, a transfer, a simulated balance top-up, funding from the balance, the simulated states up to `outgoing_payment_sent`, and the recipient deactivated. It refuses any environment but the sandbox and never touches the database.

1. Sign up at `wise-sandbox.com` (the sandbox's two-factor code is `111111`) and finish Your account > Personal details > Complete your account with a Canadian address. Every Wise developer shares the sandbox, so use an unusual made-up name: a common one is refused as an existing account.
2. Create a personal API token in the sandbox's settings, under API tokens, with full access.
3. Put it in the ignored `.env.test` as `WISE_SANDBOX_API_TOKEN=`. The app never reads the `WISE_SANDBOX_*` names, because the test suite loads `.env.test` and must not reach Wise; the check maps them to `XCELSIOR_WISE_*` and forces the sandbox. A file outside the repository holding `XCELSIOR_WISE_ENV=sandbox` and `XCELSIOR_WISE_API_TOKEN=` also works. A file git would commit is refused.
4. Production pays from a business profile with a Canadian address, so the sandbox needs one too. Canada needs no strong customer authentication, which is what lets the token fund a transfer from the balance. The sandbox's business sign-up form answered 500 on every save (December 2026), and the newer `POST /v3/profiles/business-profile` answers 409 "already exists" once the login has a personal profile. `POST /v2/profiles/business-profile` works, with the signed-in person as the representative. Change the name and the registration number to made-up ones of your own:

   ```bash
   curl -sS https://api.wise-sandbox.com/v2/profiles/business-profile \
     -H "Authorization: Bearer $(sed -n 's/^WISE_SANDBOX_API_TOKEN=//p' .env.test)" \
     -H "Content-Type: application/json" -H "X-idempotence-uuid: $(python3 -c 'import uuid; print(uuid.uuid4())')" \
     -d '{"businessName": "Example Payout Sandbox Inc", "registrationNumber": "2000000001",
          "companyType": "FOR_PROFIT_CORPORATION", "companyRole": "OWNER",
          "businessFreeFormDescription": "GPU compute marketplace (sandbox test profile)",
          "industryCategories": ["SOFTWARE_DEVELOPMENT_PUBLISHING"], "webpage": "https://example.com",
          "address": {"addressFirstLine": "100 Test Street", "city": "Toronto", "postCode": "M5V 1A1",
                      "stateCode": "ON", "countryIso2Code": "ca", "countryIso3Code": "can"}}'
   ```
5. Run `.venv/bin/python api/scripts/wise_sandbox_check.py --env-file .env.test`. Without a profile id it lists the token's profiles; add the business one as `WISE_SANDBOX_PROFILE_ID=` and run it again.

## Not built

- Payouts in a source currency other than CAD: settlement itself requires CAD.
- Admin batch approval or recipient linking as MCP tools: `get_wise_status` and `request_provider_payout(method="wise")` are on the MCP surface. The latter previews a withdrawal by default; the withdrawal itself, destination changes and batch approvals require a human session (`_person_present`), so an agent's `confirm:true` is refused.
