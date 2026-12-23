<!-- residency-guard: documents-removal -->
# Migration ledger

Authoritative rules and numbering history for this Alembic chain.

**Enforced by `tests/test_migration_ledger.py`.** That test is the gate;
this file is the explanation. If you change one, change the other.

Governing documents:
[control-plane blueprint](../docs/xcelsior-production-control-plane-mcp-blueprint.md)
§13, [data-architecture companion](../docs/xcelsior-production-data-architecture-companion.md)
§4.4/§14, and
[Track B](../docs/track-b-implementation-checklist.md) §B1 — which is where
this ledger is required.

---

## 1. Rules

1. **One head, always.** Never create a parallel head. Before authoring,
   run `alembic heads` and read the real head — do not infer it from a
   design document.
2. **Revision id equals the filename prefix**, zero-padded, as a quoted
   string: file `066_foo.py` declares `revision = "066"`. Create with an
   explicit id:

   ```bash
   uv run alembic revision -m "foo" --rev-id 066
   ```

   Without `--rev-id`, Alembic generates a random hash and the chain
   becomes unreadable — see the §3 anomaly.
3. **`down_revision` is the immediately preceding file's revision id.**
   No skipping, no reordering.
4. **Contract cleanup is always the last revision in the chain when it
   declares a final global cleanup.** The reserved filename markers
   `contract_cleanup` and `contract_migration` retain this rule. The actual
   cutover uses staged contractions: 127 follows 126, 130 follows 129,
   131 follows 130, 134 follows 133, 135 follows 134 and 136 follows 135.
   Later migrations can use the resulting native schema. They must never
   assume removed scaffolding still exists. The ledger gate requires all six
   named boundaries and their exact predecessors; the migration/restore and
   native-writer gates check their behavior. This replaces the old assumption
   that every contraction must wait for one final revision. Track B §B16 and
   the staged handoff (internal record
   `~/xcelsior-internal-docs/api/docs/review/2026-10-23-staged-control-plane-handoff.md`)
   own the writer changes and quiescence between these boundaries.
5. **Expand-contract only** (blueprint ADR-009, §13.8; companion §4.4).
   Additive first; backfill in bounded `SKIP LOCKED` batches with hard
   verification that aborts on unmapped rows; constraints added
   `NOT VALID`, verified, then `VALIDATE`; `CREATE INDEX CONCURRENTLY` in
   autocommit blocks on large tables; `lock_timeout` set. Contract only in
   a later release, after the legacy-use metric reads zero.
   **One table's locks at a time**, which is the operative half of "`lock_timeout`
   set". Deploys are blue-green: `scripts/deploy.sh` runs `alembic upgrade head`
   while the live API, scheduler and workers keep serving, so a migration
   competes with traffic by construction. A migration touching several tables
   goes through [`migrations/lock_safe.py`](lock_safe.py) — a transaction per
   table, a short `lock_timeout`, retry on `40P01`/`55P03` — and every statement
   in it is idempotent, because per-table commits make such a migration
   resumable rather than atomic. `migrations/env.py` must keep
   `transaction_per_migration=True`, which `lock_safe` depends on and verifies
   at runtime.

   This paragraph exists because the rest of rule 5 was prose with no gate. The
   first production deploy of `080`–`098` (2026-08-04) failed on `095` with
   `deadlock detected` at `ALTER TABLE jobs ADD COLUMN spot_rate_micros`: no
   `lock_timeout` was set, and one enclosing transaction held `ACCESS EXCLUSIVE`
   on fifteen tables while a live request held a read lock on another. Both
   halves are now gated by `tests/test_migration_lock_discipline.py`, which
   reproduces the deadlock against real PostgreSQL and then shows the per-table
   shape surviving the same contention.
6. **Every migration passes `up → down → up` cleanly** on a dev database
   *and* a production-shaped snapshot before it is applied anywhere else.
7. **Alembic is the only production DDL authority.** No runtime
   `CREATE`/`ALTER`. This is enforced in PostgreSQL itself — no runtime
   role holds `CREATE` on a schema (Track A 11.4) — and by
   `tests/test_no_runtime_ddl.py`.
8. **A migration that creates a table another migration `ALTER`s must
   `CREATE TABLE IF NOT EXISTS` first.** From-empty bootstrap broke on
   exactly this (`agent_commands`, Track A A1.6); guarded by
   `tests/test_from_empty_bootstrap.py`.
9. **Typed columns.** `TIMESTAMPTZ` for time, integer minor units or
   `NUMERIC` for money — never binary floats (companion §4.4 rules 5–6).
   Every tenant-owned table has a non-null `tenant_id` and an index
   beginning with it.

When a migration adds a table, `control_plane/db_roles.py` must assign it
to exactly one logical domain, or the drift guard in
`tests/test_db_service_roles.py` fails.

---

## 2. Numbering: what the design documents say vs. what this repository has

Both governing documents assign migration numbers that this repository has
since spent on other content. The companion anticipated this and instructs
the implementer to inspect the real head and renumber (§14, §22.10). This
table is that renumbering, recorded once so no future work guesses.

**Repository head: `225_every_host_is_told_of_a_take_change.py`.**

225 adds `take_change_notices`: one row per account that owns a host and per
change to the take, with whether its email went out (`billing/take_notices.py`).
Billing domain. The runtime floor is 225.

224 makes every billing number beside the engine and the take a setting in the
pricing config (`core/billing_terms.py`, `billing/decisions.py`):
`payout_minimum_micros` ($12 to $20, owner decision 6; the per-provider admin
override stays), `payout_first_hold_s`, `payout_review_floor_micros`,
`payout_review_multiple_bp`, `zero_balance_hold_s`,
`zero_balance_second_email_s` (whole days), `volume_storage_rate_micros`,
`min_credit_purchase_micros` and `failure_credit_hours`, each with a CHECK.
Every existing config is seeded with the value in effect: the deployment's
payout variables where they decided it (read as the code read them; a minimum
outside $12 to $20, or two rails' minimums that differ, stops the upgrade),
else the code's own. `provider_withdrawals` gains `config_version`,
`minimum_micros` and `review_ceiling_micros`, `payout_splits` and
`zero_balance_hold_steps` gain `config_version`, each referencing
`pricing_configs` (added `NOT VALID`, validated in a transaction of its own so
writes go on). A withdrawal's three terms are recorded together or not at all
(`ck_provider_withdrawals_decided_terms`; 180's `ck_provider_withdrawals_terms`
is another check, and 224 stops before writing anything when a name it adds is
held by a column or constraint that is not its own). The minimum top-up's CHECK
holds it at or under the largest top-up, so the database and
`core/billing_terms.py` accept the same configs. The steps of a hold under way record the
config in force, whose seeded hold is the one their emails promised. The
runtime floor was 224.

223 adds `support_tickets` and `support_ticket_messages`: a question a person
opens from the help page (`/faq`) or from the host panel's "Report a problem"
(with the machine's state attached), and the thread in which Xcelsior answers
it. Identity domain, like `notifications`. The runtime floor was 223.

222 adds `host_events`, the host panel's live log (what the worker checked
and found, what the platform decided, what the installer is doing, each
naming its `hosts/host_issues.py` code when it is a problem), and
`host_setup_sessions`, an install started from the panel whose copied
command carries a one-use token (only its SHA-256 is stored) that lets that
installer post its own steps until it expires.

221 makes the take a setting in the pricing config (owner decision 8):
`pricing_configs.take_rate_bp` (the flat take, 0 < bp < 10000),
`take_ladder_on` (the switch, off) and `take_ladder_json` (one take per ladder
level; `pricing_take_ladder_is_valid` refuses a missing level, a take out of
range and a higher level taken more than the one below). Every existing config
is seeded with the deployment's `XCELSIOR_PLATFORM_CUT`, or 20% when unset, on
every level, so switching the ladder on changes nothing until a level is
edited. `job_attempts` gains `take_ladder_on` and `take_level`, written once at
placement beside 213's `take_rate_bp`. The runtime floor is 221.

220 keeps host money in a ledger (Phase 6 of the definitive build plan):
`platform_ledger_transactions` (host earnings, releases and forfeits of held
earnings, deductions, withdrawals, their returns and payments, and card fees)
and `platform_ledger_postings`, whose lines sum to zero (a deferred constraint
trigger) and whose host lines equal the transaction's amount. Both refuse
UPDATE, DELETE and TRUNCATE with 202's function. `provider_balances` caches
each host's available, held and withdrawing balance, written only with the
postings. The conversion replays every earning, deduction and withdrawal into
the ledger under a lock on the three host money tables, and refuses, changing
nothing, if a host's replayed balances differ from its rows or a per-job Stripe,
PayPal or Wise settlement is still unpaid (those paths are deleted). It switches
off the `provider_settlement_daily` task. The runtime floor moves to 220.
Downgrade drops the three tables; the rows still carry every amount.

219 adds `disk_stores`: one row per stopped run whose host said, in its
`stopped` report's transaction, that it is pushing the disk to the disk
registry. A start of the instance waits while it is in progress (up to 6
hours), so a run is never placed without the disk; `outcome` says whether the
disk was stored or the host kept the stopped container. The runtime floor
moves to 219. Downgrade drops the table.

218 adds the zero-balance disk hold (G6 of the definitive billing rules):
`wallets.zero_since`, when the balance reached zero, kept by a trigger (set
when the wallet is suspended for its balance, cleared by a top-up or any other
change of status), and `zero_balance_hold_steps`, each step of one hold done
once (the email at zero, the email on day 5, the deletion at the end of day 7).
A wallet already at zero when 218 runs starts its 7 days then, so nothing is
deleted without both emails. The runtime floor moves to 218. Downgrade drops
the table, the trigger and the column.

217 adds stopped-disk storage (Phase 5 of the definitive build plan):
`pricing_configs.disk_storage_rate_micros`, what a stored disk costs per
GB-month (30000, the volume rate, for every config version; the live book's
rate is its config's), and `instance_disks`, one stored disk image per stopped
run with the rate of the day it stopped, kept for 7 days from the stop. One disk
is held per instance; a later stop's disk replaces it. The billing cycle charges
a held disk from the balance until the next run starts from it, at its locked
rate and then the book's, and charges nothing while the balance is at zero. The
runtime floor moves to 217. Downgrade drops the table and the column.

216 adds the stopped-instance rate lock (Phase 5 of the definitive build plan):
`pricing_configs.stopped_lock_s` (604800, 7 days, for every config version)
and `restart_quotes`, the rate a customer accepted to start an instance whose
lock had ended, one row per run it follows. A new run of an instance keeps the
rates of the run before it while the lock holds; after it a start takes that
day's rate, accepted first, and the run is written at the lower of that and the
book's rate when it is placed. The runtime floor moves to 216. It ships with
215, in the deploy that runs to head. Downgrade drops the table and the column.

215 adds `hosts.payout_floor_micros`: a host's private payout floor, the
lowest payout per GPU-hour it accepts, NULL for none and otherwise a positive
whole number of cents (`ck_hosts_payout_floor`). The definitive billing rules
("Hosts: floors and a fixed take rate"): a machine is offered, listed and
matched only while today's payout (the rate less the take rate, rounded down,
plus the book row's payout top-up) is at or above its floor. Placement checks
it again under the host lock against the rental's own payout. It is an expand
step: the release before it does not read the column. The runtime floor moves
to 215. It must run after 214, so it goes out once the release that holds
the schema at 213 is serving. Downgrade drops the column and its floors.

214 drops the two tables the Stripe compute catalog import filled:
`gpu_pricing`, the rate every launch used to be quoted from, and
`stripe_compute_prices` (147), the immutable copies of the Stripe Prices it
pointed at, with their `stripe_compute_price_immutable` trigger function.
Decision D3 of the definitive billing rules makes the daily price book the only
rate source; Stripe takes payments and quantity-only meters. Every launch is
quoted from the live book and a rental keeps its rates in its own columns
(213), so nothing reads either table, and the import that wrote them is
deleted. It is a contract step: the release before it quotes launches from
`gpu_pricing`, so it ships in two deploys, the first holding the schema at 213
(`XCELSIOR_DEPLOY_MIGRATION_TARGET=213`), the second running 214. Downgrade
re-creates both tables empty in their last shape, with the trigger; the
imported rows are not restored. The runtime floor stays 213.

213 gives each rental its rates as typed columns on `job_attempts`, written
once when it is placed: `billed_gpu_count`, `max_rate_micros` (the rate the
customer was shown), `customer_rate_micros` (what they pay), `list_rate_micros`,
`host_rate_micros` with the `take_rate_bp` it was worked out from, the
platform-paid `payout_topup_micros`, and `price_book_version`. `ck_job_attempts_rate_snapshot` keeps them consistent
(the customer rate is never above the rate shown nor the list rate), the price
book version references `price_books`, and the trigger
`job_attempt_rates_written_once` refuses any change to a column that has a
value. Billing, metering and settlement read only these columns. Attempts
placed earlier get their customer columns from their own frozen quote, and
their host columns stay empty. The columns are added through `lock_safe`, the
constraints added `NOT VALID` and validated in a separate unit. Downgrade drops
the trigger, the constraints and the columns. The runtime floor moves to 213.

212 adds the daily price book: `pricing_configs` (the engine's settings as
integer columns, version 1 the rules' starting values), `gpu_types` (seeded
from the imported catalog's variants, without floors), `market_references`,
`price_overrides`, `price_books`, `price_rows` and the `live_price_book`
pointer. Configs, references, books and rows refuse `UPDATE`, `DELETE` and
`TRUNCATE`; an override can only be removed, once. New tables only, through
`lock_safe`; downgrade drops them only while no book has been published. Nothing
reads the book for a launch or a bill yet. The runtime floor moves to 212: the
background worker's `price_book_publish` task reads and writes these tables.

211 drops `idx_hosts_payload_gin`, a GIN index over `hosts.payload` that no
query used and that every heartbeat paid for: it had grown to 251 MB on a
two-row table and kept most host updates from being HOT. It adds a partial
index on delivered `projection_deliveries` receipts by `delivered_at`, which
the retention delete reads in order. Both run `CONCURRENTLY` outside the
migration's transaction. Indexes only; the runtime floor stays 209.

210 drops what only the deleted Stripe Connect sample and the placement premium
used. `connect_accounts` and `connect_products` (139) held the sample
storefront's accounts and products, and `marketplace_sales` (039) the checkout
sales its deleted webhook handler recorded; nothing writes or reads them, and
provider payouts keep their own tables. A placement preference no longer
carries a premium cap: every host of one GPU model bills the same published
rate, so `placement_decisions.baseline_price_micros`, the cheapest eligible
host's rate the premium was measured from, is dropped, and the chosen host's
rate keeps a CHECK of its own (`ck_placement_price`). It refuses to run while a
job that has not finished carries a placement preference with a premium cap,
since this release refuses one; that job needs a person to end it or launch it
again. Decisions already recorded keep the preference they were asked under.
Idempotent units through `lock_safe`; downgrade re-creates the three tables and
the baseline column empty. It is a contract step: the release before it writes
the baseline column on every placement record and updates `connect_accounts` on
every erasure request, so apply it once this release is serving. It follows 209.
The runtime floor stays 205: this code reads none of what 210 drops.

209 adds the optional launch passphrase verifier and an attempt counter per
billing workspace. No existing account is enrolled. Apply before serving the
new launch paths, then drain older approval and execution processes before
enabling the setting. Rollback to code without enforcement would remove the
protection. The downgrade refuses to drop enrolled workspaces.

208 removes the last numbers a host could set as a price. Xcelsior publishes one
rate per GPU model, the same on any host, and serverless GPU time now bills it
as an instance launch does. It drops `gpu_offers.ask_cents_per_hour` (with its
`idx_gpu_offers_available` index), which admission copied from the
`cost_per_hour` a host registered with and serverless billing read first, and
`gpu_allocations.price_cents_per_hour`, a copy of that ask that charged nothing.
It removes `cost_per_hour` and the other derived price keys
(`host_metadata.HOST_PRICE_KEYS`) from every `hosts.payload`, and
`cost_per_hour` from every autoscale pool entry (the scheduler's `state` row):
a host's price is worked out from the published rate whenever it is read.
Idempotent units through `lock_safe`. It is a contract step: the release before
it reads the ask column, so apply it once this release is serving. Downgrade
adds both columns back filled with 0 and does not restore the hosts' figures.
It follows 207.

207 makes `jobs.pricing_mode` say what Xcelsior sells: a job that can still run
is `on_demand`, and a finished job (completed, failed, cancelled or terminated)
keeps the mode it ran under, so history still says how it was billed. It
refuses to run while a job that has not finished carries `reserved`; that job
needs a person to end or relaunch it on demand. The constraint is written again
`NOT VALID`, then validated. It also removes `price_per_hour`, the asking price
a host typed in and nothing billed, from every stored marketplace listing (the
scheduler's `state` row): a launch is billed the published rate for its GPU
model. Idempotent units through `lock_safe`; downgrade lets any job carry
`reserved` again and does not restore the asking prices. It follows 206. The
runtime floor stays 205: this code writes neither a reserved job nor a listing
price, and reads neither.

206 removes what only the service tiers and the old Reserved terms used. Every
rental is priced at its GPU's one published rate, and no Reserved term is on
sale. It drops `queue_bid_events`, `jobs.queue_entered_at` and the
`queue_bid_track_entry` trigger that timed a paid bid, and the `reservations`
and `reserved_commitments` tables, which recorded Reserved terms that never
charged money or held a machine, and the price-premium column of
`reputation_scores`: a reputation tier changes a host's visibility, never the
rate. It deletes the `gpu_pricing` rows of the deleted tiers and Reserved terms
and marks their `stripe_compute_prices` rows inactive, keeping the Price
identities. Idempotent units through `lock_safe`; downgrade re-creates the
tables, columns and trigger empty, and the deleted `gpu_pricing` rows come back
only by re-importing the catalog. The release before 206 writes
`queue_bid_events` on every priced launch and the premium column on every
reputation save, so run it in the cutover deploy with no launches in flight. It
follows 205. The runtime floor stays 205: this code reads none of what 206
drops.

205 drops the new-provider 0% window table 188 added and
`provider_tier_history.cut_bps`, the cut 184 recorded for each tier: every
host pays the one take rate at every ladder tier from the first rental, and a
split stores the cut it used. The tier history's terms named the column, so
they are written again without it (`NOT VALID`, then validated). The release
before it reads the window on every split, so it runs with the payout and
track-record cycles stopped. It follows 204. Runtime floor 205: a tier change
writes no cut. Downgrade restores the empty table and the column at 2000 bps.

204 removes spot pricing and preemption from the schema: once a run starts, no
host and no other customer can take its GPU away. It refuses to run while a job
waits as `preempted` or a spot job has not ended. Finished spot jobs are
recorded as on demand, `jobs.pricing_mode` accepts `on_demand` and `reserved`
only, and an attempt that ended `preempted` is recorded as `failed`. It drops
`spot_prices`, `spot_price_history`, the three `preemption_plan*` tables,
`jobs.spot_rate_micros`, the `gpu_offers` spot columns, `gpu_pricing` spot rows
and `spot_discount`, `usage_meters.spot_discount`, and the team policy's
preemption columns, and strips the spot keys from stored host registrations.
Meters and billing cycles keep the mode they were charged under. Run it with
the scheduler and background worker stopped, as 202: the release before writes
`jobs.spot_rate_micros` on every job write. It follows 203. Nothing in this
release reads what 204 drops.

203 adds `job_attempts.suspend_windows`, the seconds a resource-abuse suspend
kept the attempt's container paused, timed by the control plane, which the
meter and the wallet slices take out as they take out Automatic Resume pauses.
It adds `billing_cycles.attempt_id`, so what an attempt has paid is the sum of
its own GPU rows, and gives each existing GPU row the attempt that was running
when its period started. It follows 202 and runs in the same billing-stopped
deploy. Runtime floor 203.

202 replaces `wallet_transactions` with a double-entry ledger
(`ledger_transactions`, `ledger_postings`) and moves disputes, card refunds and
PayPal reversals, which moved no money, to `payment_notices`. Wallets gain
`paid_credit_micros`, `platform_credit_micros` and `unfunded_credit_micros`, and
`balance_micros` becomes a column generated from their sum. The ledger tables
refuse UPDATE, DELETE and TRUNCATE, and every transaction must balance at
commit. `billing/double_entry.py` is the only writer and holds the rules. The
upgrade replays every old row under those rules in one transaction, writes off
as unfunded credit the shortfall of any charge the old wallet let go below zero,
refuses to run if any wallet's balance differs from its replay less those
write-offs, then drops
`wallet_transactions`. Run it with billing stopped. It follows 201. Runtime
floor 202: every money writer and reader uses the new tables.

201 adds `job_attempts.pause_windows`: each attempt's Automatic Resume pause
windows, written only by the control plane from its own clock when a report
first shows the job paused or running again. The meter, the wallet slices and
the instance estimate read it, so a later attempt's report or a host editing
its own windows cannot change what an attempt was billed. One idempotent
nullable column, so only the catalog changes. It follows 200. Runtime floor
201: meter settlement reads it.

200 adds `attempt_checkpoint_keys`: one Automatic Resume checkpoint key per
attempt, encrypted with `security.encrypt_secret`, released only to the host
running that attempt. Erasing a key sets `key_ciphertext` to NULL and records
`erased_at` and `erase_reason`; the row stays. Control domain, with a
`tenant_id` and a tenant-first index like every governed table. One idempotent
`CREATE TABLE IF NOT EXISTS`. It follows 199. Runtime floor 200: a terminal
attempt report erases its key.

199 records why a wallet was suspended (`wallets.suspension_reason`:
`low_balance`, `admin`, or `fraud`). A deposit used to reactivate every
suspended wallet, including one an admin had held. Existing rows have no
reason and count as low balance only while the balance is at or below zero.
One idempotent column and a check constraint. It follows 197. Runtime floor
199: a deposit reads the reason.

197 records when a streamed chat's token count was estimated.
`serverless_token_ledger.usage_estimated` is false when the count is the
model's own usage, and true when the client disconnected before that chunk
arrived and the charge used the content events already sent. One idempotent
`ADD COLUMN`. It follows 195.

195 keeps, on `events_archive`, the `prev_hash` and `metadata` the hash chain
is verified from, plus `prev_hash_recorded` so a row archived before those
fields existed is not recomputed. Each statement is idempotent and runs in
its own short-lock transaction. Downgrade drops the columns. It follows 190.

190 lets a `pod_events` level-up record level 1: one verified GPU racked is a
pod now (levels 1, 4 and 8; it was 2, 4 and 8). Level 2 stays allowed for the
events written before. The terms are swapped `NOT VALID` and validated in a
second unit through `lock_safe`; downgrade refuses while a level-1 event
exists. Runtime floor 190: the rack change that reaches level 1 writes one.

189 adds `trusted_browsers.second_factor_at`: when a sign-in from that browser
passed the account's second factor and trusted or renewed it. A password or
OAuth sign-in with that account's cookie (box still ticked) skips the second
factor only when it is set; the password (or the provider) is still asked
every time. Existing rows, and browsers trusted on an account with no second
factor, stay NULL and are asked for the code once. Any change to the
account's second factor, and any new password, sets it back to NULL on all
the account's browsers. One idempotent unit through `lock_safe`; downgrade
drops the column. Runtime floor 189: every sign-in on an account with a
second factor reads it.

188 stored the new provider's 0% platform-fee window as a fact, one row per
account, written once at its first marketplace listing. The backfill gave each
account owning a listed host the window it had then (its hosts' earliest
`listed_at`). Runtime floor 188: every payout split read the table. 205 drops
it.

187 records the two decided steps of a partner's path (LISTED -> VERIFIED BY
JOBS -> CORE) on `user_profiles`: `partner_since`, written once when an admin
first makes the account a partner (a partner made a member and back keeps it,
so its `N° P-###` never changes), and `core_since`, set and cleared by an
operator. The middle step is derived from the track record, never stored. The
backfill gives each existing partner the earliest `admin.profile_kind` audit
event that made it one, else the profile row's `created_at`.
`ck_user_profiles_partner_path` (added `NOT VALID`, validated after the
backfill) keeps a partner's listed date present and core to partners only.
Runtime floor 187: partner numbers are ordered by `partner_since`.

186 adds `trusted_browsers`: one row per browser a person ticked "Trust this
browser" on, keyed by the SHA-256 of the random token the browser holds in an
httpOnly cookie, with a display label and `last_used_at`. A failed sign-in
from that browser counts against the browser alone, and the account-wide
limit never refuses it, so a stranger guessing a password cannot lock its
owner out. `user_id` cascades on account deletion. Identity domain, two
idempotent units through `lock_safe`; downgrade drops the table. Runtime
floor 186: the login route reads the table.

185 gives every host the account that owns it: `hosts.owner_user_id`, a
`users.user_id` (`ON DELETE RESTRICT`: account deletion anonymises a user and
keeps its hosts, so nothing deletes an owner), with an index. The backfill sets
it where every legacy owner field (`hosts.owner_id`, the payload's `owner` and
`provider_id`, `hosts.provider_id`) names one and the same account, and leaves
every other row NULL; `api/scripts/hosts_without_an_owner.py` lists those rows
and what their fields name. A `BEFORE INSERT` trigger refuses a new host with
no owner. It is not a `NOT VALID` check because PostgreSQL applies one to every
later update and to the proposed row of an upsert, so the release still serving
during the swap, which does not write the column, would fail every heartbeat,
and an ownerless row could not be written at all. The legacy fields stay for
that release; the contract step (in 185's docstring) validates a check, drops
the trigger and the legacy fields once no ownerless host remains. Runtime floor
185.

180 makes provider earnings a balance paid out by withdrawal. A job's split is
written on the rail `balance` once its usage is final and billed; the provider
withdraws the balance to Stripe or Wise once it reaches the platform minimum.
It adds `provider_withdrawals` (one row per withdrawal, written before money
moves, with the idempotency key Stripe receives) and
`provider_balance_adjustments` (what a provider owes after a dispute or a
host-fault refund), `payout_splits.withdrawal_id`, and on `provider_accounts`
the automatic-withdrawal choice and an admin-set minimum. Its `downgrade`
refuses once any withdrawal exists. See `billing/provider_payouts.py`.

179 is data only. Provider settlement pays a job only when its usage meter
equals its wallet charges, and two kinds of job never could: serverless
workers, whose meter was priced from the attempt's running report at the
host's list rate while the serverless biller charges from the worker's
allocation at the endpoint's price (b27ea01e: $0.0728 charged, $0.0012
metered), and jobs billed before per-attempt meters, which have charged `gpu`
cycles and no meter. It sets each serverless worker's meter to its allocation
window and its `charged` `serverless_gpu` slices (what
`attempt_billing.sync_serverless_meter` keeps it at from this release), and
gives each older job a `legacy-cycles:<job_id>` meter built from its charged
cycles where they sum exactly to its wallet charges on one host. Billing
domain, two idempotent units through `lock_safe`. The runtime floor stays at
178. Downgrade deletes the `legacy-cycles:` meters and leaves the serverless
ones corrected.

178 lets `ops_alerts.source` be `synthetic`: the synthetic monitor posts each
lane's check states to `POST /api/ops/synthetic/episodes`, and every outage it
finds becomes a ledger row (`record_synthetic_episodes` in
`control_plane/ops_alerts.py`). Control domain. The runtime floor moves to 178
because that route writes the new source. Downgrade deletes the synthetic rows
and restores the old check.

177 adds `ops_alerts`, the operations alert ledger: one row per alert episode,
copied from Alertmanager every minute by the bg worker's `ops_alert_ledger`
task and from the scheduler's HOST DOWN / JOB FAILED messages, `untriaged`
until someone records `fixed`, `expected`, `noise` or `explained`
(`control_plane/ops_alerts.py`). Control domain. The runtime floor moves to
177 because that task and the metrics collector read it. Downgrade drops the
table.

176 adds six columns to `host_gpu_devices` for a GPU its host shares with
its own work through one broker (`api/docs/shared-gpu-scheduler.md`):
`host_reserved_mb`, `host_workload_leases`, `host_workload_mb`,
`host_unyielding_mb`, `owner_busy` and `gpu_draining`. All are `NOT NULL` with a default, added without a table
rewrite; the previous release ignores them. Agent 2.4.7 reports them and every
inventory sync writes them; placement reads `owner_busy`, `gpu_draining` and `host_unyielding_mb`.
The runtime floor moves to 176 because that sync writes the columns.
Downgrade drops them.

175 adds `single_run` and `single_run_rate_micros` to `serverless_endpoints`.
Existing endpoints keep their usual worker and pricing behavior. An isolated
run must carry its approval, positive rate, spending cap and one-worker limit.
The migration enforces the cap on new writes immediately, then validates the
check in a separate transaction with a lighter lock. Application rollbacks
can retain these columns. Downgrade removes them and their check constraint.
The runtime floor moves to 175 because endpoint listings and the reconciler
read these fields.

174 is the second contract step (NORMALIZATION.md §7). It strips `priority`, `submitted_at`, `pricing_mode` and `wallet_hold_id` from `jobs.payload`, in batches of 500 that skip rows another transaction holds and then once more for those, and drops `receipt_shares.owner_id`. Every reader has laid the job columns over the payload since 171, and the code shipped with 174 no longer writes either copy; `upsert_job` keeps a column whose key the job dict does not carry, since no copy is left to supply it. The release before 174 still writes both, so it ships in two deploys: the first holds the schema at 173 (`XCELSIOR_DEPLOY_MIGRATION_TARGET=173`), the second runs 174. Downgrade writes the copies back from the columns and re-adds `owner_id` (nullable) from `jobs`. The runtime floor moves to 171: sharing a run no longer writes `owner_id`, which needs 171's nullable column.

173 adds `volume_checkpoint_reads` (`bucket`, `reserved_at`, `size_bytes`): the volume checkpoint tool records each read of a checkpoint before it starts and refuses one that would pass `XCELSIOR_OBJECT_STORE_DAILY_READ_BYTES` in any 24 hours, so object-store egress stays inside the operator's budget. Downgrade drops the table. The runtime floor is unchanged: only the tool uses it.

172 adds `volume_object_checkpoints`. It records a volume's verified
checkpoint object location, byte length, SHA-256, encryption state, and
creation time. The staging and recovery utility uses the table after the
migration. Worker mounts still use the live volumes and the runtime schema
floor stays at 170. Downgrade drops the checkpoint catalog.

171 is the contract step for 164 and 165. Rows whose user, team, client, host or worker no longer exists are deleted (a `SET NULL` reference is cleared), and every key the two left `NOT VALID` is validated (NORMALIZATION.md §6 says what that removes on production). Each user id column becomes `NOT NULL` except `chat_conversations.user_id`, `oauth_refresh_tokens.user_id`, `teams.owner_user_id` and `oauth_clients.created_by_user_id`, where NULL is a real value. `team_members` is keyed by `(team_id, user_id)`. The compatibility triggers and their functions go, then the email copies, the copied `role`/`name`/`is_admin` on `sessions` and `api_keys` (`api_keys.name`, the key's own label, stays) and `oauth_clients.created_by_email`. It also gives `receipt_shares.job_id` a key to `jobs` (`ON DELETE CASCADE`) and drops `NOT NULL` from `receipt_shares.owner_id`, a copy of the job's owner that the next contract step removes. One unit per table through `lock_safe`; downgrade re-creates the columns from `users` and `jobs` and the triggers through 164's and 165's own functions, but not the deleted rows. The runtime floor stays at 170: no code depends on anything 171 adds.

170 gives `host_gpu_devices` the GPU's outside use: `outside_processes` and `outside_vram_mb` (INTEGER NOT NULL DEFAULT 0, both checked `>= 0`) count the compute processes on that GPU the agent did not start and the GPU memory they hold, as the agent's last observation reported them (agents before 2.4.0 report none, which reads as 0). Placement counts such a GPU but never offers it. The columns have constant defaults, so adding them rewrites nothing. One idempotent unit through `lock_safe`; downgrade drops both columns. The runtime floor moves to 170.

169 adds `receipt_shares` (one row per finished run whose owner chose to count it on the public workload pages, keyed by `job_id`; `source` is `operator` for a platform admin's run and `customer` otherwise; turning a share off sets `revoked_at`). The pages store nothing of their own: they are computed from the shared runs' receipts. Billing-domain table. One idempotent unit through `lock_safe`; downgrade drops it. The runtime floor moves to 169.

168 adds `receipt_emails` (one row per finished run, keyed by `job_id`: a sweep claims it as `sending` before it emails, then records `sent`, `failed` (retried a few times) or `skipped`) and `receipt_email_settings` (one row, `enabled_since`, set when the migration runs, so runs that ended earlier are never emailed). Both are billing-domain tables. One idempotent unit through `lock_safe`; downgrade drops both. The runtime floor moves to 168.

167 makes `benchmarks` (created in 002, never written) the history of xcelsior-bench runs: each verification report from an agent that runs the benchmark adds a row, with the GPU it measured (`gpu_uuid`), the benchmark version (`bench_version`), the verification it belonged to (`verification_id`) and its `verdict` (`pass` / `fail` / `unknown`, judged on the server against the VRAM the listing advertises); the full report stays in `details`. Rows are kept as history. One idempotent unit through `lock_safe`; downgrade drops the columns. The runtime floor moves to 167.

166 gives `host_verifications` a GPU identity baseline and a hold. `identity_baseline` (JSONB, `{}` until recorded) keeps the GPU UUIDs and serials accepted at a host's first fully passing verification; every later verification is compared with it and a mismatch de-verifies the host. `hold_reason` (text, blank = none) and `hold_until` (epoch seconds, NULL = until an admin clears it) keep a de-verified host de-verified when a later benchmark passes: a swapped card or an admin rejection holds until cleared, repeated host-fault job failures hold for a set time. One idempotent unit through `lock_safe`; downgrade drops the columns. The runtime floor moves to 166.

165 adds foreign keys for thirteen live references that had none ([NORMALIZATION.md](NORMALIZATION.md) §2a): team members and invites, and `users.team_id`, to `teams`; agent keys to their OAuth client; AI confirmations to their conversation; GPU offers to their host; serverless batches, semantic cache and prefix affinity to their endpoint (and affinity to its worker); image sweep members and volume promotion files. Each child goes with its parent (`ON DELETE CASCADE`), except `users.team_id` (`SET NULL`). `oauth_clients` gains `created_by_user_id` (key to `users`, `SET NULL`), backfilled from `created_by_email`, which stays current through 164's compatibility trigger plus a second `AFTER UPDATE OF email` trigger on `users`. Indexes for the cascade scans. A key over existing orphans stays `NOT VALID` and is logged. Idempotent units through `lock_safe`; downgrade drops the keys, indexes, triggers and the column. The runtime floor moves to 165.

164 keys users by `user_id` instead of email (the expand step; [NORMALIZATION.md](NORMALIZATION.md) §1 has the why). `users` gets `user_id` as its primary key and keeps `email` unique. Thirteen tables that named their user by email (`sessions`, `api_keys`, `oauth_refresh_tokens`, `oauth_consent_grants`, `user_ssh_keys`, `mfa_methods`, `mfa_backup_codes`, `mfa_challenges`, `team_members`, `notifications`, `web_push_subscriptions`, `chat_conversations`, and `teams.owner_user_id`) gain a `user_id` column, filled by a batched `SKIP LOCKED` backfill and checked afterwards. Those, plus `agent_api_keys`, `user_avatars` and `business_logos`, get a foreign key to `users` (`ON DELETE CASCADE`; `SET NULL` for a team's owner), and `chat_messages` cascades with its conversation. A key whose table already holds rows naming no user is left `NOT VALID`, which still enforces it for new rows, and the migration logs it. The email copies stay for the release still serving: `xcl_user_identity_compat()` fills whichever of email or `user_id` a writer left out, and `xcl_users_email_sync()` rewrites the copies when an address changes. One idempotent unit per table through `lock_safe`; downgrade drops the keys, triggers and columns and restores the email primary key. The runtime floor moves to 164. The contract step is NORMALIZATION.md §6.

163 adds `slurm_submissions.charge`: whether a Slurm placement may ever be charged, fixed when it is placed. Only a placement made in a charging mode of `XCELSIOR_SLURM_PLACEMENT` (`admin`, `allowlist`, `all`) is charged; a shadow placement is closed and never charged, whatever the switch says later. Existing rows default to false. One idempotent unit through `lock_safe`; downgrade drops the column. The runtime floor is unchanged.

160 adds a business account's public face. `users` gains `business_display_name`, `business_website` and `business_tagline` (text, blank by default, so a release that does not know them keeps working). `business_logos` holds one logo per account beside `user_avatars`: the image stored is the 512 px square the API re-encoded, never the upload, and `tile` records the background a transparent logo needs behind it.

159 adds Wise as a third provider payout rail, paid in approved batches. `provider_wise_recipients` is where a provider is paid: Wise's recipient id, a masked hint and a fingerprint, never bank details, plus `payouts_enabled_after`, the cool-off after a destination is set or changed. `wise_payouts` is one row per transfer, written with its idempotency id before Wise is called, with the destination copied onto it; a partial unique index allows one open payout per provider. `wise_webhook_inbox` records each delivery once. `payout_splits` gains `wise_payout_id`, the rail `wise` and the status `in_transit`, which no claim query selects. Idempotent units through `lock_safe`; downgrade refuses while any Wise payout exists. The runtime floor is unchanged.


158 adds the Slurm submit log, the per-run billing ledger and its daily drift report (blueprint rows 2.2 to 2.4, decision D8). `slurm_submissions` is one row per submission intent, written before any `sbatch`, so a crash between `sbatch` and the mapping insert, or a timed-out `sbatch`, is resolved by the job's name rather than resubmitted. `slurm_billing_segments` keeps one row per `sacct -D -X` record of a settled job with the raw fields and the seconds each bills under the written rules; `shadow_cost_micros` is computed from the cluster's rate card and charged only once `charged` is set. `slurm_billing_drift` is the ledger against the cluster's own accounting, per cluster per day. `slurm_clusters` gains `rate_card` and `suspend_holds_gres`. Four idempotent units through `lock_safe`; downgrade drops the tables and columns. The runtime floor is unchanged.

157 makes a `slurm_job_mappings` row one submission rather than one job (decision D7): `mapping_id` becomes the primary key, `submission_name` (unique) is the name the submission carries in Slurm and in its output files (existing rows keep their job id, so names already submitted still match), and `xcelsior_job_id` is no longer unique; a job has at most one open mapping (`uq_slurm_open_job`), as it has at most one active attempt. `slurm_job_outputs` is re-keyed to `(mapping_id, stream)`. Four idempotent units through `lock_safe`; the key swap checks the current primary key first. Downgrade refuses while any job has more than one mapping. The runtime floor is unchanged.

156 adds `slurm_job_outputs.size_bytes`: the size a job's output file had when its tail was last read. On clusters whose wrapper allows `cat` but not `tail` (Alliance), the reconciler asks `ls -l` first and reads only when the file changed and is under a cap; this is what it compares against. One idempotent unit through `lock_safe`; downgrade drops the column. The runtime floor is unchanged.

155 lets a Slurm cluster be reached from the registry (plan item 1.2): `slurm_clusters` gains `ssh_host`, `ssh_port`, `remote_user`, a pinned `known_hosts_line` and a `credential_ref` (`env:NAME` or `file:/path`, never the key), and a CHECK requires the last two whenever `ssh_host` is set; rows without it keep their profile's transport. `failure_counts` keeps failed passes, accounting calls and output fetches by stage and error code for the metrics. `slurm_job_mappings` gains `derived_exit_code` (for the success verdict), `time_limit_seconds` (scheduler progress) and `left_controller_at` (what the `ending_awaiting_accounting` alert watches), and `slurm_job_outputs` accepts a `progress` stream (plan item 1.7). Three idempotent units through `lock_safe`. Downgrade deletes cached progress rows, restores 154's stream constraint and drops the columns. The runtime floor is unchanged.

154 adds `slurm_job_outputs`, the cached tail of each Slurm job's stdout and stderr (plan item 1.7). Readers (the v1 API and MCP) read only this table; a stale read records `requested_at`, and the reconciler fetches requested tails on its pass over the cluster, so output is read at most once per poll interval per job however many readers there are. `final` marks a copy taken after the job settled, which is never fetched again. Rows cascade with their mapping. One idempotent unit through `lock_safe`; downgrade drops the table. The runtime floor is unchanged.

153 makes a Slurm job id unique among open mappings only (`uq_slurm_open_cluster_job`, `WHERE terminal_at IS NULL`) instead of across every mapping ever written. A controller that loses its state numbers jobs from FirstJobId again, and ids wrap at MaxJobId, so a new job could draw the id of a settled mapping; under 067's index it could not be registered after `sbatch` had already started it. The reconciler tells jobs under one id apart by the adapter's `xcl-<xcelsior job id>` job name. Two idempotent units through `lock_safe`, the new index first. Downgrade restores 067's index and refuses while any id is mapped twice on one cluster. The runtime floor is unchanged.

152 adds the `slurm_clusters` registry the batched reconciler polls (research-only clusters can never be marketplace capacity or agent-reachable, by CHECK), the reconciler's columns on `slurm_job_mappings` (raw Slurm state and reason, exit code, start and end, `missing_since`, `last_changed_at`), and the `preempted`, `held` and `suspended` observed states. Downgrade maps those states to `unknown` and drops the table and columns.

151 clears region labels that defaults stamped rather than a person choosing them (`ca-east`, `ca-central` and the other retired picker values) from `serverless_endpoints`, `inference_endpoints`, `volumes` and `gpu_offers`, and drops the `ca-east` column default from the first two. An empty region means any region. ISO subdivision regions such as `ca-on` are kept, and hosts are untouched: their owners confirm their location. One table per transaction through `lock_safe`; every statement is idempotent. Downgrade restores the column defaults but not the cleared labels. The runtime floor stays 150.

150 adds account address, account type and onboarding intent columns. Existing accounts retain empty values until they complete their profile. The onboarding runtime requires schema 150; migrate before deploying it. The migration adds no inferred addresses or regions.

147 imports immutable Stripe price identities (`stripe_compute_prices`) and freezes attempt billing pricing snapshots. 148 records typed paid queue bids (`queue_bid_events`) and database-owned queue-entry time. The paid service-tier runtime requires both (runtime floor 148).

149 is a contract step: it drops `tier_multiplier` from `billing_cycles` and `usage_meters` once no release reads or writes it. Deploy it in the release after the code that stopped using the column is live (rule 5); it refuses to run while any row holds a multiplier other than 1. The runtime floor stays 148, so the same code runs before and after it.

144 adds optional customer business-name and GST/HST columns on `users`, and the provider seller-identity columns used for annual reporting: mailing address, tax-identifier kind, encrypted tax identifier, last four characters, and the time the supplier accepted the tax terms. Profile and payout routes query those columns. Downgrade drops the new columns.

145 stores the Facebook user id used to find an account for the data-deletion callback, and the confirmation-code table the public status page reads. Downgrade drops the column, the unique index, and the confirmation table.

146 adds the companion's `tenant_id` to that confirmation table (§4.4.10): the deletion request's tenant when the receipt names one, otherwise the receipt's own code hash, following 090's rule for privacy rows. A `BEFORE INSERT` trigger applies the same rule to rows that arrive without a tenant, so the 145 writer still serving during a blue-green deploy keeps storing receipts; it can be dropped once no 145 writer is deployed. The runtime schema floor is 146. Downgrade drops the index, the trigger and its function, and the column.

143 grants the host observation session registry to the runtime roles that
read or ingest it, skipping any role that is not provisioned yet. Apply it
before starting a service login against 142. Downgrade revokes those grants.

142 adds a durable host/session registry with monotonic generation and permanent
retirement fences, plus the accepted observation pointer. Quiesce old observation
writers before migration and grant the new control-domain table before starting
the new runtime. Retained snapshots and recorded current sessions are backfilled
in bounded locked batches; already-pruned unknown sessions are not reconstructed.
Snapshot retention cannot delete registry entries, and runtime roles cannot
DELETE them. The runtime schema floor is 142. Downgrade retains fencing evidence.


138 adds immutable operator disposition receipts for qualified duplicate
historical volume intervals. It changes no balances or source history. The
separate `dispose_historical_billing.py` command previews a private evidence
plan, requalifies it on application and commits one bounded credit with its
ledger row and receipt. Ambiguous evidence or wallet/ledger drift refuses the
operation. Runtime roles cannot rewrite these receipts. The runtime schema
floor at revision 138 remained 137; this additive operator table is not execution authority.

133 expands durable weighted scheduling policy, virtual service credit and
preemption plan records. Default policy enables no evictions. Schema 137
introduced native lifecycle intent and completed host eviction results; the
runtime floor at revision 139 moved Connect bootstrap into Alembic.

132 records explicit historical disposition after qualified recovery. Jobs
with a recovered execution record or unavailable launch evidence retain their
original rows and billing/command links, with hashed disposition receipts.
Historical rows must be terminal and unowned; disposition never invents an
admission or repairs active authority. The validated exclusion prevents these
rows being requeued, including after downgrade. New caller admissions remain
eligible. Terminal records created during the 129-to-native handoff receive
the same frozen qualification assessment before disposition.

Runtime floor is now 132 for the explicit resume guard. First deploy the
126-compatible native writers at `dfacc879` (or a separately qualified
126-compatible descendant), complete handoff and migrations through 132,
then deploy this runtime. A direct old-production-to-head deployment is not
qualified by this migration. Repairs remain `report_only`.

126 adds hash-only attempt callback credentials. 127 verifies and archives inactive
v1 lease history, then drops the obsolete table and its eight columns. Apply 127
only after the native-only runtime handoff; active/unknown leases or unreviewed
columns/dependencies abort it. Its downgrade restores the exact archived rows.
The new runtime requires at least 126 and can run there during that handoff;
127 is the later contraction step. Do not run a one-shot upgrade to 127 while
old API/background/scheduler processes can still query the v1 lease table.

128 repairs missing normalized job/host identity from recorded evidence and
host capabilities from recorded objects. It restores outbox occurrence/digest
and contract classification metadata without changing source payloads/headers
or sealed audit rows. Historical tenant/trace IDs come only from original event
headers. Newly recovered job tenancy can resolve archive attribution. Units
commit per table, use bounded SKIP LOCKED selection, and refuse incomplete
locked work; rerun after contention clears. Downgrade retains recovered facts.

129 (`129_qualify_recorded_job_specs.py`) recovers a historical execution spec
only when its saved job hash agrees with a fenced start command and attempt.
It records migration-owned assessment evidence for recovered and unavailable
history; current payload never becomes an invented approved spec. Each batch
commits independently, detects locked unfinished rows and refuses unrelated
job-state drift. Downgrade retains recovered specs and provenance.

130 contracts `jobs.phase` and `desired_state` to non-null and requires an
actual queue timestamp for pending jobs. Missing projections use recorded
status/submission evidence; unknown history aborts the table unit. The job
projection bridge now fires only for legacy status/priority/submission writes
and changes priority only when the raw priority changes. Claims, observations
and billing metadata no longer erase priority boosts or native intent.
131 removes both projection triggers and functions. The native writers own
job phase, intent, priority and queue state; host registration defaults to
pending administration. A validated host constraint refuses admitted/draining
administration without normalized operator admission. Existing inconsistent
authority refuses the host unit rather than being rewritten. Independent host
and job transactions are resumable; downgrade restores the exact 130/082
definitions and prior default without rewriting rows. Current-schema fixtures
now supply explicit native fields; older migration fixtures retain their
historical shape. The native writer rehearsal (internal record
`~/xcelsior-internal-docs/api/docs/review/2026-10-22-native-projection-writers.md`)
and the migration up/down/interrupted-unit gates cover the handoff mechanics.

This is a scoped trigger contraction, not final B16.2 cleanup. Runtime floor
remains 126. Production rollout requires 126, the native API/worker/service
handoff, 127, then the later data/column migrations. Before 131, every API,
scheduler and maintenance replica must run the qualified native writers
(`c0f4e4f4` or a qualified descendant). An Alembic upgrade is not that handoff.
The historical payload bridge and unqualified spec histories remain open.

(`125` stores one revoked client-credentials JWT id until that token's own
expiry. Downgrade drops the table.)

(`124` publishes suspended account identifiers to the SSH gateway through a
view. The gateway role does not receive the state table. Downgrade drops the
view and leaves suspension records in place.)

(`123` adds transaction-bound command and lease change requests for the current
job/attempt/host/fence only. Healthy lease extensions and duplicate ACK/release
calls add no work. Requests preserve existing claims and advance, never postpone,
due time. No backfill runs; downgrade removes the new triggers/functions while
retaining requests. Reconciler repairs use nonblocking runtime-row locks to
avoid the queue/runtime-row lock inversion. This is the schema floor.)

(`122` adds a transactional job-change trigger feeding the coalesced
reconciliation queue. Observed-generation acknowledgements do not requeue.
The bounded `job_reconciliation_recovery` task covers existing active jobs;
the migration performs no bulk backfill. Downgrade removes only the trigger
and function, retaining queued work and findings.)

(`121` adds a nullable `agent_api_keys.key_ciphertext`: the dashboard's Quick
Connect MCP and CLI keys are kept encrypted with `XCELSIOR_SECRETS_KEY` so they
can be shown again. Additive; other agent keys stay show-once. It is the schema
requirement inherited by `control_plane/schema_compat.py`, because minting writes the column.)

(`120` deletes `ssh_status.root_password` from instances that are finished or
stopped. Those passwords were stored in plaintext before the API began
encrypting them; the worker sets a fresh one whenever it sets up SSH, so none
of them is needed again. Running instances are left alone. It has no downgrade:
a deleted secret must stay deleted.)

(`119` repeats 090's float-epoch → TIMESTAMPTZ conversion for `casl_consent`
and `user_encryption_keys`, guarded on any numeric type instead of only
`double precision`. Databases whose `casl_consent` predates the first 084 held
REAL columns, slipped past 090's guard, and failed every consent write. It's a no-op where
the columns are already TIMESTAMPTZ (prod, 2026-10-10), it's idempotent, and it has no downgrade.)

(`118` revokes Quick Connect agent keys whose OAuth client no longer exists.
"Regenerate" deleted the system-managed client and minted a key for a new one,
but deleting a client never touched the keys bound to it and validation never
consults `oauth_clients`, so every rotated-away key kept working. The route now
revokes as it rotates; this clears what it left behind. Scoped by key name to
the two Quick Connect surfaces, data only, idempotent, no downgrade.)


(`117` drops 17 indexes that another index already covers. A single-column btree
index is redundant when a second has that column leading with the same
predicate — Postgres uses the second for every lookup the first could serve, and
the duplicate still costs a B-tree write on every insert. Five are exact
duplicates of a UNIQUE constraint's own index, same column and same predicate.
Index-only, so the compatibility floor in `control_plane/schema_compat.py` does
not move. `tests/test_no_index_duplicates_another.py` keeps the count at zero,
so the next composite index arrives together with the removal of the prefix it
supersedes.)

(`116` splits the low-balance warning watermark off `wallets.grace_until`.
That column carried two incompatible meanings: `serverless/service.py` reads it
as a grace deadline, and the warning rate-limiter wrote `now` into it. Safe only
because nothing ever set a *future* value — and a trap for whoever did, because
`now - last` would go negative, compare as "warned recently", and silence the
low-balance notice for the whole window. Nullable, no backfill: the watermark is
ephemeral and copying `grace_until` forward would import exactly the wrong
values.)

(`115` gives a launch somewhere to put a stated placement preference —
min uptime and max premium in **integer basis points**, because that bound
gates a price comparison and a float boundary is not the same number on
every machine. Its own columns rather than `jobs.spec`, since `spec` feeds
`spec_hash` and two identical workloads asking for different reliability
must not hash apart. `min_tier` is shape-checked, not enumerated: the tier
vocabulary is derived from `ReputationTier` and a second hand-written copy
in a CHECK is how it drifts.)

(`114` stores what a sweep member's container reported about its own
environment — both the hash and the raw manifest, with a check constraint
refusing half of one. A hash answers "did these differ" and nothing else; the
first time a sweep goes red the question is *which field*. `JSONB` so that
question is a query rather than a diff by hand. The columns are nullable
because a member that never reported is a different fact from one that reported
an empty environment, and the comparison above them treats missing as
**unknown, never as agreement** — a collector that errors and returns nothing
would otherwise make all N equal and the sweep would report a perfect pass.)

(`113` makes a sweep a record rather than a loop. Gate P7 asks N nodes from one
snapshot to be byte-identical; a route calling the launch path N times and
returning N job ids leaves that as an intention in the caller, unverifiable
afterwards, with partial failure invisible and nothing for a fingerprint
comparison to be compared across. `image_sweeps` pins the digest once —
`NOT NULL` with a `LIKE '%@sha256:%'` check, because a sweep from an unknown
digest cannot support the claim and must be refused rather than launched from
the mutable tag — and `image_sweep_members` records `host_id` per member so
"how many distinct hosts did this actually cover" is a query. Two constraints
carry reasoning: a member that is `launched` must have a `job_id`, or the
partial-failure count would be wrong in the direction that flatters it; and
`job_id`/`host_id` stay nullable because a member that never launched is
precisely the case the table exists to make visible.)

(`112` records a snapshot's manifest digest. Gate P7 asks a sweep of N nodes to
be *byte-identical*, and `_build_image_ref` returns a **mutable tag** — so N
containers launched from it were asked for the same name, not given the same
bytes, and the clause is unprovable in principle from a tag. The worker captures
`repo@sha256:…` with `docker inspect` immediately after the push that produced
it, which is the only moment anything knows the digest belongs to those bytes;
resolving the tag later answers "what does this point at now". Nullable with no
backfill or default: a snapshot that predates this, or whose push succeeded
while the inspect failed, genuinely does not know, and a sweep that cannot pin a
digest must refuse to claim byte-identity rather than fall back to the tag.)

(`111` records what a snapshot was built *from*. Gate P7 asks a snapshot to
record its lineage — "what it was built from, when, by which run" — and three of
those four were already on `user_images`: `created_at`, `source_job_id` and
`host_id`. The base image was not. A snapshot is `docker commit` over a running
container, so the image is a diff on top of whatever base the job launched with;
without it the row says which run produced the image but nothing about what is
underneath the commit, which is the half an audit needs when a CVE lands in a
base image. Nullable with no backfill: existing rows genuinely do not know, and
inferring the base from the job afterwards is the guess this column exists to
prevent.)

(`109` and `110` give the two crypto funding rails an idempotency key —
`crypto_deposits` and `ln_deposits` respectively. Gate P1 clause 2 requires a
replayed funding call to produce exactly one charge, and names *"the crypto
rails"* plural. Neither had a key nor deduplicated anything: a retried request
minted a **second Bitcoin address**, or a **second bolt11 with a second payment
hash**, for one intended deposit. Lightning is the sharper failure — two
addresses at least belong to one wallet and both credit if paid, whereas a
second invoice is a distinct payment request that settles nothing when the
first is paid. Both add `(customer_id, idempotency_key)` partial-unique
indexes: scoped per customer because a caller-chosen key is only meaningful
inside the account that chose it, and partial so the existing keyless corpus
does not collide with itself. The insert carries `ON CONFLICT DO NOTHING` so
the guarantee is held by the index rather than by the timing of a
read-then-insert.)

(`108` adds the reported SSH host-key fingerprint, and its table choice is a
**documented deviation from the plan's prose**. A2 says the value belongs to the
attempt/container — on production that column would be null for the whole fleet
(327 jobs, 0 with an active attempt). A2 also says it is cleared at
`_clear_job_output`, which is gated on `user_initiated`; automatic failover is
the primary way a job changes host and does *not* pass it, so a fingerprint
cleared there would survive onto the new host and verify against the wrong one —
the plan's named mechanism defeating the plan's stated reason. Instead the column
is nulled wherever `host_id` changes, in the same upsert statement, which covers
normal placement, the CRIU migration, and failover without any hook to remember.)

(`107` moves recurrence counting off the WORM table. `placement_decisions`
records every evaluation — the right write policy — but a caller polling a
preference writes the same decision repeatedly, and each row carries a
`candidates` snapshot that scales with the fleet. A `times_seen` column is
unimplementable there because WORM forbids UPDATE, and that constraint is
correct rather than an obstacle: frequency is operational telemetry with a
natural retention policy and no business being immutable. So one WORM row per
distinct decision, and the count here, in a plain prunable table. Keyed by month
so dedupe and partition retention share a boundary — without it, an identical
decision next March would collapse into a row timestamped today and the trail
would say March never happened.)

(`106` partitions `placement_decisions` by month. `105` claimed WORM "like `075`
and `072`" and took the trigger from both and the partitioning from neither —
but `072` is explicit that *partition drops are DDL and are unaffected* by the
trigger, which is the whole mechanism by which an append-only table stays
prunable. `075` needs none of it, being one row per signed checkpoint; `105` is
per request and copied the low-volume precedent, giving a table that grows
without bound and whose own trigger forbids the only statement that could
shrink it. A partitioned table's key must contain the partition key, so this is
a rebuild rather than an ALTER — done now because nothing writes to the table
yet, and it becomes a migration on undeletable data the moment something does.
It refuses to run if the table holds rows.)

(`105` adds the placement decision record Gate P5 clause 3 asks for.
Evidence is **copied, not referenced**:
storing a host id and re-reading its score later answers "what is this host's
reputation now", a different and useless question during an incident review, and
verification makes it concrete because it is revocable. **Refusals are recorded
too, and that is the more useful half** — a preference that refused was honoured
by the refusal, and a successes-only table could not answer "why did nothing
launch last Tuesday". WORM, like `075` and `072`: append-only enforced by a
comment is a convention, enforced by a trigger it is a property. Prices are
integer micros so the premium is recomputed from two exact integers rather than
stored as a rounded percentage nobody can check.)

(`104` adds per-stage execution state for P4 pipelines. The *approval* is one
`action_plans` row whose canonical args carry the graph, so Gate P4's "editing
a stage after approval invalidates it" needs no new mechanism — the existing
`canonical_args_hash` already voids an altered plan. This table is only what
happened to each stage. `max_attempts` is NOT NULL defaulting to 1 because an
unbounded retry inside an approved spend ceiling is a way to spend the whole
ceiling on a stage that cannot succeed.)

(`103` adds per-file promotion progress so a retry resumes instead of
restarting — §3.5: a promotion that restarts from zero after failing at 38 GB
will be retried by a human who then watches it fail again. `done` is
constrained to imply `sha256_verified`, because the resume path skips `done`
files and an unverified copy that gets skipped is worse than no copy: it looks
like a backup.)

(`102` adds `volume_promotions`, the row an artifact→volume copy is keyed on —
A0 of `docs/artifact-promotion-plan.md`. Unique on
`(tenant_id, job_id, idempotency_key)` because Gate P3 asks that a repeated call
produce "one volume, not two", which implies promotion may *create* the volume
and so the key must cover creation rather than only the copy. Nothing copies
yet.)

(`101` adds `gpu_allocations.owner_id`, nullable, backfilled from the job each
allocation was created for. It exists because
`POST /api/v2/marketplace/release/{allocation_id}` passed an allocation id to
`release_allocation(job_id)` and so released nothing while returning
`{"ok": true}`. Correcting that lookup alone would have made the route work
*and* made any holder of `marketplace:write` able to release another tenant's
allocation, since the table had no owner — the no-op was the only thing
preventing it. Rows whose job has since been deleted stay `NULL` and are
releasable by nobody, which is the safe direction for a value that authorizes
an action, and the reason the column is not `NOT NULL`.)

(`100` drops `provider_accounts.total_earned_cad` and `total_paid_out_cad` —
the last two columns in the schema whose name ends in `_cad`. They are
`NUMERIC`, not `DOUBLE PRECISION`, which is why the float-money sweep in
`095`–`097` did not reach them. Dropped rather than converted to micros: the
earnings figure the API serves is computed at read time from
`payout_splits.provider_share_micros`, so converting would have created two
new dead columns to mirror two old ones. `085` deliberately kept them pending
evidence about production; production holds one row with both values zero, so
the financial history it was protecting does not exist. **The schema now holds
no `_cad` column at all.**)

(`099` records which credential registered an SSH public key. It was written on
`feat/mcp-p0-scopes`, applied to a developer database, and then stranded when
that pull request closed — so `alembic current` reported `099` on a machine
whose repository head was `098`, a revision the tree could not explain. It is
in the chain now. `registered_by_client_id` and `registered_by_auth_type` are
nullable with no default because `NULL` is the truth for every row registered
interactively and for every row written before the columns existed.)

`099_ssh_key_client_binding.py` was head before it, and `098_unique_stripe_intent_id.py` before that.
(`079_settlement_meters_reprice.py` was head through the settlement reprice;
`080` added authoritative provider settlement; `081` the durable per-sink
privacy deletion workflow; `082` authoritative host admission and signed
compatibility sessions; `083` durable non-expiring agent API keys; `084`
brought `casl_consent` and `user_encryption_keys` into the chain instead of
being created at runtime by `privacy.py`; `085` dropped fifteen columns no
code reads; `086` finished the auto-top-up money cutover to integer micros
and rewrote the wallet projection trigger that referenced the retired float
columns; `087` removed the remaining float money columns and the four
projection triggers that maintained them, leaving integer micros as the single
representation; `088` and `089` brought `agent_api_keys` and `payout_splits`
into line with the data-architecture companion §4.4 — TIMESTAMPTZ times and a
non-null `tenant_id` with a tenant-leading index; `090` finished that pass over
the four privacy tables. `084` had lifted `casl_consent` and
`user_encryption_keys` out of runtime DDL with their float epoch columns
preserved verbatim, which only made the defect official — `084` now creates
them as TIMESTAMPTZ and `090` converts databases that ran the earlier version,
each conversion guarded on the column's actual type so a from-empty build and
an existing database converge. `090` also gives the two privacy deletion tables
a `tenant_id`; they had been treated as tenant-exempt on the grounds that a
deletion subject must stay unlinkable, which conflated tenant with identity.
The companion keeps the tenant and pseudonymises the identity — the tenant is
the workspace, not the person, and erasure still blanks `subject_email` and
`subject_user_id`.
`092`–`094` are the global-marketplace cutover. `092` drops the columns that
only existed to record or price a location: `gpu_pricing.sovereignty_premium`
(every row `0.0`), `usage_meters.is_canadian_compute`, and the four float CAD
invoice columns the closed AI Compute Access Fund fed, and renames the
`sovereign` pricing tier to `dedicated` — the ladder is `community` → `secure`
→ `dedicated`, each rung naming what the capacity *is*. `093` drops
`storage.artifacts.residency_region`, since storage routing is a durability and
cost decision. `098` makes `payment_intents.stripe_intent_id` unique, because the
Stripe confirmation handler resolves who to credit through that column with a
bare `fetchone()` — two rows sharing an id would make the credited customer and
amount a coin flip. Partial, so rows written before Stripe returns an id do not
all collide on the empty string. `097` drops the last 26 float CAD columns and the mirror triggers, after
verifying float and micros agreed on every row — the schema now holds no float
money at all. `096` drops `users.canada_only_routing`, the last per-user setting that
restricted placement by country. `095` mirrors the last 26 float CAD columns
into integer micros, holding the
pair in step with a trigger so an unconverted writer cannot leave micros stale;
`096` drops the floats once code reads micros. `094` renames
`legal_requests.jurisdiction` to `requesting_country`: that column records which authority demanded data, which
is worth keeping, but the old name kept it surfacing in searches for the
placement model these migrations removed.

`091` is the connector-adoption migration: `oauth_clients` gains the
provenance and containment columns a dynamically identified client needs
(`registration_source`, a `resource_audience` pin so a self-registered
client can never mint a general API token, and `registration_expires_at`
so an unused registration disappears instead of accumulating), the RFC 7591
metadata fields a registration response has to echo back, and the new
`oauth_consent_grants` table that makes a user's approval of a connector a
durable, revocable record rather than a transient UI moment.)
(`069_action_plans_mcp_policy_audit.py` was head through Track B B2.1; B3.1
added `070`, binding `serverless_workers` to their fenced attempt; B3.2 added
`071`, the per-endpoint spend ceiling; B4.1 added `072`, the partitioned
append-only `audit_events_v2` audit stream; B4.3 added `073`, the
`event_contracts` registry; B5 added `076`, binding serverless endpoint
creation to an action plan, `077`, preserving OAuth protected-resource
audience through refresh rotation, and `078`, preserving MCP trace identity
through the action-plan and scheduler pipeline; the production payments path
added `079`, the payout-split settlement queue, the `stripe_meter_event_outbox`
Billing Meters dual-write — claimed by the `billing` domain in
`control_plane/db_roles.py` — and the GPU catalog reprice.)

| Document says | Document intended | This repository actually has | Resolution |
|---|---|---|---|
| Blueprint §13.5 `058` | action plans, MCP policy, MCP audit, wallet holds | `058_scheduler_shadow_decisions` | Wallet holds landed as `063_wallet_holds`. Action plans / MCP policy / MCP audit → **Track B §B2.1**, at the live head. |
| Blueprint §13.6 `059` | partitioned `audit_events_v2` | `059_runtime_projection_triggers` | → **Track B §B4.1**, at the live head. |
| Blueprint §13.7 `060` | contract cleanup | `060_shared_state_to_pg` | Contract cleanup **must remain last** (rule 4) → **Track B §B16.2**, at whatever the head is then. |
| Companion §6.3 `061` | storage catalog | `061_residual_runtime_ddl`; catalog landed as `064_storage_catalog` | Already satisfied by `064`. Residuals → Track B §B9.2. |
| Companion §10.1 `062` | Lightning + Slurm consolidation | `062_usage_meters_attempt_id`; partial consolidation landed as `060_shared_state_to_pg` | `060` created the tables but **not to the companion's contract** → Track B §B9.3. |
| Companion §12.1 `063` | outbox projection delivery contracts | `063_wallet_holds` | → **Track B §B4.4**, at the live head. |
| Companion §12.7 `064` | deletion / export state | `064_storage_catalog` | → **Track B §B12.2**, at the live head. |
| Companion §7.3 `065` | retrieval pgvector | `065_host_agent_tokens` | → **Track B §B10.2**, at the live head. |
| Companion §7.6 `066` | semantic cache v2 | *(unused)* | → **Track B §B10.5**, immediately after B10.2. |

**Reading a `§13.5`-style reference in a design document does not tell you
the revision number to use.** It tells you the design content. Get the
number from `alembic heads`.

---

## 3. Known anomaly: revision `060`

`060_shared_state_to_pg.py` declares `revision = 'a0985327493e'`, an
Alembic-generated hash, instead of `"060"`. It was authored without
`--rev-id`. `061_residual_runtime_ddl.py` therefore has
`down_revision = 'a0985327493e'`.

**This is deliberately not corrected.** Rewriting the id of an already
applied revision is safe only if no database anywhere is stamped at
exactly `a0985327493e`; a database stopped there would fail
`alembic upgrade head` with "Can't locate revision identified by
'a0985327493e'" — an unmigratable production deploy traded for cosmetic
tidiness. Local databases were checked (dev `064`, docker-test `059`,
pytest `065` — none at the hash), but production is a separate runtime and
was not verifiable at the time of writing.

The ledger test accommodates this one file by id and enforces the numeric
rule for every migration from `066` onward. Do not add a second exception.

---

## 4. Authoring checklist

```bash
# 1. Read the real head.
uv run alembic heads

# 2. Create with an explicit, numeric revision id.
uv run alembic revision -m "short_description" --rev-id 066

# 3. Write the migration (expand-only; see rule 5).

# 4. Prove reversibility on a dev database.
uv run alembic upgrade head
uv run alembic downgrade -1
uv run alembic upgrade head

# 5. Prove from-empty still reaches head.
./scripts/bootstrap_pg_from_empty.sh

# 6. Run the gates.
./run-tests.sh tests/test_migration_ledger.py
./run-tests.sh tests/test_from_empty_bootstrap.py
./run-tests.sh tests/test_control_plane_schema.py
./run-tests.sh tests/test_db_service_roles.py   # if the migration adds a table
```

Then update, in the same commit: `EXPECTED_HEAD` in
`tests/test_migration_ledger.py` and `tests/test_from_empty_bootstrap.py`,
the declared range in `control_plane/schema_compat.py` if the minimum
compatible revision moves, the domain assignment in
`control_plane/db_roles.py` if a table was added, and the relevant Track B
item.

Migration 134 moves recorded lifecycle intent to a native column. Quiesce every
API/scheduler/maintenance lifecycle writer for this handoff; apply 134, deploy
all native intent writers, and reopen only after schema/runtime checks. Old
JSONB intent writers cannot run concurrently after authority moves. Downgrade
copies the latest native value (including consumed NULL) back before restoring
old readers. No projection authority trigger is reintroduced.

135 archives four unused placement projection columns and old payload intent
keys before removing them. Deploy the 134-compatible canonical preference
readers and writers that no longer name these columns first; only then apply
135. No job or financial history is deleted. Downgrade retains archive evidence
and restores projection values; lifecycle intent remains owned by the column.


136 archives and removes only the obsolete `reconcile_paused_stopped` schedule.
Deploy maintenance workers without that handler first. A live task claim or
archive mismatch refuses retirement. A database constraint prevents older
workers from registering it again. Downgrade restores the recorded row and
retains its archive; it does not execute the retired handler.


137 permits a succeeded `evict_host_workloads` action to retain a host resource
result without inventing a launch job ID. Every prior approval, consumption,
response and failure constraint remains required. Other action types still need
a job ID. No job, financial row, column or history is deleted. The unit locks
only `action_plans` with the migration lock budget. Up/down/up is qualified on
an isolated database with existing plan rows; downgrade explicitly refuses if
completed native host actions would violate the older constraint, preserving
their evidence. Apply 137 before serving the new runtime (floor 137). The frozen
7757bdc3 image remains the schema-134-compatible intermediate for 134–136.

139 moves Connect account and product mapping bootstrap into Alembic. It retains
all original fields, adds a tenant-leading index and the explicit
`system:stripe-connect` platform catalog scope, and creates missing tables on
fresh databases. This is shared platform administration, not an inferred
personal owner recovered from a contact email. Downgrade retains
these financial/provider mappings. API imports no longer attempt DDL, and the
runtime floor is 139. Apply this additive migration with the direct migrator
credential before replacing the schema-138-compatible runtime.

140 restores command creation timestamps only from exact retained start-command
authority. It removes the Lightning float projection trigger after verifying
canonical payment terms, and makes those exact fields required. Runtime API
startup no longer backfills JSONB identity or location. The runtime floor is 140. It also removes the always-null legacy command
result and unimplemented observation cursor columns, refusing either when it
contains evidence. Quiesce all lifecycle writers and replace every diagnostic
reader at this boundary. Do not roll back to a pre-140 runtime.


141 archives all six retired Lightning float/epoch values with per-record
SHA-256 verification before removing their columns. Typed payment terms and
ledger links remain untouched; the immutability guard covers all canonical
payment terms. Every Lightning reader derives legacy API numeric fields at its
boundary and every writer uses typed columns. Quiesce old API/billing/background
writers for this contract; the runtime floor is 141. Downgrade retains canonical
facts and archive evidence and needs a compatible runtime.
