# Sandboxed self-hosted Actions runner

This pool runs push-only checks and CodeQL on existing hardware, without
exposing production credentials to workflow code. It was built while hosted
Actions was billing-locked on the account (about 2026-07-21 to 2026-12-01). It
stays because it is a security design for a public repository, not a stand-in:
see "Switches" below for what runs hosted and what runs here.

**Read the threat model before enabling it.** It is safe only as a whole; each
piece assumes the others.

---

## The threat

`aabiro/xcelsior` is **public**, and the machine that would host a runner also
holds:

- `~/.ssh/xcelsior` — the production deploy key
- `.env` — 325 secret lines, including live Stripe credentials
- the worker agent, on the platform tailnet

A self-hosted runner in the naive configuration lets anyone who can trigger a
workflow run code with access to all of that. GitHub documents this warning for
public repositories, and it is not theoretical: workflow code is arbitrary code.

So the exposure is closed in two independent places.

## 1. Fork code cannot reach the runner

Every workflow that targets this runner (`runs-on: [self-hosted, sandboxed]`:
`gates-sandboxed.yml`, `wizard-sandboxed.yml`, `codeql.yml` and the `test` job
in `mcp.yml`) triggers on **`push` only**, besides manual dispatch and
CodeQL's weekly schedule, which nobody outside the repository can start. Pushing a branch to this
repository requires write access; a fork cannot do it. None has a
`pull_request` or `pull_request_target` trigger.

`run-runner.sh` **refuses to start** if a `pull_request` trigger appears in any
of them, and `tests/test_no_fork_pr_can_reach_the_self_hosted_runner.py` fails. The constraint is enforced, not remembered — which is the difference
between this and the twelve compromises in the internal
`~/xcelsior-internal-docs/api/docs/review/workaround-elimination-plan.md`.

**That closes the workflows as they are in this repository. It does not close a
workflow that a pull request brings along.** A pull request from a fork can add
a workflow file of its own that names `[self-hosted, sandboxed]`, and GitHub
takes a pull request's workflows from the pull request. What stops that is a
setting of the repository, not a file in it: Settings, Actions, General,
"Approval for running fork pull request workflows from contributors", set to
**Require approval for all external contributors**. Then no workflow from
outside runs before the owner has approved it. It has been set so since
2026-12-27. Read it back with:

```bash
gh api repos/aabiro/xcelsior/actions/permissions/fork-pr-contributor-approval
```

It must say `all_external_contributors`. Nothing checks this setting yet when
the runner starts. If it is ever set back, section 2 is the only layer left for
a pull request from outside.

## 2. The runner holds nothing worth stealing

| Property | Why |
|---|---|
| `--ephemeral` | one job per container, then the runner unregisters — nothing survives into the next job |
| no docker socket | a job cannot start a privileged container or reach the host daemon. Also why workflow `services:` do not work here |
| no mounts from the host | no `~/.ssh`, no `.env`, no project directory. The job clones the repo itself, like a hosted runner |
| `--read-only` + tmpfs | the writable surface is `/tmp` and the work directory, both wiped with the container |
| `--cap-drop ALL`, `no-new-privileges` | no capability escalation |
| unprivileged uid 10001 | not root, not in the docker group |
| `--memory 4g --cpus 4 --pids-limit 512` per executor | bound each job; the service runs two isolated executors, with at most 8 GiB of container memory in total |

`entrypoint.sh` refuses to start if it finds a docker socket or a credential file
inside the sandbox — the two mistakes that would quietly turn the container back
into the host.

## What it does *not* cover, and why that is stated everywhere

The runner has no database and no docker socket, so it runs only what needs
neither:

- Python: the pure-parse gates (migration ledger, runtime-DDL guard, env
  wiring, source tree, schema and migration-lock discipline, SQL-injection
  guard, workflow pinning and the rest listed in `gates-sandboxed.yml`).
- MCP server (`mcp.yml`, job `test`): typecheck, API contract check, tests,
  `npm audit`, build.
- Setup wizard (`wizard-sandboxed.yml`): build and tests.

The Node suites depend on one setting in the image: `npm_config_cache` points
at the writable `~/.cache` volume. npm's default, `~/.npm`, is on the read-only
root, and every `npm ci` failed with a bare `npm error enoent` until it moved.

**Not run here:** ruff, black and the pyright gate, the DB-backed suite, the
compose check, image builds and scans, the frontend's checks, `next build` and
the Playwright smoke tests, the desktop app's Rust build, and every live gate.
`gates-sandboxed.yml` writes that list into its job summary on every run,
because a partial gate that reads as a full one is the defect this whole review
sequence has been about.

All of those except the live gates run on hosted runners (`ci.yml`,
`frontend.yml`, `mcp.yml`, `desktop.yml`). Python lint and the frontend checks
ran here too while hosted Actions was locked; those copies were removed on
2026-12-01 so each check has one home. Hosted runners see pushes to main and
pull requests, so a branch pushed without a pull request gets only what runs
here.

`ci.yml`'s `test` job runs the whole suite against a synthetic Stripe catalog
("Hosted CI and the Stripe catalog", below); `./run-tests.sh` locally runs it
against the real export.

## Using it

```bash
# one job, then the container is gone
./api/scripts/ci-runner/run-runner.sh

# keep serving jobs
./api/scripts/ci-runner/run-runner.sh --loop

# two independent jobs, with separate workspaces and runner registrations
./api/scripts/ci-runner/run-runner.sh --loop --workers 2
```

The registration token is minted fresh from the API on each start, expires in an
hour, and is never written to disk. It is not a repository secret.

### Serving another repository

`XCELSIOR_CI_REPO` registers the runner for a different repository, with the same
sandbox. `aabiro/aabiro.github.io` deploys its GitHub Pages site this way:

```bash
XCELSIOR_CI_REPO=aabiro/aabiro.github.io ./api/scripts/ci-runner/run-runner.sh
```

The fork-trigger check follows the variable. For this repository it reads the
workflows on this checkout's HEAD; for any other it reads them from that
repository's default branch through the API, and refuses to start if it cannot.
The rule is the same either way: no workflow that targets
`[self-hosted, sandboxed]` may have a `pull_request` or `pull_request_target`
trigger.

### As a service, so it outlives the terminal that started it

`--loop` is a foreground loop, so a hand-started runner dies with its shell — and
a push then sits `queued` with nothing to serve it, which looks identical to a
broken workflow. `xcelsior-ci-runner.service` fixes that:

```bash
mkdir -p ~/.config/systemd/user
ln -sf "$PWD/api/scripts/ci-runner/xcelsior-ci-runner.service" ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now xcelsior-ci-runner
sudo loginctl enable-linger "$USER"   # survive logout and reboot

systemctl --user status xcelsior-ci-runner
journalctl --user -u xcelsior-ci-runner -f
```

A **user** unit, not a system one, and the reason is in the file: the token is
minted with `gh`, which reads this user's credentials. Running as root would mean
copying a GitHub token somewhere harder to revoke, to satisfy systemd rather than
to satisfy anything real.

`enable-linger` is not optional. Without it the unit stops when the user's last
session ends, which is the same failure the unit was written to prevent, arriving
later and less obviously.

The service starts two executors. Lint and static contracts have no dependency
between them, so they can run concurrently. Each job retains an anonymous
workspace/cache volume that is destroyed on exit; `actions/cache` restores only
uv package downloads keyed by OS, architecture, Python version and `uv.lock`.
Registration files, credentials and virtual environments are never cached.
Runner names are generated on the host so simultaneous PID-1 containers cannot
replace one another. Database, Docker and GPU tests remain separate from this
unprivileged runner pool.

## Switches

Every hosted job carries one kill switch, `vars.HOSTED_ACTIONS == 'enabled'`.
The repository variable is `enabled` (since 2026-12-01). If hosted runners stop
starting again, unset it: every hosted job then skips at once instead of failing
on every push.

A hosted job that reaches outside this repository needs a second switch of its
own. `tests/test_outward_jobs_need_their_own_switch.py` fails if one does not.
These are unset on purpose, because none of these jobs has ever completed a run
and each one is an owner decision:

| Variable | What it starts | Why it is unset |
|---|---|---|
| `PUBLISH_FROM_ACTIONS` | `publish.yml` on a `v*` tag: PyPI, the API and frontend images on GHCR, the Fern SDK on npm. `mcp-publish.yml` on an `mcp-v*` tag: `@xcelsior-gpu/mcp` on npm. The `release` job of `desktop-release.yml` (manual): a GitHub release, and the binaries copied to downloads.xcelsior.ca | PyPI trusted publishing and the `release` environment do not exist; the `NPM_TOKEN` secret dates from April; npm releases are published by hand with the owner's 2FA |
| `ORG_MIRROR_SYNC` | `sync-to-org.yml` on every push to main: a force-push of main into the public `xcelsior-gpu/xcelsior` | the mirror is an empty repository; the job never succeeded |
| `PROD_CONFORMANCE_PROBE` | `mcp-conformance.yml`, daily: the GX0 probe of mcp.xcelsior.ca, which registers OAuth clients on production | it writes to production every day |

`release.py tag platform` pushes a `v*` tag and `release.py tag mcp` an
`mcp-v*` tag. With `PUBLISH_FROM_ACTIONS` set, either push publishes.

One outward switch is set, because the owner asked for what it starts:

| Variable | What it starts | Since |
|---|---|---|
| `SYNTHETIC_MONITOR` | `synthetic.yml` every ten minutes: the synthetic monitor signs in to production as the test account, creates and revokes a launch plan, and sends Telegram alerts (`api/synthetic/README.md`) | `enabled` since 2026-12-06 |

`live-gates.yml` and `desktop-release.yml`'s build job are manual
(`workflow_dispatch`) and stay behind the kill switch only: the first tests
staging and refuses to run without its secrets, the second builds and uploads
workflow artifacts.

## Hosted CI and the Stripe catalog

Two things stopped hosted CI the first time it ran (2026-12-01). The owner
decided both the same day.

**The Stripe catalog.** `billing/stripe_catalog.json` is a gitignored export of
live Stripe configuration, scrubbed from history on 2026-11-11 and kept out by
`tests/test_internal_documents_are_not_tracked.py`. A checkout does not have
it. When hosted CI first ran it was also the suite's price oracle; since
Stripe stopped holding compute rates (decision D3 of the definitive billing
rules, migration 214) it holds only the wallet and platform service Products and
the usage meters, which invoice lines and their tests read.

Of the three ways considered (a synthetic catalog; the real export encrypted in
the repository; the real export fetched from a private place), the owner chose
the synthetic one. `api/scripts/make_synthetic_stripe_catalog.py` writes
`tests/fixtures/stripe_catalog.synthetic.json`: the real export's shape, with
`prod_synthetic_…`/`mtr_synthetic_…` ids and test mode throughout. It never
reads the export or contacts Stripe. `ci.yml`'s `test` job and `mcp.yml`'s
`real-stack` job set `XCELSIOR_STRIPE_CATALOG` to it, which
`stripe_catalog.load_manifest` reads in place of the export. Local runs leave
it unset and keep the real export.

`tests/test_the_synthetic_stripe_catalog_carries_every_key_the_code_reads.py`
keeps the two catalogs together: the readers may read only the keys the
generator's `REQUIRED_KEY_PATHS` declares, the synthetic catalog must carry all
of them, and where the real export is present it must carry them too and the
synthetic catalog must carry every key path it has (an export with the compute
sections Stripe no longer holds draws a warning to export again).

**The rates.** Every launch is quoted from the live price book, so the session
fixture in `tests/conftest.py` publishes one before any test runs, at the rates
in `tests/_rate_card.py`: invented from VRAM, plainly so, and the same locally
and in CI. Tests read expected rates from there or from the live book. The
`mcp.yml` real stack publishes the same book after its bootstrap
(`api/scripts/mcp_e2e_fixture.py publish-test-book`). `control-plane` does not
price anything, so it opts out explicitly (`XCELSIOR_TEST_SKIP_PRICE_BOOK=1`).

**Migration reversibility.** `control-plane`'s last step used to downgrade head
to 053 and back. Two later migrations deliberately keep their tables on
downgrade, and the foreign keys those tables hold stop earlier downgrades:
142's `host_observation_sessions` blocks 057 dropping `host_observations`, and
133's `preemption_plan_victims` blocks the drop of `placement_leases`. The owner
narrowed the gate to what its comment promised: on a fresh database of its own,
upgrade to 059, downgrade to 053, upgrade to 059 again. 133 and 142 are
unchanged, so a full-chain downgrade from head still stops at them.

## When to throw this away

The self-hosted pool can remain in use independently of hosted Actions. Hosted
executors are an optional later addition for generic matrices; no vendor switch
is required to restore these checks.

## Verified recovery on 2026-11-15

The user service was not installed. Its existing definition is now linked,
enabled and running with lingering already enabled. Two executors registered
with distinct bounded names and accepted real queued jobs. The old runner
version, 2.336.0, was rejected by GitHub; the image now pins 2.338.2, verified
against the official runner release. Restart the service to apply later image
updates, after checking that its executors are idle.

CodeQL's JavaScript extractor requires Node on PATH; its workflow now provisions
Node 22 explicitly. Its matrix is limited to one concurrent job so static checks
retain an executor. Dependency downloads are saved after a successful uv sync,
so a later test failure does not force another cold install.

Before each new registration the supervisor checks the official runner release
using a one-hour API cache, compares the image's version label, and rebuilds when
needed. An image-update lock prevents duplicate work by the two executors. The
version build argument follows the stable dependency layers, so an update reuses
apt/uv layers. A listener rejected for age therefore refreshes on its next
registration instead of remaining offline until someone edits a pin.

The first real static run exposed a separate application-data dependency:
`host_metadata` imports the ignored `billing/stripe_catalog.json` at collection
time, and the authorization tests fail with `KeyError: service_tier_catalog` in
a clean checkout. This remains a failing gate. Restoring a runner is not proof
that those tests, or the full database suite, pass remotely.

Base-image digests are pinned in the API, frontend and runner Dockerfiles.
Refresh those pins deliberately when taking upstream updates. The API installs
locked dependencies before copying application sources, preserving that layer
on source-only edits. Cold/warm end-to-end deployment speed is not yet measured.
