"""Shared pytest configuration for Xcelsior test suite.

Ensures the project root is on sys.path so test files can import
source modules (api, scheduler, billing, etc.) directly.

Loads .env.test so tests always use the test database and config.
"""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Add project root and package subdirectories to sys.path so `import scheduler`, `from api import app`, etc. work
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_PACKAGE_DIRS = [
    os.path.join(PROJECT_ROOT, pkg)
    for pkg in ("archive", "billing", "workers", "auth", "hosts", "privacy", "api", "core")
]
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
for _pkg_dir in reversed(_PACKAGE_DIRS):
    if _pkg_dir in sys.path:
        sys.path.remove(_pkg_dir)
    sys.path.insert(0, _pkg_dir)

_existing_pypath = os.environ.get("PYTHONPATH", "")
_pypath_entries = _PACKAGE_DIRS + [PROJECT_ROOT] + ([_existing_pypath] if _existing_pypath else [])
os.environ["PYTHONPATH"] = os.pathsep.join(_pypath_entries)

# Load test environment BEFORE any module imports touch os.environ
from dotenv import load_dotenv

# Tests run on `.env.test` alone. `db.py` and `worker_agent.py` call
# `load_dotenv()` at import, which pulled in the developer's own `.env` to fill
# whatever `.env.test` left unset: a test of canary placement passed on the
# machine whose `.env` listed it as the only canary host and failed everywhere
# else, and that file now carries live storage credentials.
os.environ["XCELSIOR_SKIP_DOTENV"] = "1"

_env_test = os.path.join(PROJECT_ROOT, ".env.test")
# Never override env vars already set (GitHub Actions sets sqlite backend, etc.).
# No fallback to `.env` when `.env.test` is absent (a fresh clone or a worktree):
# that file is the developer's real configuration, so the suite inherited live
# SMTP/storage credentials and production posture (agent ingress `deny` turned
# four hosts tests into 410s, and signups sent real admin emails). Without
# `.env.test`, stop with instructions rather than run on the wrong configuration
# (code defaults alone have no test database, so the suite would hang). CI
# provides its whole environment and needs no file.
if os.path.exists(_env_test):
    load_dotenv(_env_test, override=False)
elif not os.environ.get("CI"):
    import pytest

    pytest.exit(
        f"tests run on {_env_test} only, and it is missing (a fresh clone or a git "
        "worktree: copy it from your main checkout). Your .env is never loaded: it "
        "holds live credentials.",
        returncode=4,
    )

# CI job env must win over .env.test (workflow sets postgres + limits).
if os.environ.get("CI"):
    os.environ["XCELSIOR_DB_BACKEND"] = "postgres"
    os.environ["XCELSIOR_BG_TASKS"] = "false"

# A pytest-xdist worker runs on a database of its own, copied from the migrated
# template, so workers never see each other's rows. Before anything reads a DSN.
from tests._parallel_db import use_worker_database

use_worker_database()

# .env.test is gitignored — GitHub Actions has no local secrets file. These defaults
# must be set before any test module imports api (e.g. test_auto_launch), otherwise
# cookies use secure+production domain (BASE_URL defaults to https://xcelsior.ca) and
# TestClient never sends session cookies; Stripe/OAuth/feature flags stay off.
# Always override local .env production flags before any test module imports api.
_TEST_ENV_FORCE = {
    "XCELSIOR_ENV": "test",
    "XCELSIOR_NFS_REQUIRED": "false",
    # Parity with CI: api's lifespan background threads (scheduler tick,
    # failover monitor, reconcilers) must not run inside the test process
    # — a live process_queue loop assigns leftover queued jobs onto test
    # fixture hosts mid-test, corrupting capacity assertions.
    "XCELSIOR_BG_TASKS": "false",
    # https BASE_URL from .env makes session cookies secure+domain-scoped; TestClient won't store them.
    "XCELSIOR_BASE_URL": "http://localhost:9501",
    "XCELSIOR_SCHEDULER_URL": "http://localhost:9501",
    # The test process is one in-process app, never a Gunicorn fleet. A local
    # .env.test carrying the test stack's GUNICORN_WORKERS=2 made
    # /metrics/prometheus demand start_api.sh's multiprocess setup and return
    # 503 — locally only, since CI has no .env.test. Tests that exercise
    # multi-worker behaviour set GUNICORN_WORKERS themselves.
    "GUNICORN_WORKERS": "1",
}
for _key, _val in _TEST_ENV_FORCE.items():
    os.environ[_key] = _val

_TEST_ENV_DEFAULTS = {
    "XCELSIOR_BASE_URL": "http://localhost:9501",
    "XCELSIOR_SCHEDULER_URL": "http://localhost:9501",
    "XCELSIOR_API_TOKEN": "test-token-not-for-production",
    "FEATURE_AI_ASSISTANT": "true",
    "GOOGLE_CLIENT_ID": "test-google-client-id",
    "GOOGLE_CLIENT_SECRET": "test-google-client-secret",
    "GITHUB_CLIENT_ID": "test-github-client-id",
    "GITHUB_CLIENT_SECRET": "test-github-client-secret",
    "HUGGINGFACE_CLIENT_ID": "test-hf-client-id",
    "HUGGINGFACE_CLIENT_SECRET": "test-hf-client-secret",
    "FACEBOOK_CLIENT_ID": "test-facebook-client-id",
    "FACEBOOK_CLIENT_SECRET": "test-facebook-client-secret",
    # Enables STRIPE_ENABLED; retrieve/detach map Stripe errors to 404 in tests.
    "XCELSIOR_STRIPE_SECRET_KEY": "sk_test_ci_placeholder_not_for_production",
    "XCELSIOR_MAX_TOTAL_STORAGE_GB": "100",
    "XCELSIOR_MAX_VOLUME_GB": "2000",
    "XCELSIOR_SERVERLESS_ENABLED": "true",
    # Production runs the native scheduler active. The code default is
    # `paused`, so a run without `.env.test` (CI, a fresh clone) never placed
    # anything and every test that submits and expects an assignment failed.
    "XCELSIOR_SCHEDULER_MODE": "active",
}
for _key, _val in _TEST_ENV_DEFAULTS.items():
    os.environ.setdefault(_key, _val)

# Tests that open their own connection (alembic engines, restricted-role logins)
# read XCELSIOR_TEST_POSTGRES_DSN, which only `.env.test` set. It is the same
# database the suite already uses.
if os.environ.get("XCELSIOR_POSTGRES_DSN"):
    os.environ.setdefault("XCELSIOR_TEST_POSTGRES_DSN", os.environ["XCELSIOR_POSTGRES_DSN"])

# Scheduler/serverless integration tests must never append generated host scores
# to a tracked repository fixture.
_TEST_STATE_DIR = tempfile.mkdtemp(prefix="xcelsior_pytest_state_")
# Each run, and each xdist worker, removes its own directory when it exits.
atexit.register(shutil.rmtree, _TEST_STATE_DIR, ignore_errors=True)
os.environ["XCELSIOR_COMPUTE_SCORES_FILE"] = os.path.join(_TEST_STATE_DIR, "compute_scores.json")
# Nor write uploaded artifacts into the source tree: unset, the local backend
# stores them beside core/artifacts.py.
os.environ["XCELSIOR_STORAGE_LOCAL_DIR"] = os.path.join(_TEST_STATE_DIR, "artifacts")
# Nor read or write the EAGLE-3 validation store under XCELSIOR_DATA_DIR
# (default /var/lib/xcelsior). A machine that runs a real Xcelsior service has
# that directory, owned by the service: unreadable, every serverless endpoint
# creation in the suite was a 500; writable, the suite would record test
# samples into the real store, where they would decide whether speculative
# decoding is turned on.
os.environ["XCELSIOR_EAGLE3_VALIDATION_PATH"] = os.path.join(
    _TEST_STATE_DIR, "eagle3_validation.json"
)

# Tests must not depend on a local Redis service for OAuth/device auth cache.
os.environ["XCELSIOR_AUTH_CACHE_BACKEND"] = "memory"

# Empty string from CI env blocks setdefault — treat as unset for optional secrets.
if not (os.environ.get("XCELSIOR_STRIPE_SECRET_KEY") or "").strip():
    os.environ["XCELSIOR_STRIPE_SECRET_KEY"] = _TEST_ENV_DEFAULTS["XCELSIOR_STRIPE_SECRET_KEY"]

# B1 — agent auth bypass is now an explicit opt-in (see routes/agent.py).
os.environ.setdefault("XCELSIOR_ALLOW_UNAUTH_AGENT", "1")
# Avoid api lifespan background threads during TestClient runs (reduces CI deadlocks/timeouts).
os.environ.setdefault("XCELSIOR_BG_TASKS", "false")

# Exclude live E2E test scripts from pytest collection
collect_ignore = ["test_e2e_live.py"]

# Baseline DB backend intended for this run (env already loaded above). Legacy
# modules must not be able to flip it for everyone at import time.
_INTENDED_DB_BACKEND = os.environ.get("XCELSIOR_DB_BACKEND")

# The platform token this run intends. Several legacy modules assign
# XCELSIOR_API_TOKEN="" at import; whichever module imported `scheduler` first
# then froze that value into `API_TOKEN`, while other tests sent the default.
# Every test sees the one intended token instead (a test that needs another
# monkeypatches it, which wins).
_INTENDED_API_TOKEN = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"


import pytest

#: The controller's `--dist`, as its workers receive it (`pytest_configure_node`).
_DIST_KEY = "xcelsior_dist"


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    """`-n N` without `--dist` distributes by file and xdist group (below).

    xdist's own default (`load`) ignores `xdist_group`, so the role tests that
    must share one worker would run beside each other. An explicit `--dist`
    is left as given.

    A worker rebuilds its options from the command line, not from the
    controller's, so the controller hands its choice to each worker
    (`pytest_configure_node`) and the worker takes it here. Without it the
    workers do not tag grouped tests, and the scheduler scatters every group.
    """
    workerinput = getattr(config, "workerinput", None)
    if workerinput is not None:
        if workerinput.get(_DIST_KEY) == "loadgroup":
            config.option.loadgroup = True
        return
    if getattr(config.option, "numprocesses", None) and config.option.dist == "no":
        config.option.dist = "loadgroup"


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    node.workerinput[_DIST_KEY] = node.config.getvalue("dist")


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """Hand each test file, and each xdist group, to one worker whole.

    xdist's `loadgroup` keeps a group together but splits a file test by test,
    so a module's tests ran on several workers: its module fixtures were built
    once on each, and a test that reads what an earlier one in its file left
    ran without it. Files go whole, as in a serial run, those with the most
    tests first.
    """
    if config.getvalue("dist") != "loadgroup":
        return None
    from xdist.scheduler import LoadGroupScheduling

    class FileAndGroupScheduling(LoadGroupScheduling):
        def _split_scope(self, nodeid: str) -> str:
            scope = super()._split_scope(nodeid)
            return scope if scope != nodeid else nodeid.split("::", 1)[0]

    return FileAndGroupScheduling(config, log)


def pytest_addoption(parser):
    parser.addoption(
        "--shard",
        metavar="K/N",
        default=None,
        help="run the K-th of N shards of whole test files, balanced by recorded "
        "time (hosted CI's matrix; tests/_shards.py)",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep only this shard's files under `--shard K/N`.

    Last, after xdist has tagged each grouped test with its group, so a worker
    can refuse to run a group it would scatter.
    """
    workerinput = getattr(config, "workerinput", None)
    if workerinput is not None and workerinput.get(_DIST_KEY) == "loadgroup":
        untagged = [
            item.nodeid
            for item in items
            if item.get_closest_marker("xdist_group") and "@" not in item.nodeid
        ]
        if untagged:
            raise pytest.UsageError(
                f"{len(untagged)} grouped tests reached the scheduler without their "
                f"xdist group (first: {untagged[0]}), so the group would be split "
                "across workers"
            )
    spec = config.getoption("--shard")
    if not spec:
        return
    from tests import _shards

    try:
        k, n = _shards.parse(spec)
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from None
    files = [item.nodeid.split("::", 1)[0] for item in items]
    placed = _shards.assign(files, n, _shards.load_weights())
    keep, drop = [], []
    for item, f in zip(items, files):
        (keep if placed[f] == k else drop).append(item)
    config.hook.pytest_deselected(items=drop)
    items[:] = keep


def pytest_collection_finish(session):
    """Re-assert the canonical test env after ALL test modules have imported.

    Collection imports every test module in one process; legacy modules write
    to os.environ at import time (e.g. a stray ``XCELSIOR_ENV = "dev"``).
    The per-test ``_pin_test_auth_env`` monkeypatch undoes itself on teardown,
    so *module/session-scoped fixtures* — which run between tests, outside the
    per-test pins — would otherwise execute under whichever module's
    import-time env won collection. That poisoned logins minted by
    module-scoped fixtures and broke ~150 unrelated tests in full-suite runs.
    """
    for _key, _val in _TEST_ENV_FORCE.items():
        os.environ[_key] = _val
    os.environ["XCELSIOR_AUTH_CACHE_BACKEND"] = "memory"
    os.environ["XCELSIOR_API_TOKEN"] = _INTENDED_API_TOKEN
    for module_name in ("scheduler", "routes._deps", "api"):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "API_TOKEN"):
            module.API_TOKEN = _INTENDED_API_TOKEN
    if _INTENDED_DB_BACKEND:
        os.environ["XCELSIOR_DB_BACKEND"] = _INTENDED_DB_BACKEND


#: Every runtime namespace that holds a rolling rate-limit or lease window.
#: These live in the `state` table, so unlike the per-process dicts a test
#: fixture clears they are *durable* — they outlive the pytest process and leak
#: into the next run.
_SHARED_RUNTIME_NAMESPACES = (
    "runtime.auth_rate_limit",
    "runtime.billing_payment_rate_limit",
    "runtime.chat_rate_limit",
    "runtime.ai_rate_limit",
    "runtime.snapshot_rate_limit",
    "runtime.ws_connect_rate_limit",
    "runtime.ws_tickets",
    "runtime.terminal_session_slots",
    "runtime.network_diagnostic_rate_limit",
)


@pytest.fixture(autouse=True)
def _reset_shared_runtime_limits():
    """Clear shared rate-limit state around every test.

    The limiters count in shared state and keep their per-process dict only as
    a fallback, so a fixture that clears the dict resets the half that was not
    being used. Ten-odd test files do exactly that, and they were written when
    the dict *was* the whole story.

    The leak is worse than it looks because the state is durable. Windows that
    prune on read hid it: the WS connect and terminal namespaces roll over in
    60 and 120 seconds, so a suite that takes longer than that never noticed.
    The snapshot limiter's window is an hour, and it failed on the first call
    of the following run — which is how this was found.

    Runs before *and* after, so a suite left dirty by an earlier run still
    starts clean.
    """
    _clear_shared_runtime_limits()
    yield
    _clear_shared_runtime_limits()


@pytest.fixture(autouse=True)
def _reset_public_status_cache():
    """`/api/status` serves anonymous callers a 15-second cached answer.

    That is the intended production trade — public paths skip the rate limiter,
    so the probe must not run per request — but across tests it means one test
    that breaks the auth cache and asks for status leaves "down" for the next
    test to read. Found exactly that way: the healthy-cache assertion failed only
    when it ran straight after the broken-cache one.
    """
    import routes.health as health

    health._public_status_cache.update(at=0.0, payload=None)
    yield
    health._public_status_cache.update(at=0.0, payload=None)


def _clear_shared_runtime_limits() -> None:
    """Blank every namespace in one transaction.

    Resetting each namespace separately would require two transactions per
    namespace per test. Batch the resets to avoid that overhead.

    Skipped outright when there is no database: `get_engine()` would spend
    about two and a half minutes retrying, before *and* after every test, and
    the sandboxed runner has no database by design.
    """
    from tests._db_helpers import postgres_is_reachable

    if not postgres_is_reachable():
        return

    from db import DatabaseOps, get_engine

    empty = {"buckets": {}, "sessions": {}, "updated_at": 0.0}
    try:
        engine = get_engine()
        with engine.transaction() as (conn, backend):
            for namespace in _SHARED_RUNTIME_NAMESPACES:
                DatabaseOps.upsert_state(conn, namespace, empty, backend=backend)
    except Exception:
        # A test that never touches shared state should not fail because the
        # database is not up for it. The limiters degrade the same way.
        pass


@pytest.fixture(autouse=True)
def _pin_test_auth_env(monkeypatch):
    """Keep auth flags consistent when tests temporarily rewrite os.environ."""
    import routes._deps as deps
    import routes.auth as auth_mod
    import oauth_service as oauth_mod

    monkeypatch.setenv("XCELSIOR_ENV", "test")
    monkeypatch.setenv("XCELSIOR_NFS_REQUIRED", "false")
    monkeypatch.setenv("XCELSIOR_AUTH_CACHE_BACKEND", "memory")
    monkeypatch.setenv("XCELSIOR_BG_TASKS", "false")
    monkeypatch.setattr(deps, "XCELSIOR_ENV", "test")
    monkeypatch.setattr(auth_mod, "XCELSIOR_ENV", "test")
    monkeypatch.setattr(oauth_mod, "AUTH_CACHE_BACKEND", "memory")
    monkeypatch.setattr(deps, "AUTH_REQUIRED", False)

    # The auth rate limiter is 10 requests per 5 minutes **per client IP**, and
    # every test shares one TestClient IP. A full run performs far more than ten
    # registers and logins in five minutes, so past that point `/auth/register`
    # and `/auth/login` answer 429 and every fixture doing `reg["user"]` or
    # `login.json()["access_token"]` raises KeyError — nowhere near the code
    # under test, and only in a *full* run, never in isolation.
    #
    # `tests/test_api.py` already set `XCELSIOR_AUTH_RATE_LIMIT_REQUESTS=5000`
    # at import for this reason, and it could not be relied on:
    # `routes/_deps.py` reads that variable **at import time**, so the override
    # worked only when test_api.py happened to be imported before `routes._deps`
    # — a property of collection order, not of configuration. That is why the
    # failures moved around: `test_unlist_rig` answering 404, a billing accrual
    # off by a round number, `KeyError: 'user'`, `KeyError: 'access_token'`.
    #
    # Patched on the module attribute instead, which is what the limiter
    # actually reads at call time, so it holds regardless of import order. The
    # limiter itself is untouched in production; a test that wants to exercise
    # it can monkeypatch this back down, as `auth_enforced` does for
    # AUTH_REQUIRED in test_compliance_surfaces_require_auth.py.
    monkeypatch.setattr(deps, "_AUTH_RATE_LIMIT_REQUESTS", 100_000)

    monkeypatch.setenv("XCELSIOR_API_TOKEN", _INTENDED_API_TOKEN)
    for module_name in ("scheduler", "routes._deps", "api"):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "API_TOKEN"):
            monkeypatch.setattr(module, "API_TOKEN", _INTENDED_API_TOKEN)

    # test_bitcoin.py sets sqlite at import; CI must stay on migrated Postgres.
    if os.environ.get("CI"):
        monkeypatch.setenv("XCELSIOR_DB_BACKEND", "postgres")


#: Serverless tables keyed by endpoint id with no foreign key to cascade from.
_SERVERLESS_ENDPOINT_KEYED_TABLES = (
    "serverless_api_keys",
    "serverless_batches",
    "serverless_cache_savings",
    "serverless_prefix_affinity",
    "serverless_semantic_cache",
    "serverless_token_ledger",
)


def _purge_serverless_rows(endpoint_ids: list[str], worker_ids: list[str]) -> None:
    """Hard-delete these endpoints and workers and everything keyed by them.

    Stream events and attempt credentials go by cascade, with the serverless
    jobs and workers they belong to.
    """
    import psycopg

    dsn = os.environ.get("XCELSIOR_TEST_POSTGRES_DSN") or os.environ.get("XCELSIOR_POSTGRES_DSN")
    if not dsn:
        return
    with psycopg.connect(dsn) as conn:  # one transaction, committed on a clean exit
        conn.execute(
            "DELETE FROM serverless_jobs WHERE endpoint_id = ANY(%s) OR worker_id = ANY(%s)",
            (endpoint_ids, worker_ids),
        )
        for table in _SERVERLESS_ENDPOINT_KEYED_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE endpoint_id = ANY(%s)", (endpoint_ids,))
        conn.execute(
            "DELETE FROM serverless_prefix_affinity WHERE worker_id = ANY(%s)", (worker_ids,)
        )
        conn.execute(
            "DELETE FROM serverless_workers WHERE worker_id = ANY(%s) OR endpoint_id = ANY(%s)",
            (worker_ids, endpoint_ids),
        )
        conn.execute(
            "DELETE FROM serverless_endpoints WHERE endpoint_id = ANY(%s)", (endpoint_ids,)
        )


@pytest.fixture(scope="module", autouse=True)
def _purge_serverless_rows_the_module_created():
    """Delete, after each module, the serverless rows its tests created.

    The API's endpoint delete is a soft delete (status `deleted`): the
    endpoint, its workers and their jobs all stay. Tests that cleaned up through
    it left every row behind. By 2026-11-17, `xcelsior_pytest` held 39,710
    endpoints and 6.9k workers still booting, ready or idle. The serverless
    billing sweep reads every live worker, took about 30 s, and outlasted the
    10 s waits in test_billing_service_isolation.py.

    Every endpoint and worker is created through `ServerlessRepo.create_endpoint`
    or `create_worker`, so both are wrapped to record the ids this process
    made. Only those ids are deleted, so another session's run against the same
    database keeps its rows. An idempotent replay returns an existing endpoint,
    so it is not recorded. The scope is the module, because module-scoped
    fixtures share one endpoint across a module's tests. This fixture is set up
    before them and torn down after them.
    """
    from serverless.repo import ServerlessRepo

    endpoint_ids: list[str] = []
    worker_ids: list[str] = []
    create_endpoint = ServerlessRepo.create_endpoint
    create_worker = ServerlessRepo.create_worker

    def recording_create_endpoint(self, *args, **kwargs):
        row = create_endpoint(self, *args, **kwargs)
        if row and not row.get("_idempotent_replay"):
            endpoint_ids.append(row["endpoint_id"])
        return row

    def recording_create_worker(self, *args, **kwargs):
        row = create_worker(self, *args, **kwargs)
        if row:
            worker_ids.append(row["worker_id"])
        return row

    mp = pytest.MonkeyPatch()
    mp.setattr(ServerlessRepo, "create_endpoint", recording_create_endpoint)
    mp.setattr(ServerlessRepo, "create_worker", recording_create_worker)
    try:
        yield
    finally:
        mp.undo()
        if endpoint_ids or worker_ids:
            _purge_serverless_rows(endpoint_ids, worker_ids)


@pytest.fixture
def fake_vllm_port(monkeypatch):
    """Official test upstream seam — sets XCELSIOR_TEST_FAKE_VLLM_PORT for proxy routes."""
    from tests.fixtures.fake_vllm_upstream import start_fake_vllm

    server, port, thread = start_fake_vllm()
    monkeypatch.setenv("XCELSIOR_TEST_FAKE_VLLM_PORT", str(port))
    yield port
    monkeypatch.delenv("XCELSIOR_TEST_FAKE_VLLM_PORT", raising=False)
    server.shutdown()
    thread.join(timeout=2)


@pytest.fixture
def anchor_repos():
    """The developer's own anchor project checkouts, or a skip where they are absent.

    The anchor workloads import code from sibling repositories (pixelenhance-labs,
    phantom-trades-mvp, ara-code) under the project roots or over SSH to the Mac.
    A fresh clone or CI has none of them, which is a missing input rather than a
    regression; where they exist the tests are exactly as strict as before.

    The payload builders put those repos at the front of ``sys.path``. Left
    there, ara-code's own ``verification.py`` shadowed ``hosts/verification.py``
    in every process spawned later in the run (the scheduler concurrency
    replicas failed to import ``verification_freshness``), so the path is put
    back after each test.
    """
    import sys

    from serverless.anchor_workloads import discover_anchor_repos

    discovered = discover_anchor_repos(include_remote=True)
    if len(discovered) < 3:
        pytest.skip(
            f"anchor repos not present here ({len(discovered)} found); set "
            "XCELSIOR_PROJECTS_ROOTS or XCELSIOR_MAC_HOST to run them"
        )
    saved = list(sys.path)
    yield discovered
    sys.path[:] = saved


@pytest.fixture
def mac_reachable_api(fake_vllm_port):
    """Expose FastAPI on Tailscale/LAN so Mac SSH can POST real inference requests."""
    import socket
    import threading
    import time
    import urllib.error
    import urllib.request

    import uvicorn

    from api import app

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("0.0.0.0", 0))
    port = sock.getsockname()[1]
    sock.close()
    api_host = os.environ.get("XCELSIOR_MAC_INFERENCE_API_HOST", "").strip()
    if not api_host:
        pytest.skip("set XCELSIOR_MAC_INFERENCE_API_HOST to this machine's mesh address")
    os.environ["XCELSIOR_BG_TASKS"] = "false"
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(80):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/openapi.json", timeout=0.5)
            break
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.1)
    yield f"http://{api_host}:{port}"
    server.should_exit = True
    thread.join(timeout=8)


@pytest.fixture(autouse=True)
def _clear_module_test_client_cookies():
    """Prevent session cookies from one test bleeding into the next (shared TestClient)."""
    import sys

    yield
    for name, mod in list(sys.modules.items()):
        if not (name == "__main__" or name.startswith("tests") or name.startswith("xcelsior")):
            continue
        try:
            client = getattr(mod, "client", None)
            if client is not None and hasattr(client, "cookies"):
                client.cookies.clear()
        except Exception:
            pass


@pytest.fixture(autouse=True)
def _registry_config_in_tmp(tmp_path, monkeypatch):
    """Keep the worker's docker config out of the developer's real state dir.

    Only when worker_agent is already imported: importing it here would change
    which tests see a fresh module.
    """
    import sys as _sys

    agent = _sys.modules.get("worker_agent")
    if agent is not None and hasattr(agent, "_registry_config_dir_cached"):
        monkeypatch.setattr(agent, "_WORKER_STATE_DIR", str(tmp_path / "worker-state"))
        monkeypatch.setattr(agent, "_registry_config_dir_cached", None)
    yield


@pytest.fixture(scope="session", autouse=True)
def test_host_owner_account():
    """The account test hosts are registered for (``tests._db_helpers.HOST_OWNER``).

    A new host row without an owner is refused (migration 185). Skipped when
    there is no database, like the other DB fixtures.
    """
    from tests._db_helpers import ensure_host_owner, postgres_is_reachable

    if (os.environ.get("XCELSIOR_DB_BACKEND") or "").lower() not in ("postgres", "dual"):
        return
    if not postgres_is_reachable():
        return
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        ensure_host_owner(conn)


@pytest.fixture(scope="session", autouse=True)
def live_price_book():
    """Publish a live price book that prices every GPU the rate card lists.

    Every customer launch is quoted its GPU type's rate in the live book, so a
    database without one refuses them all. The book is published through the
    price book's own admin calls and publish (``tests._db_helpers.
    publish_test_rates``), each GPU type pinned at its rate on the rate card;
    tests never derive a price from a multiplier or write book rows. Skipped
    when there is no database, like the other DB fixtures.

    The rate card is the Standard on-demand rows of billing/stripe_catalog.json,
    the gitignored live export, or of the file $XCELSIOR_STRIPE_CATALOG names:
    hosted CI, which has no export, points it at
    tests/fixtures/stripe_catalog.synthetic.json.
    """
    import json
    from decimal import Decimal

    from stripe_catalog import CATALOG_PATH_ENV, catalog_path
    from tests._db_helpers import postgres_is_reachable, publish_test_rates

    if (os.environ.get("XCELSIOR_DB_BACKEND") or "").lower() not in ("postgres", "dual"):
        return
    # An explicit opt-out, never a fallback: CI's control-plane job runs only
    # gates that price nothing (migration chain, backfills, placement
    # concurrency). A missing rate card anywhere else still fails here.
    if os.environ.get("XCELSIOR_TEST_SKIP_STRIPE_CATALOG") == "1":
        return
    if not postgres_is_reachable():
        return

    path = catalog_path()
    if not path.exists():
        pytest.fail(
            f"No rate card at {path}. Local runs read billing/stripe_catalog.json, "
            f"the gitignored live export; without one, set {CATALOG_PATH_ENV}="
            "tests/fixtures/stripe_catalog.synthetic.json, as hosted CI does.",
            pytrace=False,
        )
    manifest = json.loads(path.read_text())
    variants = []
    for entry in manifest["service_tier_catalog"]["prices"]:
        if entry["tier"] != "standard" or entry["mode"] != "on_demand":
            continue
        variant, price = entry["variant"], entry["price"]
        cents = price.get("unit_amount_decimal", price.get("unit_amount"))
        variants.append(
            (
                variant["gpu_model"],
                variant["vram_gb"],
                {"pcie": "PCIe", "sxm": "SXM", "oam": "OAM"}[str(variant["form_factor"]).lower()],
                variant["high_frequency"],
                int(Decimal(str(cents)) * 10_000),
            )
        )
    publish_test_rates(variants)
