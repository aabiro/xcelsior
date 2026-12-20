"""Shared DB helpers for tests (sqlite + postgres safe)."""

import functools
import os
from contextlib import contextmanager


@functools.cache
def postgres_is_reachable() -> bool:
    """One short connect attempt, remembered for the rest of the session.

    `db._get_pg_pool()` against an absent Postgres does not fail fast: it
    retries five times with backoff, about two and a half minutes, and caches
    nothing on failure. Every caller that probes with it pays that again. On
    the sandboxed runner, which has no database by design, two module-level
    probes and an autouse fixture that probed around every test turned the
    pure-parse gates into a job that hung until it was cancelled.

    True for a sqlite run, where there is nothing remote to reach.
    """
    if (os.environ.get("XCELSIOR_DB_BACKEND") or "").lower() not in ("postgres", "dual"):
        return True
    try:
        import psycopg
        from db import resolve_postgres_dsn

        psycopg.connect(resolve_postgres_dsn(), connect_timeout=3).close()
    except Exception:
        return False
    return True


# ── Hosts ─────────────────────────────────────────────────────────────
#
# Tests create hosts only through ``make_host`` (the scheduler's registration,
# as a worker or the dashboard registers one), ``upsert_host_row`` (the writer
# under it, on the test's own connection) and ``insert_host_row`` (a raw row,
# for a test that needs columns registration does not set); over HTTP, a
# worker registers with ``worker_headers``. A change to the ``hosts`` table is
# then made here, once;
# ``tests/test_tests_create_hosts_only_through_the_shared_helpers.py`` holds it.

#: The account test hosts belong to unless a test names another. A host is
#: registered by the account that owns it (migration 185): a new ``hosts`` row
#: without an ``owner_user_id`` is refused. conftest creates it once per session.
HOST_OWNER = "user-test-host-owner"

#: The hosts columns stored as jsonb: a ``str`` value for one is cast.
_JSONB_HOST_COLUMNS = frozenset({"payload", "capabilities", "conditions"})


def make_host(*args, owner_user_id: str | None = None, **kwargs) -> dict:
    """Register a host as the scheduler does; ``scheduler.register_host``'s arguments.

    Owned by :data:`HOST_OWNER` unless ``owner_user_id`` names another account.
    """
    import scheduler

    return scheduler.register_host(*args, owner_user_id=owner_user_id or HOST_OWNER, **kwargs)


def upsert_host_row(conn, host: dict, *, owner_user_id: str | None = None) -> None:
    """Store *host* on *conn* through ``DatabaseOps.upsert_host``, the registration writer.

    A new row is owned by :data:`HOST_OWNER` unless ``owner_user_id`` (or the
    host's own ``owner_user_id``) names another account; an existing row keeps
    its owner, since the writer never changes it.
    """
    from db import DatabaseOps

    owner = owner_user_id or host.get("owner_user_id") or HOST_OWNER
    DatabaseOps.upsert_host(conn, {**host, "owner_user_id": owner}, backend="postgres")


def worker_headers(owner_user_id: str | None = None) -> dict[str, str]:
    """Headers for a host agent's worker credential, for ``PUT /host``.

    A worker registers its host with a client credential its owner created, so
    the host is registered for that account (:data:`HOST_OWNER` unless
    ``owner_user_id`` names another). A fresh credential every call: tests that
    empty the OAuth tables cannot strand a cached one.
    """
    from db import UserStore
    from oauth_service import (
        authenticate_client,
        create_oauth_client,
        issue_client_credentials_jwt,
    )
    from routes._deps import _oauth_workspace_customer_id, _oauth_workspace_team_id

    owner = UserStore.get_user_by_id(owner_user_id or HOST_OWNER)
    assert owner, f"no account {owner_user_id or HOST_OWNER} to own the host"
    scopes = ["hosts:read", "hosts:write"]
    credential = create_oauth_client(
        actor=owner,
        client_name="Test host agent",
        redirect_uris=[],
        grant_types=["client_credentials"],
        scopes=scopes,
        created_by_email=owner["email"],
        workspace_customer_id=_oauth_workspace_customer_id(owner),
        team_id=_oauth_workspace_team_id(owner),
    )
    stored = authenticate_client(credential["client_id"], credential["client_secret"])
    token = issue_client_credentials_jwt(stored, scopes)["access_token"]
    return {"Authorization": f"Bearer {token}"}


def db_now():
    """The database clock, for a timestamp column ``insert_host_row`` sets to now."""
    from psycopg import sql

    return sql.SQL("clock_timestamp()")


def insert_host_row(
    conn, host_id: str, *, owner_user_id: str | None = None, on_conflict: str = "", **columns
) -> str:
    """Insert one raw ``hosts`` row on *conn* (a psycopg connection or cursor).

    ``columns`` are column values: a dict or list is stored as jsonb, a ``str``
    for a jsonb column is cast, and a ``psycopg.sql`` expression (``db_now()``)
    is written as SQL. ``status``, ``registered_at`` and ``payload`` default to
    an active row registered now with an empty payload. ``on_conflict`` is the
    clause after ``ON CONFLICT``. Owned by :data:`HOST_OWNER` unless
    ``owner_user_id`` names another account. Returns ``host_id``.
    """
    import time

    from psycopg import sql
    from psycopg.types.json import Jsonb

    values = {
        "host_id": host_id,
        "status": "active",
        "registered_at": time.time(),
        "payload": {},
        **columns,
        "owner_user_id": owner_user_id or HOST_OWNER,
    }
    expressions, params = [], []
    for name, value in values.items():
        if isinstance(value, sql.Composable):
            expressions.append(value)
            continue
        if isinstance(value, (dict, list)):
            value = Jsonb(value)
        expressions.append(
            sql.SQL("%s::jsonb" if name in _JSONB_HOST_COLUMNS and isinstance(value, str) else "%s")
        )
        params.append(value)
    query = sql.SQL("INSERT INTO hosts ({}) VALUES ({})").format(
        sql.SQL(", ").join(sql.Identifier(name) for name in values),
        sql.SQL(", ").join(expressions),
    )
    if on_conflict:
        query += sql.SQL(" ON CONFLICT ") + sql.SQL(on_conflict)
    conn.execute(query, params)
    return host_id


def ensure_host_owner(conn) -> str:
    """Create the :data:`HOST_OWNER` account if it is missing; returns its id."""
    import time

    conn.execute(
        "INSERT INTO users (user_id, email, name, created_at) VALUES (%s, %s, %s, %s)"
        " ON CONFLICT DO NOTHING",
        (HOST_OWNER, f"{HOST_OWNER}@tests.invalid", "Test host owner", time.time()),
    )
    return HOST_OWNER


def delete_users_but_host_owners(conn) -> None:
    """Delete every account a host does not name as its owner.

    ``hosts.owner_user_id`` refuses the deletion of an account that owns a
    host (ON DELETE RESTRICT), so a test that empties ``users`` keeps those.
    """
    conn.execute(
        "DELETE FROM users WHERE user_id <> %s AND user_id NOT IN "
        "(SELECT owner_user_id FROM hosts WHERE owner_user_id IS NOT NULL)",
        (HOST_OWNER,),
    )


#: A GPU the session's live price book prices (conftest publishes it once per
#: session). Every customer submission is quoted from the book and funded, so a
#: test that submits for an owner names a priced GPU and funds that owner.
PRICED_GPU = "RTX 4090"


def fund_test_owner(owner: str, amount_cad: float = 50.0) -> str:
    """Deposit enough for a service-tier hold; returns ``owner`` for inline use."""
    from billing import get_billing_engine

    get_billing_engine().deposit(owner, amount_cad, description="test funding for a priced launch")
    return owner


#: Test rates are pinned from long before to long after any slot a test publishes.
_TEST_PIN_FROM = (2000, 1, 1)
_TEST_PIN_UNTIL = (3000, 1, 1)


def free_test_slot():
    """A publish slot far in the future that no book holds yet."""
    import uuid
    from datetime import date, datetime, time, timedelta, timezone

    import price_book
    from db import pg_transaction

    with pg_transaction() as conn:
        settings = price_book.settings_for_next_publish(conn)
    for _attempt in range(20):
        day = date(2100, 1, 1) + timedelta(days=uuid.uuid4().int % 300_000)
        slot = price_book.slot_on_or_before(
            datetime.combine(day, time(23, 0), timezone.utc), settings
        )
        with pg_transaction() as conn:
            taken = conn.execute("SELECT 1 FROM price_books WHERE slot_at = %s", (slot,)).fetchone()
        if not taken:
            return slot
    raise RuntimeError("no free publish slot for the test book")  # pragma: no cover


def forget_future_price_book_alerts() -> None:
    """Drop the alerts test books raised at their far-future slots.

    A publish raises its alerts at its slot, and a test book's slot is decades
    ahead, so they stay untriaged and "recent" for ever: every reader of the
    last day's alerts walks them all (control_plane.admin_notices.run did, and
    timed out, with 74,145 of them in a local test database on 2026-12-20).
    Nothing real is dated more than a day ahead, so only test rows go.
    """
    from db import pg_transaction

    with pg_transaction() as conn:
        conn.execute(
            "DELETE FROM ops_alerts WHERE source = 'scheduler' AND alertname LIKE 'price_book%%'"
            " AND started_at > now() + interval '1 day'"
        )


def publish_test_book() -> int:
    """Publish a book at a free far-future slot, with the newest config; returns its version.

    Every GPU type keeps the rows it had: the slot is too far from any market
    reference to move a rate, so the publish carries them over.
    """
    import price_book

    published = price_book.publish_slot(free_test_slot(), published_by="test")
    forget_future_price_book_alerts()
    assert published["published"], published
    return int(published["book_version"])


def new_test_config(changes: dict, *, reason: str) -> int:
    """Save a pricing config through the write path: ``changes`` over the newest."""
    import price_book
    from db import pg_transaction

    with pg_transaction() as conn:
        newest = price_book.settings_for_next_publish(conn).config_version
    saved = price_book.create_config(
        changes, based_on=newest, reason=f"test: {reason}", created_by="test"
    )
    return int(saved["config_version"])


@contextmanager
def config_in_force(changes: dict, *, reason: str = "a config in force for one test"):
    """The live book on a new pricing config, ``changes`` over the newest, for one test.

    Configs are append-only, so the config is saved through the write path
    (``price_book.create_config``) and published at a free far-future slot,
    and afterwards a config with the values before is saved and published the
    same way. Yields the new config's version.
    """
    before = newest_test_config()
    version = new_test_config(changes, reason=reason)
    publish_test_book()
    try:
        yield version
    finally:
        config_back_to(before, reason=reason)


def newest_test_config() -> dict:
    """The newest config's settings by name (``price_book.settings_view``)."""
    import price_book
    from db import pg_transaction

    with pg_transaction() as conn:
        return price_book.settings_view(price_book.settings_for_next_publish(conn))


def config_back_to(before: dict, *, reason: str) -> None:
    """Put the settings ``before`` back in force: a config with them, then a publish."""
    now = newest_test_config()
    back = {name: value for name, value in before.items() if now[name] != value}
    if back:
        new_test_config(back, reason=f"back from {reason}")
    publish_test_book()


def publish_test_rates(variants) -> int:
    """Publish a live book that prices each variant at its rate; returns the book version.

    ``variants`` are ``(gpu_model, vram_gb, form_factor, high_frequency,
    rate_micros)``. Through the price book's own admin calls and publish, as an
    operator prices a GPU type: each gets a one-cent floor, a market reference
    at its rate from the day before the slot, and a pin at its rate on every
    tier (replacing any pin it had); then a book is published at a far-future
    slot no other book holds. Every other GPU type keeps the rows it had
    (fail static carries them over). Tests never write book rows directly.
    """
    from datetime import datetime, timedelta, timezone

    import price_book
    from db import pg_transaction

    pin_from = datetime(*_TEST_PIN_FROM, tzinfo=timezone.utc)
    pin_until = datetime(*_TEST_PIN_UNTIL, tzinfo=timezone.utc)
    slot = free_test_slot()

    priced: dict[int, int] = {}
    for gpu_model, vram_gb, form_factor, high_frequency, rate_micros in variants:
        gpu_type_id = price_book.add_gpu_type(
            gpu_model, int(vram_gb), form_factor, high_frequency=bool(high_frequency), by="test"
        )
        price_book.set_price_floor(gpu_type_id, price_book.MICROS_PER_CENT, by="test")
        price_book.record_market_reference(
            gpu_type_id,
            provider="test",
            price_micros=int(rate_micros),
            observed_on=slot.date() - timedelta(days=1),
            source_url="https://example.com/test-rates",
            by="test",
        )
        with pg_transaction() as conn:
            pins = conn.execute(
                "SELECT override_id FROM price_overrides "
                "WHERE gpu_type_id = %s AND kind = 'pin' AND removed_at IS NULL",
                (gpu_type_id,),
            ).fetchall()
        for (override_id,) in pins:
            price_book.remove_override(int(override_id), by="test")
        for tier in price_book.TIERS:
            price_book.add_override(
                gpu_type_id,
                tier,
                "pin",
                int(rate_micros),
                starts_at=pin_from,
                expires_at=pin_until,
                reason="test rate",
                by="test",
            )
        priced[gpu_type_id] = int(rate_micros)

    published = price_book.publish_slot(slot, published_by="test")
    forget_future_price_book_alerts()
    assert published["published"], published
    version = int(published["book_version"])
    with pg_transaction() as conn:
        rows = dict(
            conn.execute(
                "SELECT gpu_type_id, list_rate_micros FROM price_rows "
                "WHERE book_version = %s AND tier = 'standard' AND gpu_type_id = ANY(%s)",
                (version, list(priced)),
            ).fetchall()
        )
    assert rows == priced, f"the test book did not price every variant: {published}"
    return version


def price_test_gpu(
    gpu_model: str,
    *,
    vram_gb: int = 24,
    rate_cad: float = 0.49,
    form_factor: str = "PCIe",
    high_frequency: bool = False,
) -> str:
    """Price a test-only GPU type in the live book at ``rate_cad`` per GPU-hour; returns the model.

    Tests that isolate their claims behind a unique model name still need a
    priced GPU type, because every customer submission quotes one. Published
    through the price book (:func:`publish_test_rates`), never written or
    derived.
    """
    from decimal import Decimal

    from host_metadata import normalize_gpu_model

    model = normalize_gpu_model(gpu_model)
    micros = int(Decimal(str(rate_cad)) * 1_000_000)
    publish_test_rates([(model, vram_gb, form_factor, high_frequency, micros)])
    return model


def retire_test_gpu(gpu_model: str) -> None:
    """Take a test GPU model's types out of the next book (books themselves never change)."""
    from db import pg_transaction
    from host_metadata import normalize_gpu_model

    with pg_transaction() as conn:
        conn.execute(
            "UPDATE gpu_types SET active = FALSE WHERE gpu_model = %s",
            (normalize_gpu_model(gpu_model),),
        )


def quote_test_launch(
    gpu_model: str,
    *,
    rate_cad: float = 0.49,
    num_gpus: int = 1,
    vram_gb: int = 24,
    owner: str | None = None,
    job_id: str | None = None,
) -> dict:
    """A real launch quote for a test-only GPU model, at the published rate ``rate_cad``.

    A billable job is billed only from its own frozen quote, so a test job that
    is placed and billed carries one, made the way a launch makes it: the
    model's rate published in the live book (:func:`price_test_gpu`), then
    quoted by ``rate_quote.quote_rate``. With
    ``owner`` and ``job_id`` the launch also gets the one-hour funding hold
    placement requires (:func:`hold_test_launch`).
    """
    from host_metadata import normalize_gpu_model
    from rate_quote import quote_rate

    # The book names a model as every reader normalises it.
    gpu_model = normalize_gpu_model(gpu_model)
    price_test_gpu(gpu_model, vram_gb=vram_gb, rate_cad=rate_cad)
    quote = quote_rate(gpu_model, "on_demand", num_gpus=num_gpus)
    if owner and job_id:
        hold_test_launch(owner, job_id, quote)
    return quote


def hold_test_launch(owner: str, job_id: str, quote: dict) -> None:
    """The one-hour funding hold placement requires for a quoted test launch.

    Written directly, as the fixture's approval of its funding
    (``admit_fixture_job`` approves a spec the same way): no deposit is made,
    so the owner's balance and ledger stay exactly what the test made them.
    """
    import time
    import uuid

    from billing import get_billing_engine
    from db import _get_pg_pool

    get_billing_engine().get_wallet(owner)
    now = time.time()
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO wallet_holds (hold_id, customer_id, amount_micros, status, job_id,
                   idempotency_key, created_at, expires_at, updated_at)
               VALUES (%s, %s, %s, 'held', %s, %s, %s, %s, %s)""",
            (
                str(uuid.uuid4()),
                owner,
                quote["total_rate_micros"],
                job_id,
                f"launch-funding:{job_id}",
                now,
                now + 3600,
                now,
            ),
        )


def rate_test_attempt(conn, attempt_id: str) -> None:
    """Write a test attempt's rates as placement writes them.

    Billing reads only an attempt's write-once rate columns (migration 213),
    which ``reserve_and_bind`` fills from ``snapshot_rates`` when it places
    the job. A test that inserts its attempt row directly calls this once
    with the attempt's job already holding its frozen quote, so the attempt
    is billed exactly as a placed one would be.
    """
    from control_plane.attempt_billing import RATE_SNAPSHOT_COLUMNS, snapshot_rates

    found = conn.execute(
        "SELECT j.spec, j.payload FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id "
        "WHERE a.attempt_id = %s",
        (attempt_id,),
    ).fetchone()
    if found is None:
        raise LookupError(f"no attempt {attempt_id}")
    spec, payload = (found["spec"], found["payload"]) if isinstance(found, dict) else found
    spec = spec or payload or {}
    rates = snapshot_rates(conn, {}, spec)
    conn.execute(
        "UPDATE job_attempts SET billed_gpu_count = %s, max_rate_micros = %s, "
        "customer_rate_micros = %s, list_rate_micros = %s, host_rate_micros = %s, "
        "payout_topup_micros = %s, take_rate_bp = %s, price_book_version = %s, "
        "take_ladder_on = %s, take_level = %s WHERE attempt_id = %s",
        (*(rates[column] for column in RATE_SNAPSHOT_COLUMNS), attempt_id),
    )


def placed_test_attempt(job: dict, host_id: str, *, status: str = "succeeded") -> str:
    """A job row and one placed attempt with its rates, for a test that meters it.

    ``job`` is the dict a test hands ``meter_job``: its ``job_id``, ``owner``
    and frozen quote (``service_tier_quote`` or ``serverless_billing_quote``,
    and ``num_gpus``). Every meter belongs to an attempt and bills that
    attempt's own rates, so the job is written with its quote, the attempt
    with the rates placement writes (:func:`rate_test_attempt`). Returns the
    attempt id.
    """
    import json
    import time
    import uuid

    from db import _get_pg_pool

    payload = {
        key: job[key]
        for key in ("owner", "service_tier_quote", "serverless_billing_quote", "num_gpus")
        if job.get(key) is not None
    }
    attempt_id = str(uuid.uuid4())
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO jobs (job_id, status, priority, submitted_at, payload, desired_state, phase)
               VALUES (%s, 'completed', 0, %s, %s, 'running', 'succeeded')
               ON CONFLICT (job_id) DO NOTHING""",
            (job["job_id"], time.time(), json.dumps(payload)),
        )
        conn.execute(
            """INSERT INTO job_attempts (attempt_id, job_id, attempt_number, status, host_id,
                   fencing_token, job_generation)
               VALUES (%s, %s,
                       (SELECT COALESCE(MAX(attempt_number), 0) + 1 FROM job_attempts
                         WHERE job_id = %s),
                       %s, %s, nextval('placement_fencing_token_seq'), 1)""",
            (attempt_id, job["job_id"], job["job_id"], status, host_id),
        )
        rate_test_attempt(conn, attempt_id)
    return attempt_id


_SHARED_QUOTES: dict[float, dict] = {}


def shared_test_quote(rate_cad: float = 0.20) -> dict:
    """One launch quote at ``rate_cad`` that a test module's jobs can share.

    For tests that start, restart or bill a job they never place, where the
    job only needs a frozen quote to be billed from: the model is quoted once
    per rate in each test process (:func:`quote_test_launch`).
    """
    if rate_cad not in _SHARED_QUOTES:
        import uuid

        _SHARED_QUOTES[rate_cad] = quote_test_launch(
            f"Shared GPU {uuid.uuid4().hex[:10]}", rate_cad=rate_cad
        )
    return _SHARED_QUOTES[rate_cad]


def admit_test_host(
    host_id: str,
    *,
    active: bool = False,
    egress_isolated: bool = True,
    report_inventory: bool = False,
) -> None:
    """Mark a host admitted (and optionally active) via DatabaseOps.

    Admitted production hosts also report verified tenant egress isolation
    (egress_isolation.py), without which restricted jobs are never placed.
    ``report_inventory`` additionally has the host's worker report its
    physical GPUs through the v2 observation channel, which is what makes an
    admitted host schedulable natively (see ``report_test_host_inventory``).
    """
    import scheduler

    backend = scheduler._active_backend()
    with scheduler._atomic_mutation() as conn:
        data = scheduler.DatabaseOps.get_host(conn, host_id, backend=backend)
        if not data:
            return
        data["admitted"] = True
        if egress_isolated:
            data["capabilities"] = {**(data.get("capabilities") or {}), "egress_isolation": True}
        if active:
            data["status"] = "active"
        if backend == "postgres":
            # Trusted fixture authority first; the real native persistence
            # writer then sets scheduling state and the compatibility mirror.
            conn.execute(
                "UPDATE hosts SET admission_state='admitted' WHERE host_id=%s",
                (host_id,),
            )
        scheduler.DatabaseOps.upsert_host(conn, data, backend=backend)
    if report_inventory and backend == "postgres":
        report_test_host_inventory(host_id)


def report_test_host_inventory(host_id: str, *, gpu_count: int | None = None, conn=None) -> None:
    """Report a fixture worker's physical inventory through native ingest.

    Raw fixture declarations supply the emulated NVML model and device count;
    the production fleet projection correctly exposes no capacity before this
    report, so it cannot supply the inputs to its own first observation.
    """
    import json
    import time
    import uuid
    import scheduler
    from control_plane.observations import ingest_observation

    if conn is None:
        with scheduler._atomic_mutation() as transaction:
            return report_test_host_inventory(host_id, gpu_count=gpu_count, conn=transaction)
    row = conn.execute(
        "SELECT payload, capabilities FROM hosts WHERE host_id=%s", (host_id,)
    ).fetchone()
    if row is None:
        raise ValueError("fixture host must exist before its worker reports")
    raw = row["payload"] if isinstance(row, dict) else row[0]
    host = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    capabilities = row["capabilities"] if isinstance(row, dict) else row[1]
    rows = conn.execute(
        "SELECT gpu_uuid, device_index, model, total_vram_mb FROM host_gpu_devices "
        "WHERE host_id=%s AND retired_at IS NULL AND gpu_uuid LIKE 'GPU-%%' ORDER BY device_index",
        (host_id,),
    ).fetchall()
    if rows and gpu_count is None:
        inventory = [
            {
                "gpu_uuid": r["gpu_uuid"] if isinstance(r, dict) else r[0],
                "device_index": (
                    (r["device_index"] if isinstance(r, dict) else r[1])
                    if (r["device_index"] if isinstance(r, dict) else r[1]) is not None
                    else i
                ),
                "model": r["model"] if isinstance(r, dict) else r[2],
                "total_vram_mb": r["total_vram_mb"] if isinstance(r, dict) else r[3],
            }
            for i, r in enumerate(rows)
        ]
    else:
        count = int(host.get("gpu_count") or 1) if gpu_count is None else gpu_count
        inventory = [
            {
                "gpu_uuid": f"GPU-{uuid.uuid5(uuid.NAMESPACE_URL, host_id)}-{i}",
                "device_index": i,
                "model": str(host.get("gpu_model") or "RTX 4090"),
                "total_vram_mb": int(float(host.get("total_vram_gb") or 24) * 1024),
            }
            for i in range(count)
        ]
    ingest_observation(
        conn,
        host_id=host_id,
        session_id=f"fixture-{host_id}",
        observation_generation=time.monotonic_ns(),
        workloads=[],
        # A current worker that can read its inventory reports GPU UUID
        # binding (hardware_isolation.qualified_capabilities); paid placement
        # refuses a host that has not.
        capabilities={**dict(capabilities or {}), "gpu_uuid_binding": True},
        conditions={"gpu_inventory": "reported", "workloads": "reported"},
        gpu_inventory=inventory,
    )


@contextmanager
def foreign_scheduled_tasks_deferred(owned_tasks, defer_minutes: int = 30):
    """Make claim_and_run_tasks deterministic for a test's own durable tasks.

    The shared test database accumulates scheduled_tasks rows from app-stack
    runs and other modules. claim_and_run_tasks claims oldest-next_run_at
    first with a small batch limit, so stale due rows can crowd a freshly
    registered task out of the batch entirely. Claiming with a huge limit is
    NOT the answer: any foreign task with a function registered in this
    process would actually execute (one such task SSH-provisions autoscale
    hosts — real connect timeouts and state mutations mid-suite).

    Instead: push foreign due rows just outside the claim window, run the
    test's claims with the default batch, and restore the exact timestamps.
    No foreign task function runs; no durable state is left modified.
    """
    from db import pg_connection

    with pg_connection() as conn:
        rows = conn.execute(
            "SELECT task_name, next_run_at FROM scheduled_tasks "
            "WHERE task_name != ALL(%s) "
            "AND next_run_at <= clock_timestamp() + interval '1 minute'",
            (list(owned_tasks),),
        ).fetchall()
        deferred = [(r[0], r[1]) for r in rows]
        if deferred:
            conn.execute(
                "UPDATE scheduled_tasks "
                "SET next_run_at = clock_timestamp() + make_interval(mins => %s) "
                "WHERE task_name = ANY(%s)",
                (defer_minutes, [name for name, _ in deferred]),
            )
        conn.commit()
    try:
        yield
    finally:
        with pg_connection() as conn:
            for name, ts in deferred:
                conn.execute(
                    "UPDATE scheduled_tasks SET next_run_at = %s WHERE task_name = %s",
                    (ts, name),
                )
            conn.commit()


def allow_test_login(admin, role: str, dsn: str) -> None:
    """Let a service role log in with the suite's own DSN password.

    Tests connect as a restricted role with ``make_conninfo(dsn, user=role)``,
    which keeps the DSN's password. That only worked on a server that trusts
    local connections; under password auth (CI's postgres image) the role
    needs the same password. Restore with ``NOLOGIN PASSWORD NULL``.
    """
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict

    password = conninfo_to_dict(dsn).get("password")
    if password:
        admin.execute(
            sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(password)
            )
        )
    else:
        admin.execute(sql.SQL("ALTER ROLE {} LOGIN").format(sql.Identifier(role)))
