"""One Postgres database per pytest-xdist worker, copied from a migrated template.

A parallel run (``pytest -n N``; ``run-tests.sh`` runs one by default) starts N
worker processes. Sharing one database between them fails at random: tests
count rows, empty tables and act on "every running job", so each worker gets
a database of its own, named after the run's (``xcelsior_pytest_gw0``, ...).

Each is a ``CREATE DATABASE ... TEMPLATE`` copy of a database already at head,
so the migrations run once per run, not once per worker: ``run-tests.sh``
migrates the template (``template_dsn``) and names it in
``XCELSIOR_TEST_TEMPLATE_DSN`` before it starts pytest. A worker copies the
database that variable names, else the run's own (a bare ``pytest -n N``).
Postgres copies a database only while nothing is connected to it, and nothing
is: the workers use their copies, never the template.

A database cannot isolate what belongs to the whole server: roles, their
passwords and memberships, and the list of databases. The tests that change
roles run in one xdist group, on one worker (``POSTGRES_ROLES_GROUP``), and
no test may assume the list of databases holds still.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

#: Set in a worker once its database is in place. A process the worker starts
#: inherits it with the worker's DSNs, so it uses that database and copies
#: nothing: a nested pytest must not drop the database its parent is using.
WORKER_DATABASE_ENV = "XCELSIOR_TEST_WORKER_DATABASE"

#: The template a worker copies; the run's own database when unset.
TEMPLATE_DSN_ENV = "XCELSIOR_TEST_TEMPLATE_DSN"

#: The xdist group of the tests that change what a database cannot isolate:
#: roles, their logins, passwords and memberships belong to the server, not to
#: one database. A worker that revoked a membership or a login while another
#: worker's test was using it failed that test, so these tests run on one
#: worker, one after another. A module joins with
#: ``pytestmark = pytest.mark.xdist_group(POSTGRES_ROLES_GROUP)``;
#: ``tests/test_tests_that_change_server_roles_share_one_worker.py`` finds the
#: modules that must.
POSTGRES_ROLES_GROUP = "postgres_roles"

#: The application's DSN and its legacy aliases (``db.resolve_shared_postgres_dsn``),
#: and the suite's own. A worker points every one of them at its database, so
#: a test that reads an alias directly cannot reach the shared one.
_ALIASES = (
    "XCELSIOR_POSTGRES_DSN",
    "XCELSIOR_PG_DSN",
    "DATABASE_URL",
    "XCELSIOR_TEST_POSTGRES_DSN",
)


def database_of(dsn: str) -> str:
    """The database a ``postgresql://`` DSN names (a ``dbname`` parameter wins)."""
    parts = urlsplit(dsn)
    query = dict(parse_qsl(parts.query))
    return query.get("dbname") or parts.path.lstrip("/")


def with_database(dsn: str, name: str) -> str:
    """``dsn`` naming the database ``name``; everything else is kept as written."""
    parts = urlsplit(dsn)
    query = parse_qsl(parts.query, keep_blank_values=True)
    if any(key == "dbname" for key, _ in query):
        query = [(key, name if key == "dbname" else value) for key, value in query]
    return urlunsplit(parts._replace(path=f"/{name}", query=urlencode(query)))


def _is_url(value: str) -> bool:
    return value.startswith(("postgresql://", "postgres://"))


def worker_database(run_database: str, worker: str) -> str:
    """The database worker ``worker`` (``gw0``, ...) uses in a run on ``run_database``."""
    return f"{run_database}_{worker}"


def use_worker_database() -> str | None:
    """In an xdist worker, copy the template and point this process at the copy.

    Returns the worker's database, or None outside a worker, on a run that is
    not on Postgres, or in a process a worker started. Called by conftest at
    import, before anything reads a DSN.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if not worker or os.environ.get(WORKER_DATABASE_ENV):
        return None
    if (os.environ.get("XCELSIOR_DB_BACKEND") or "postgres").lower() not in ("postgres", "dual"):
        return None
    dsn = next((os.environ[k] for k in _ALIASES[:3] if os.environ.get(k)), "")
    if not _is_url(dsn):
        return None
    run_database = database_of(dsn)
    name = worker_database(run_database, worker)
    template = database_of(os.environ.get(TEMPLATE_DSN_ENV) or dsn)

    # Every variable that names this run's database names the worker's instead.
    # So do the aliases and the per-service DSNs whatever they named: a local
    # `.env.test` points DATABASE_URL at another database than the suite's, and
    # a worker must not share any database with another.
    for key, value in list(os.environ.items()):
        if key == TEMPLATE_DSN_ENV or not _is_url(value):
            continue
        if (
            key in _ALIASES
            or key.startswith("XCELSIOR_POSTGRES_DSN_")
            or database_of(value) == run_database
        ):
            os.environ[key] = with_database(value, name)
    if os.environ.get("XCELSIOR_POSTGRES_DB"):
        os.environ["XCELSIOR_POSTGRES_DB"] = name
    os.environ[WORKER_DATABASE_ENV] = name

    _copy_template(with_database(dsn, "postgres"), template, name)
    return name


def template_dsn(run_dsn: str) -> str:
    """The template a parallel run on ``run_dsn`` copies.

    ``XCELSIOR_TEST_TEMPLATE_DSN`` when set (hosted CI names the database its
    bootstrap built), else ``<run database>_template``: a database migrated from
    empty and never tested on, so every worker starts from the schema alone and
    the copies stay small. The run's own database collects every serial run's
    leftovers (``xcelsior_pytest`` reached 1.2 GB).
    """
    explicit = os.environ.get(TEMPLATE_DSN_ENV)
    if explicit:
        return explicit
    return with_database(run_dsn, f"{database_of(run_dsn)}_template")


def migration_fingerprint(root: str | os.PathLike) -> dict[str, str]:
    """Each migration file's name and a hash of its contents."""
    versions = Path(root) / "api" / "migrations" / "versions"
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for path in sorted(versions.glob("*.py"))
    }


def template_is_stale(stored: dict[str, str] | None, current: dict[str, str]) -> bool:
    """Whether a template built from the ``stored`` migrations can't be brought to head.

    Alembic trusts a database's revision number. When a migration the template
    already ran changes or disappears (a history rewrite renumbered the chain,
    a branch switch), ``upgrade head`` runs only the numbers after it and
    reports success over the wrong schema: on 2026-12-17 the template said 211
    yet held the five tables migration 204 drops. Only added files can be
    applied on top. A template with no record predates this check.
    """
    if stored is None:
        return True
    return any(current.get(name) != digest for name, digest in stored.items())


def prepare_template(run_dsn: str, *, migrate: bool = True) -> str:
    """Create the template if it is missing, bring it to head, and return its DSN.

    The template is disposable: one that cannot be migrated (a branch switch
    left it at a revision this checkout does not have), or whose applied
    migrations have since changed (``template_is_stale``), is rebuilt from
    empty. A template named by ``XCELSIOR_TEST_TEMPLATE_DSN`` belongs to whoever
    built it (hosted CI's bootstrap), so it is only migrated, never rebuilt.
    """
    import subprocess

    dsn = template_dsn(run_dsn)
    owned = not os.environ.get(TEMPLATE_DSN_ENV)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "XCELSIOR_POSTGRES_DSN": dsn, "XCELSIOR_SKIP_DOTENV": "1"}
    env.pop("XCELSIOR_POSTGRES_DSN_MIGRATOR", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))

    def upgrade() -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )

    maintenance, name = with_database(dsn, "postgres"), database_of(dsn)
    current = migration_fingerprint(root)
    created = _ensure_database(maintenance, name)
    if owned and not created and template_is_stale(_stored_fingerprint(maintenance, name), current):
        _recreate_database(maintenance, name)
        created = True
    if not migrate and not created:
        return dsn
    result = upgrade()
    if result.returncode != 0 and not created:
        _recreate_database(maintenance, name)
        result = upgrade()
    if result.returncode != 0:
        raise RuntimeError(
            f"could not migrate the test template {name} to head:\n"
            + (result.stdout + result.stderr)[-4000:]
        )
    if owned:
        _store_fingerprint(maintenance, name, current)
    return dsn


def _stored_fingerprint(maintenance_dsn: str, name: str) -> dict[str, str] | None:
    """The migrations the template was last brought to head with, kept as its comment."""
    import psycopg

    with psycopg.connect(maintenance_dsn, autocommit=True, connect_timeout=5) as conn:
        row = conn.execute(
            "SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = %s",
            (name,),
        ).fetchone()
    try:
        stored = json.loads(row[0]) if row and row[0] else None
    except ValueError:
        return None
    return stored if isinstance(stored, dict) else None


def _store_fingerprint(maintenance_dsn: str, name: str, fingerprint: dict[str, str]) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(maintenance_dsn, autocommit=True, connect_timeout=5) as conn:
        conn.execute(
            sql.SQL("COMMENT ON DATABASE {} IS {}").format(
                sql.Identifier(name), sql.Literal(json.dumps(fingerprint, sort_keys=True))
            )
        )


def _ensure_database(maintenance_dsn: str, name: str) -> bool:
    """Create database ``name`` if it does not exist; True when it was created."""
    import psycopg
    from psycopg import sql

    with psycopg.connect(maintenance_dsn, autocommit=True, connect_timeout=5) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            return False
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        return True


def _recreate_database(maintenance_dsn: str, name: str) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(maintenance_dsn, autocommit=True, connect_timeout=5) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(name)))
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def main(argv: list[str]) -> int:
    """``python -m tests._parallel_db template <run dsn>``: print the prepared template's DSN.

    For ``run-tests.sh``. ``XCELSIOR_SKIP_TEST_DB_MIGRATE`` skips migrating an
    existing template, as it skips migrating the run's database.
    """
    if len(argv) != 2 or argv[0] != "template":
        print("usage: python -m tests._parallel_db template <run dsn>", file=sys.stderr)
        return 2
    try:
        dsn = prepare_template(argv[1], migrate=not os.environ.get("XCELSIOR_SKIP_TEST_DB_MIGRATE"))
    except Exception as exc:  # reported by run-tests.sh, which stops
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(dsn)
    return 0


def _copy_template(maintenance_dsn: str, template: str, name: str) -> None:
    """Replace database ``name`` with a fresh copy of ``template``.

    Without a server there is nothing to copy, and the suite's database tests
    skip as they do in any run without one; the DSNs already name the worker's
    database, so none of them can reach the shared one either way.
    """
    import psycopg
    from psycopg import sql

    try:
        conn = psycopg.connect(maintenance_dsn, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError:
        return
    with conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(name)))
        try:
            conn.execute(
                sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                    sql.Identifier(name), sql.Identifier(template)
                )
            )
        except psycopg.errors.ObjectInUse as exc:
            raise RuntimeError(
                f"cannot copy {template} for this worker: something is connected to it. "
                "A parallel run copies its template, so nothing else may use that "
                "database meanwhile (a serial run on it, a psql session, a server)."
            ) from exc
        except psycopg.errors.InsufficientPrivilege as exc:
            raise RuntimeError(
                "a parallel run gives each worker a database, and this role cannot "
                "CREATE DATABASE: grant it CREATEDB, or run serially with -n 0"
            ) from exc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
