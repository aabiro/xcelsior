"""The database live-update listener delivers a burst and then stays responsive.

Breaking out of psycopg's notifies() generator leaves that connection's lock
held. The next keepalive then waits forever, later notifications in the same
burst are dropped, and the thread never closes the connection on shutdown.
"""

import json
import threading
import time
import uuid

import pytest

from tests._db_helpers import postgres_is_reachable


def _require_postgres():
    import os

    if (os.environ.get("XCELSIOR_DB_BACKEND") or "").lower() not in ("postgres", "dual"):
        pytest.skip("listen test needs postgres")
    if not postgres_is_reachable():
        pytest.skip("postgres is not reachable")


def test_a_listen_burst_is_delivered_and_the_keepalive_returns(monkeypatch):
    _require_postgres()
    import psycopg

    import db as db_mod

    monkeypatch.setattr(db_mod, "DB_BACKEND", "postgres")
    channel = f"listen_burst_{uuid.uuid4().hex}"
    app_name = f"xc_listen_{uuid.uuid4().hex[:12]}"
    received: list[dict] = []
    got_three = threading.Event()
    keepalive_after_event = threading.Event()
    keepalive_elapsed: list[float] = []
    listen_conns: list = []
    real_connect = psycopg.connect
    real_execute = psycopg.Connection.execute

    def connect(dsn, **kwargs):
        conn = real_connect(dsn, **kwargs)
        real_execute(conn, "SELECT set_config('application_name', %s, false)", (app_name,))
        listen_conns.append(conn)
        return conn

    def execute(self, query, params=None, **kwargs):
        text = query if isinstance(query, str) else ""
        if text == "SELECT 1" and self in listen_conns and received:
            started = time.monotonic()
            result = real_execute(self, query, params, **kwargs)
            keepalive_elapsed.append(time.monotonic() - started)
            keepalive_after_event.set()
            return result
        return real_execute(self, query, params, **kwargs)

    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setattr(psycopg.Connection, "execute", execute)

    def callback(event_type, data, cursor=None):
        if event_type != "burst":
            return
        received.append(data)
        if len(received) >= 3:
            got_three.set()

    stop = threading.Event()
    listener = db_mod.start_pg_listen(callback, channel=channel, stop_event=stop)
    assert listener is not None
    dsn = db_mod.resolve_postgres_dsn()
    try:
        deadline = time.monotonic() + 5
        listening = False
        while time.monotonic() < deadline:
            with real_connect(dsn, connect_timeout=3) as probe:
                row = probe.execute(
                    "SELECT query FROM pg_stat_activity WHERE application_name = %s",
                    (app_name,),
                ).fetchone()
            query = ""
            if row is not None:
                query = row["query"] if isinstance(row, dict) else row[0]
            if query and "LISTEN" in str(query).upper():
                listening = True
                break
            time.sleep(0.05)
        assert listening, "listener did not reach LISTEN"

        with real_connect(dsn, connect_timeout=3) as sender:
            for n in range(3):
                sender.execute(
                    "SELECT pg_notify(%s, %s)",
                    (channel, json.dumps({"type": "burst", "data": {"n": n}})),
                )
            sender.commit()

        assert got_three.wait(5), f"expected three notifications, got {received}"
        assert [item["n"] for item in received] == [0, 1, 2]
        assert keepalive_after_event.wait(4), "keepalive did not return after the first event"
        assert keepalive_elapsed
        assert max(keepalive_elapsed) < 2
    finally:
        stop.set()
        listener.join(timeout=5)
        assert not listener.is_alive()
        assert listen_conns
        assert all(conn.closed for conn in listen_conns)
