"""One backup code can be spent once, even when two logins present it together.

The check used to read the unused row and then mark it, in two statements.
Both logins could read it before either write landed, and both were signed in.
"""

from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager

from db import MfaStore, UserStore, auth_connection


def test_one_backup_code_is_spent_by_only_one_of_two_callers(monkeypatch):
    email = f"backup-race-{uuid.uuid4().hex}@example.com"
    code_hash = "hash-" + uuid.uuid4().hex
    UserStore.create_user(
        {
            "email": email,
            "user_id": "user-" + uuid.uuid4().hex,
            "name": "Backup Race",
        }
    )
    MfaStore.create_backup_codes(email, [code_hash])

    # Hold both callers on the read, if the code still reads before it writes,
    # so each one sees the code unused.
    both_have_read = threading.Barrier(2)
    real = auth_connection

    @contextmanager
    def _hold_the_read():
        with real() as conn:
            original = conn.execute

            def execute(sql, params=None):
                result = original(sql, params)
                if "SELECT id FROM mfa_backup_codes" in sql:
                    both_have_read.wait(timeout=5)
                return result

            conn.execute = execute
            yield conn

    monkeypatch.setattr("db.auth_connection", _hold_the_read)

    results: list[bool] = []

    def _spend():
        results.append(MfaStore.use_backup_code(email, code_hash))

    threads = [threading.Thread(target=_spend) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert all(not thread.is_alive() for thread in threads)
        assert sorted(results) == [False, True]
    finally:
        with auth_connection() as conn:
            conn.execute(
                "DELETE FROM mfa_backup_codes WHERE user_id = "
                "(SELECT user_id FROM users WHERE email = %s)",
                (email,),
            )
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
