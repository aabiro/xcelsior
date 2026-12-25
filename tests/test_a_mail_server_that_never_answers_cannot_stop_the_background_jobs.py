"""A mail server that never answers cannot stop the background jobs.

The background worker runs its jobs one after another: billing, payouts, and the
sweeps that send mail. ``scheduler.send_email`` waited on the mail server with no
limit, so one that took the connection and never answered would have stopped
them all.
"""

from __future__ import annotations

import socket
import time

import scheduler


def test_sending_gives_up_on_a_server_that_never_answers(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as silent:
        host, port = silent.getsockname()
        monkeypatch.setattr(scheduler, "MAIL_TIMEOUT_S", 0.3)
        for name, value in {
            "email_enabled": True,
            "smtp_host": host,
            "smtp_port": port,
            "email_from": "billing@xcelsior.test",
            "email_to": "ops@xcelsior.test",
        }.items():
            monkeypatch.setitem(scheduler.ALERT_CONFIG, name, value)
        began = time.monotonic()
        assert scheduler.send_email("Subject", "Body") is False
        assert time.monotonic() - began < 5


def test_the_limit_leaves_a_slow_server_time_to_answer():
    assert 5 <= scheduler.MAIL_TIMEOUT_S <= 30
