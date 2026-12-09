""" "Notify me when it's free" also sends one email, in the language the person asked in.

The notice in the app and the web push are unchanged. After they commit, the
person also gets the notice by email, through the mailer every other notice
email uses, unless email notifications are off for their account or they
turned these emails off (``preferences.gpu_free_emails``). The language is the
site's (the ``xcelsior-locale`` cookie when they asked), English or French. The
synthetic monitor's accounts are never mailed, and a failed email never undoes
the notice. Nothing is sent from a test: every call here hands in its own
sender.
"""

from __future__ import annotations

import pytest

from tests._db_helpers import postgres_is_reachable

needs_db = pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL")


@pytest.fixture
def world():
    from tests._pod_people import World

    import pod

    pod.clear_cache()
    w = World()
    yield w
    w.clean()
    pod.clear_cache()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api import app

    return TestClient(app)


def _sql(sql: str, *params) -> None:
    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute(sql, params)
        conn.commit()


def _free_gpu_watched_by(world, client, *, cookie: str | None = None):
    """An owner's racked, paused GPU and a renter who asked about it; then it is freed."""
    import pod

    owner, renter = world.person(), world.person()
    _, gpus = world.host(owner, gpus=1)
    world.rack(owner, {0: gpus[0]})
    _sql(
        "INSERT INTO gpu_rent_pauses (gpu_device_id, paused_by) VALUES (%s::uuid, %s)",
        gpus[0],
        owner["user_id"],
    )
    client.cookies.clear()
    if cookie:
        client.cookies.set("xcelsior-locale", cookie)
    asked = client.put(
        f"/api/profiles/{owner['handle']}/gpus/{gpus[0]}/notify", headers=renter["headers"]
    )
    client.cookies.clear()
    assert asked.status_code == 200, asked.text
    _sql("DELETE FROM gpu_rent_pauses WHERE gpu_device_id=%s::uuid", gpus[0])
    pod.clear_cache()
    return owner, renter, gpus[0]


def _send_all(outbox: list[dict], *, fail: bool = False) -> int:
    import pod

    def send(subject: str, text: str, html: str, to: str) -> bool:
        outbox.append({"subject": subject, "text": text, "html": html, "to": to})
        if fail:
            raise RuntimeError("mail server refused")
        return True

    return pod.send_free_gpu_alerts(send=send, base_url="https://xcelsior.example")


def _to(outbox: list[dict], person: dict) -> list[dict]:
    return [m for m in outbox if m["to"] == person["email"]]


@pytest.mark.needs_db
@needs_db
def test_asking_in_french_gets_one_email_in_french(world, client):
    owner, renter, _gpu = _free_gpu_watched_by(world, client, cookie="fr")
    outbox: list[dict] = []
    _send_all(outbox)
    (mail,) = _to(outbox, renter)
    assert mail["subject"] == "Un GPU que vous suiviez est libre"
    assert f"de @{owner['handle']} est libre" in mail["text"]
    assert f"https://xcelsior.example/@{owner['handle']}" in mail["text"]
    assert '<html lang="fr"' in mail["html"]
    assert "en-CA" not in mail["html"]

    # Once: the request was forgotten with the notice.
    again: list[dict] = []
    _send_all(again)
    assert _to(again, renter) == []


@pytest.mark.needs_db
@needs_db
def test_asking_without_a_language_gets_english(world, client):
    owner, renter, _gpu = _free_gpu_watched_by(world, client)
    outbox: list[dict] = []
    _send_all(outbox)
    (mail,) = _to(outbox, renter)
    assert mail["subject"] == "A GPU you watched is free"
    assert f"@{owner['handle']}'s" in mail["text"]
    assert '<html lang="en"' in mail["html"]


@pytest.mark.needs_db
@needs_db
@pytest.mark.parametrize(
    "setting",
    [
        "UPDATE users SET notifications_enabled = 0 WHERE user_id = %s",
        "UPDATE users SET preferences = COALESCE(preferences, '{}'::jsonb)"
        " || '{\"gpu_free_emails\": false}'::jsonb WHERE user_id = %s",
    ],
    ids=["email-notifications-off", "these-emails-off"],
)
def test_an_account_that_turned_email_off_gets_only_the_notice(world, client, setting):
    _owner, renter, gpu = _free_gpu_watched_by(world, client)
    _sql(setting, renter["user_id"])
    outbox: list[dict] = []
    _send_all(outbox)
    assert _to(outbox, renter) == []
    from tests._pod_people import pool

    with pool().connection() as conn:
        notices = conn.execute(
            "SELECT count(*) FROM notifications WHERE user_id=%s AND entity_id=%s",
            (renter["user_id"], gpu),
        ).fetchone()[0]
    assert notices == 1


@pytest.mark.needs_db
@needs_db
def test_a_failed_email_never_undoes_the_notice(world, client):
    _owner, renter, gpu = _free_gpu_watched_by(world, client)
    outbox: list[dict] = []
    _send_all(outbox, fail=True)
    assert len(_to(outbox, renter)) == 1
    from tests._pod_people import pool

    with pool().connection() as conn:
        notices = conn.execute(
            "SELECT count(*) FROM notifications WHERE user_id=%s AND entity_id=%s",
            (renter["user_id"], gpu),
        ).fetchone()[0]
        left = conn.execute(
            "SELECT count(*) FROM gpu_free_alerts WHERE user_id=%s", (renter["user_id"],)
        ).fetchone()[0]
    assert notices == 1 and left == 0


def test_the_monitors_accounts_and_an_account_without_an_address_are_never_mailed():
    import gpu_free_emails

    assert not gpu_free_emails.wanted({"email": "synthetic-canary+abc123@example.com"})
    assert not gpu_free_emails.wanted({"email": ""})
    assert gpu_free_emails.wanted({"email": "someone@example.com"})


def test_both_languages_say_the_same_things():
    import gpu_free_emails

    assert set(gpu_free_emails.COPY) == set(gpu_free_emails.LOCALES) == {"en", "fr"}
    keys = {lang: set(copy) for lang, copy in gpu_free_emails.COPY.items()}
    assert keys["en"] == keys["fr"]
    for lang in gpu_free_emails.LOCALES:
        mail = gpu_free_emails.render(lang, handle="ada", model="RTX 4090", root="https://x.test")
        assert (
            "https://x.test/@ada" in mail.text and "https://x.test/dashboard/settings" in mail.text
        )
        assert "CAD" not in mail.text and "-CA" not in mail.html
    assert gpu_free_emails.locale_from_cookie("fr-CA") == "fr"
    assert gpu_free_emails.locale_from_cookie("de") is None
    assert gpu_free_emails.locale_of({"preferences": '{"locale": "fr"}'}) == "fr"
    assert gpu_free_emails.locale_of({}) == "en"


def test_no_test_reaches_the_mail_server(monkeypatch):
    # Without a sender handed in, the real mailer is used only when the
    # service has one configured; this environment has none.
    import scheduler

    import pod

    monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_enabled", False)
    monkeypatch.setattr(scheduler, "send_email", lambda *a, **k: pytest.fail("mail server reached"))
    pod._email_free_gpus([("someone@example.com", "en", "ada", "RTX 4090")], send=None, base_url="")
