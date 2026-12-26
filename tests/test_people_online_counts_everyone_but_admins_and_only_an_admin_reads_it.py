"""The admin overview says how many people have the site open.

Every visitor counts, signed in or not. The admin reading the figure, the
synthetic monitor and crawlers do not. Nobody but an admin can read it, and a
figure that cannot be read is unavailable, not zero.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

import site_presence
from api import app
from routes import presence

CHROME = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/143.0 Safari/537.36"
FIREFOX = "Mozilla/5.0 (X11; Linux x86_64; rv:146.0) Gecko/20100101 Firefox/146.0"


class _Pipe:
    def __init__(self, store):
        self.store, self.calls = store, []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return self

        return queue

    def execute(self):
        return [getattr(self.store, "do_" + n)(*a, **k) for n, a, k in self.calls]


class _Store:
    """The five Redis commands the count uses."""

    def __init__(self):
        self.values, self.sets, self.ttls = {}, {}, {}

    def set(self, key, value, *, nx, ex):
        self.values.setdefault(key, value)
        self.ttls[key] = ex

    def get(self, key):
        return self.values.get(key)

    def pipeline(self, transaction):
        assert transaction, "the entry and its expiry are written together"
        return _Pipe(self)

    def do_zadd(self, key, members):
        self.sets.setdefault(key, {}).update(members)

    def do_expire(self, key, seconds):
        self.ttls[key] = seconds

    def do_zremrangebyscore(self, key, _low, high):
        kept = {m: at for m, at in self.sets.get(key, {}).items() if at > high}
        self.sets[key] = kept

    def do_zcard(self, key):
        return len(self.sets.get(key, {}))


@pytest.fixture
def store(monkeypatch):
    """A real Redis when XCELSIOR_TEST_PRESENCE_REDIS_URL names one, else a stand-in."""
    monkeypatch.setenv("XCELSIOR_ENV", f"test-{uuid.uuid4().hex[:8]}")
    url = os.environ.get("XCELSIOR_TEST_PRESENCE_REDIS_URL")
    if url:
        import redis

        made = redis.from_url(url, decode_responses=True)
    else:
        made = _Store()
    monkeypatch.setattr(site_presence, "_client", made)
    return made


@pytest.fixture
def client():
    return TestClient(app)


def _as(monkeypatch, user):
    monkeypatch.setattr(presence, "_get_current_user", lambda _request: user)


def _beat(client, agent=CHROME):
    answer = client.post("/api/presence/beat", headers={"User-Agent": agent})
    assert answer.status_code == 204
    assert answer.content == b""


def _master() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def test_a_signed_out_visitor_counts_once_however_often_the_page_reports(client, store):
    _beat(client)
    _beat(client)
    assert site_presence.online() == 1
    _beat(client, FIREFOX)
    assert site_presence.online() == 2


def test_a_signed_in_person_on_two_devices_is_one_person(client, store, monkeypatch):
    _as(monkeypatch, {"user_id": "u-1", "email": "ada@example.com", "role": "submitter"})
    _beat(client, CHROME)
    _beat(client, FIREFOX)
    assert site_presence.online() == 1


@pytest.mark.parametrize(
    "user",
    [
        {"user_id": "boss", "email": "boss@example.com", "is_admin": 1},
        {"user_id": "boss", "email": "boss@example.com", "role": "admin"},
        {"user_id": "audit", "email": "site-audit@xcelsior.ca", "role": "submitter"},
    ],
)
def test_an_admin_and_the_monitor_are_not_in_the_count(client, store, monkeypatch, user):
    _as(monkeypatch, user)
    _beat(client)
    assert site_presence.online() == 0


@pytest.mark.parametrize(
    "agent",
    [
        "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
        "Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/143.0 Safari/537.36",
        "XcelsiorSyntheticMonitor/1.0",
        "",
    ],
)
def test_a_machine_is_not_a_person(client, store, agent):
    _beat(client, agent)
    assert site_presence.online() == 0


def test_a_person_who_leaves_drops_out(client, store, monkeypatch):
    _beat(client)
    later = site_presence.time.time() + site_presence.ONLINE_SECONDS + 1
    monkeypatch.setattr(site_presence.time, "time", lambda: later)
    assert site_presence.online() == 0


def test_only_an_admin_reads_the_count(client, store, monkeypatch):
    import routes._deps as deps

    # Outside production the suite answers as an admin when nobody is signed in.
    monkeypatch.setattr(deps, "AUTH_REQUIRED", True)
    _beat(client)
    assert client.get("/api/admin/online").status_code == 401

    customer = {"user_id": "u-1", "email": "ada@example.com", "role": "submitter"}
    with monkeypatch.context() as patch:
        patch.setattr(deps, "_get_current_user", lambda _request: customer)
        assert client.get("/api/admin/online").status_code == 403

    answer = client.get("/api/admin/online", headers=_master())
    assert answer.status_code == 200
    assert answer.json()["online"] == 1


def test_a_count_that_cannot_be_read_is_unavailable_and_not_zero(client, monkeypatch):
    class Down:
        def __getattr__(self, _name):
            raise ConnectionError("down")

    monkeypatch.setattr(site_presence, "_client", Down())
    monkeypatch.setattr(site_presence, "_retry_at", 0.0)
    _beat(client)
    body = client.get("/api/admin/online", headers=_master()).json()
    assert body["status"] == "unavailable"
    assert body["online"] is None


def test_what_is_kept_names_nobody(client, store, monkeypatch):
    _as(monkeypatch, {"user_id": "u-secret", "email": "ada@example.com"})
    _beat(client)
    key = site_presence.cache_key("presence", "site")
    members = store.sets[key] if isinstance(store, _Store) else store.zrange(key, 0, -1)
    assert members
    for member in members:
        assert len(member) == 64 and "secret" not in member
    ttl = store.ttls[key] if isinstance(store, _Store) else store.ttl(key)
    assert 0 < ttl <= 120
