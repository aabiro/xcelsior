"""A review is one renter's word on one ended job they ran on this person's hosts.

Only the renter whose job it was may review it, once, after it ran at least
ten minutes and within ninety days of its end; a host never reviews their
own hosts. Praise is counted per tag and there is no average or score
anywhere. A hidden review never shows. An author is named only when their
own profile is public, and the host has one reply per review.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def _post(handle: str, person: dict, job_id: str, **body):
    payload = {"job_id": job_id, "stars": 5, "tags": [], "body": "", **body}
    return client.post(f"/api/profiles/{handle}/reviews", json=payload, headers=person["headers"])


def _code(r) -> str:
    return r.json()["error"]["code"]


@pytest.fixture
def stage(world):
    host = world.person(public=True, name="Host Person")
    host_id = world.host(host, gpu_model="RTX 4090")
    renter = world.person(public=True, name="Renter Person")
    return world, host, host_id, renter


def test_a_renter_reviews_their_ended_job_and_the_host_is_told(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id, seconds=3600)
    page = client.get(f"/api/profiles/{host['handle']}/reviews", headers=renter["headers"]).json()
    assert page["eligibility"]["job_id"] == job
    assert page["eligibility"]["gpu_model"] == "RTX 4090"
    assert page["eligibility"]["job_seconds"] == 3600

    r = _post(host["handle"], renter, job, stars=4, tags=["uptime", "value"], body="Ran clean.")
    assert r.status_code == 200, r.text
    review = r.json()
    assert review["stars"] == 4
    assert review["tags"] == ["uptime", "value"]
    assert review["mine"] is True
    assert review["author"]["handle"] == renter["handle"]

    notices = world.sql(
        """
        SELECT action_url, entity_type, entity_id FROM notifications
         WHERE user_id = %(u)s AND entity_type = 'host_review'
        """,
        {"u": host["user_id"]},
    )
    assert notices == [
        {
            "action_url": f"/@{host['handle']}#reviews",
            "entity_type": "host_review",
            "entity_id": str(review["id"]),
        }
    ]
    after = client.get(f"/api/profiles/{host['handle']}/reviews", headers=renter["headers"]).json()
    assert after["eligibility"] is None


def test_a_job_shorter_than_ten_minutes_cannot_be_reviewed(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id, seconds=599)
    r = _post(host["handle"], renter, job)
    assert r.status_code == 403 and _code(r) == "not_eligible"


def test_someone_elses_job_cannot_be_reviewed(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id)
    stranger = world.person()
    r = _post(host["handle"], stranger, job)
    assert r.status_code == 403 and _code(r) == "not_eligible"


def test_a_job_that_ended_more_than_ninety_days_ago_cannot_be_reviewed(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id, ended_ago=timedelta(days=91))
    r = _post(host["handle"], renter, job)
    assert r.status_code == 403 and _code(r) == "not_eligible"


def test_a_job_still_running_cannot_be_reviewed(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id, phase="running")
    r = _post(host["handle"], renter, job)
    assert r.status_code == 403 and _code(r) == "not_eligible"


def test_a_job_is_reviewed_once(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id)
    assert _post(host["handle"], renter, job).status_code == 200
    r = _post(host["handle"], renter, job)
    assert r.status_code == 409 and _code(r) == "already_reviewed"


def test_a_job_run_under_the_renters_user_id_is_theirs_too(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id, owner_id=renter["user_id"])
    assert _post(host["handle"], renter, job).status_code == 200


def test_a_host_does_not_review_their_own_hosts(stage):
    world, host, host_id, _ = stage
    job = world.job(host, host_id, owner_id=host["customer_id"])
    r = _post(host["handle"], host, job)
    assert r.status_code == 403 and _code(r) == "own_profile"


def test_reviewing_needs_a_session(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id)
    r = client.post(
        f"/api/profiles/{host['handle']}/reviews", json={"job_id": job, "stars": 5, "tags": []}
    )
    assert r.status_code == 401


def test_an_unknown_tag_or_star_count_is_refused(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id)
    r = _post(host["handle"], renter, job, tags=["friendly"])
    assert r.status_code == 422 and _code(r) == "invalid_tags"
    assert _post(host["handle"], renter, job, stars=6).status_code == 422


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        out = set(value)
        for v in value.values():
            out |= _keys(v)
        return out
    if isinstance(value, list):
        out: set[str] = set()
        for v in value:
            out |= _keys(v)
        return out
    return set()


def test_praise_is_counted_per_tag_and_nothing_is_averaged(stage):
    world, host, host_id, renter = stage
    other = world.person()
    a = world.job(renter, host_id)
    b = world.job(other, host_id)
    assert _post(host["handle"], renter, a, stars=5, tags=["uptime", "speed"]).status_code == 200
    assert _post(host["handle"], other, b, stars=2, tags=["uptime"]).status_code == 200
    page = client.get(f"/api/profiles/{host['handle']}/reviews").json()
    assert page["count"] == 2
    assert page["praise"] == {"uptime": 2, "speed": 1, "card_choice": 0, "value": 0}
    assert page["models"] == ["RTX 4090"]
    profile = client.get(f"/api/profiles/{host['handle']}").json()
    for payload in (page, profile):
        keys = {k.lower() for k in _keys(payload)}
        assert not {k for k in keys if "average" in k or "avg" in k or "score" in k}
        assert "rating" not in keys and "mean" not in keys


def test_a_hidden_review_never_shows(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id)
    review = _post(host["handle"], renter, job, tags=["value"]).json()
    world.sql(
        "UPDATE host_reviews SET hidden_at = now() WHERE review_id = %(r)s", {"r": review["id"]}
    )
    page = client.get(f"/api/profiles/{host['handle']}/reviews").json()
    assert page["count"] == 0
    assert page["items"] == []
    assert page["praise"]["value"] == 0
    assert page["models"] == []
    r = client.put(
        f"/api/profiles/me/reviews/{review['id']}/reply",
        json={"reply": "Thanks"},
        headers=host["headers"],
    )
    assert r.status_code == 404


def test_an_author_without_a_public_profile_shows_as_a_renter(stage):
    world, host, host_id, _ = stage
    quiet = world.person(public=False, name="Quiet Person")
    job = world.job(quiet, host_id)
    assert _post(host["handle"], quiet, job).status_code == 200
    item = client.get(f"/api/profiles/{host['handle']}/reviews").json()["items"][0]
    assert item["author"] == {"handle": None, "display_name": "Renter", "avatar_url": None}
    assert item["mine"] is False
    assert "Quiet Person" not in str(item)


def test_reviews_of_a_private_profile_are_not_found(world):
    host = world.person(public=False)
    assert client.get(f"/api/profiles/{host['handle']}/reviews").status_code == 404


def test_the_host_has_one_reply_that_editing_replaces(stage):
    world, host, host_id, renter = stage
    job = world.job(renter, host_id)
    review = _post(host["handle"], renter, job).json()
    url = f"/api/profiles/me/reviews/{review['id']}/reply"
    assert (
        client.put(url, json={"reply": "Thank you"}, headers=renter["headers"]).status_code == 404
    )
    r = client.put(url, json={"reply": "Thank you"}, headers=host["headers"])
    assert r.status_code == 200, r.text
    assert r.json()["reply"] == "Thank you" and r.json()["replied_at"]
    r = client.put(url, json={"reply": "Thanks again"}, headers=host["headers"])
    assert r.json()["reply"] == "Thanks again"
    r = client.put(url, json={"reply": "  "}, headers=host["headers"])
    assert r.json()["reply"] is None and r.json()["replied_at"] is None


def test_reviews_page_newest_first_and_filter_by_model(stage, monkeypatch):
    import profiles

    world, host, host_id, renter = stage
    other_host = world.host(host, gpu_model="RTX 3060")
    monkeypatch.setattr(profiles, "REVIEWS_PAGE_SIZE", 2)
    posted = []
    for hid in (host_id, host_id, other_host):
        job = world.job(renter, hid)
        posted.append(_post(host["handle"], renter, job).json()["id"])
    first = client.get(f"/api/profiles/{host['handle']}/reviews").json()
    assert [i["id"] for i in first["items"]] == posted[::-1][:2]
    assert first["next_cursor"]
    rest = client.get(
        f"/api/profiles/{host['handle']}/reviews", params={"cursor": first["next_cursor"]}
    ).json()
    assert [i["id"] for i in rest["items"]] == [posted[0]]
    assert rest["next_cursor"] is None
    only = client.get(f"/api/profiles/{host['handle']}/reviews", params={"model": "RTX 3060"})
    assert [i["id"] for i in only.json()["items"]] == [posted[2]]
    bad = client.get(f"/api/profiles/{host['handle']}/reviews", params={"cursor": "x"})
    assert bad.status_code == 400
