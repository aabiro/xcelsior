"""The sample profiles admins open at /sample-profile read the platform's own facts.

Kestrel (a member's home pod) and Fennick Compute (a partner) show a profile
with nothing held back. Their hours and reviews are the sample's own, but the
ladder's targets and payout days, the badge catalog, the edit options, the pod
perks and the README badge come from where every real profile reads them, so
a sample never shows a stale copy of a rule. Only an admin at a first-party
session gets them, and no account can hold either handle.
"""

from __future__ import annotations

from urllib.parse import unquote

import pytest

pytestmark = pytest.mark.needs_db

NOW = 1_796_860_000.0


def _samples() -> dict:
    from sample_profiles import sample_profiles

    return sample_profiles(NOW)


def test_kestrel_holds_every_tier_with_the_ladders_own_targets_and_payout_days():
    from ladder import CRITERIA, PAYOUT_WEEKDAYS, PERKS, TIER_KEYS, UNLOCKS

    profile = _samples()["kestrel"]["profile"]
    steps = profile["ladder"]["steps"]
    assert [s["key"] for s in steps] == list(TIER_KEYS)
    assert [s["status"] for s in steps] == ["earned"] * (len(TIER_KEYS) - 1) + ["current"]
    for step in steps:
        key = step["key"]
        assert step["payout_weekdays"] == list(PAYOUT_WEEKDAYS[key])
        assert step["perks"] == list(PERKS[key])
        assert step["unlocks"] == {"backdrop": UNLOCKS[key][0], "frame": UNLOCKS[key][1]}
        assert all(r["met"] for r in step["requirements"])
        if key in CRITERIA:
            targets = {r["key"]: r["target"] for r in step["requirements"]}
            assert targets["days_hosted"] == CRITERIA[key].days_hosted
            assert targets["counted_jobs"] == CRITERIA[key].counted_jobs
    assert profile["tier"] == TIER_KEYS[-1]
    assert not [k for k in profile if "keep" in k or "cut" in k]


def test_both_hold_every_badge_in_the_catalog_with_its_own_rarity_and_threshold():
    from badges import CATALOG

    for world in _samples().values():
        badges = {b["key"]: b for b in world["profile"]["badges"]}
        assert list(badges) == [b.key for b in CATALOG]
        for b in CATALOG:
            assert badges[b.key]["status"] == "earned"
            assert badges[b.key]["rarity"] == b.rarity
            expected = (
                {"value": b.requirement[0], "unit": b.requirement[1]} if b.requirement else None
            )
            assert badges[b.key]["requirement"] == expected


def test_every_card_art_and_frame_is_unlocked_as_the_edit_options_decide():
    from profiles import BACKDROPS, TIERS

    for world in _samples().values():
        options = world["options"]
        assert [b["key"] for b in options["backdrops"]] == list(BACKDROPS)
        assert all(b["unlocked"] for b in options["backdrops"])
        assert [f["key"] for f in options["frames"]] == list(TIERS)
        assert all(f["unlocked"] for f in options["frames"])


def test_kestrels_rack_is_full_and_holds_the_pods_own_perks():
    from pod import BAYS_MAX, POD_LEVELS, pod_perks

    world = _samples()["kestrel"]
    pod = world["pod"]
    assert len(pod["bays"]) == BAYS_MAX and all(pod["bays"])
    assert pod["count"] == BAYS_MAX
    assert pod["level"] == POD_LEVELS[-1]
    assert pod["perks"] == pod_perks(POD_LEVELS[-1])
    assert world["pod_perks"] == {str(n): pod_perks(n) for n in (0, *POD_LEVELS)}


def test_the_readme_badge_is_the_one_the_api_draws_for_those_facts():
    from profiles import badge_svg, badge_text

    world = _samples()["kestrel"]
    profile = world["profile"]
    inline = profile["share"]["badge_inline"]
    assert inline.startswith("data:image/svg+xml;charset=utf-8,")
    models = [g["model"] for g in world["pod"]["gpus"].values()]
    top = max(sorted(set(models)), key=models.count)
    assert unquote(inline.split(",", 1)[1]) == badge_svg(*badge_text(profile, [top]))
    assert badge_text(profile, [top])[1].startswith("Zenith · ")


def test_no_account_can_hold_a_sample_handle():
    from sample_profiles import HANDLES
    from usernames import RESERVED

    assert set(HANDLES) <= RESERVED


def test_only_an_admin_gets_the_samples(monkeypatch):
    from tests._profile_world import World, client

    w = World(monkeypatch)
    try:
        person = w.person()
        admin = w.person(is_admin=1)
        assert client.get("/api/admin/profiles/sample").status_code in (401, 403)
        assert (
            client.get("/api/admin/profiles/sample", headers=person["headers"]).status_code == 403
        )
        r = client.get("/api/admin/profiles/sample", headers=admin["headers"])
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body) == {"kestrel", "fennick"}
        assert body["kestrel"]["profile"]["kind"] == "member"
        assert body["fennick"]["profile"]["kind"] == "partner"
        assert body["fennick"]["profile"]["partner"]["path"][-1]["stage"] == "core"
    finally:
        w.cleanup()
