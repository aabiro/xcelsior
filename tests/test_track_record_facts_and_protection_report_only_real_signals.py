"""Facts, live status and protection say only what a record shows.

Identity is verified only by Stripe's own check (a Connect account Stripe
enabled); payouts by that or a payable Wise destination. Component versions
come from what the host reported, and a version that was not reported is
left out. Whether the worker is reporting is the scheduler's freshness rule.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import hashlib
import time

import pytest

import track_record
from tests._track_record_world import World

pytestmark = pytest.mark.needs_db

PASSING_POSTURE = {
    "check_name": "security_posture",
    "status": "pass",
    "passed": True,
    "actual": "runc 1.2.5, nvidia_toolkit 1.17.8, nvidia_driver 560.35.03, docker 27.3.1",
}
IDENTITY = {"check_name": "gpu_identity", "status": "pass", "passed": True}


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_no_payout_account_means_nothing_is_verified(world):
    me = world.person()
    world.host(me, admitted_days_ago=30)
    facts = world.cursor_call(track_record.profile_facts, me, now=world.now)
    assert (facts["identity_verified"], facts["payouts_verified"]) == (False, False)
    assert facts["location"] == {
        "country": "CA",
        "subdivision": "ON",
        "subdivision_name": "Ontario",
    }
    assert facts["joined_at"] == time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(world.now - world.now % 86400 - 30 * 86400)
    )


def test_a_stripe_account_stripe_enabled_verifies_identity_and_payouts(world):
    me = world.person()
    world.provider_account(me)  # status active, with a connected account
    world.host(me, admitted_days_ago=30)
    facts = world.cursor_call(track_record.profile_facts, me, now=world.now)
    assert (facts["identity_verified"], facts["payouts_verified"]) == (True, True)


def test_a_payable_wise_destination_verifies_payouts_only(world):
    me = world.person()
    world.provider_account(me)
    world.sql(
        "UPDATE provider_accounts SET status = 'pending' WHERE provider_id = %s",
        (me["provider_id"],),
    )
    world.sql(
        """INSERT INTO provider_wise_recipients (provider_id, wise_recipient_id, target_currency,
               recipient_type, display_hint, fingerprint, status, payouts_enabled_after,
               updated_by)
           VALUES (%s, 1, 'CAD', 'email', 'a***', %s, 'active', now() - interval '1 day', 'test')""",
        (me["provider_id"], hashlib.sha256(world.tag.encode()).hexdigest()),
    )
    world.host(me, admitted_days_ago=30)
    facts = world.cursor_call(track_record.profile_facts, me, now=world.now)
    assert (facts["identity_verified"], facts["payouts_verified"]) == (False, True)


def test_gpus_count_as_verified_only_on_a_current_verification(world):
    me = world.person()
    fresh, stale = world.host(me, admitted_days_ago=30), world.host(me, admitted_days_ago=30)
    world.gpu(fresh), world.gpu(fresh), world.gpu(stale)
    world.verified(fresh, checks=[PASSING_POSTURE, IDENTITY])
    world.verified(stale, checks=[PASSING_POSTURE, IDENTITY], checked_ago=10 * 86400)
    facts = world.cursor_call(track_record.profile_facts, me, now=world.now)
    assert (facts["gpus_verified"], facts["gpus_total"]) == (2, 3)


def test_protection_shows_the_versions_the_host_reported_and_no_others(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=30)
    world.gpu(host)
    world.verified(host, checks=[PASSING_POSTURE, IDENTITY])
    layers = {
        layer["key"]: layer
        for layer in world.cursor_call(track_record.protection_of, me, now=world.now)["layers"]
    }
    assert layers["hardware"]["status"] == "ok"
    assert layers["hardware"]["evidence"] == {"gpus_matched": 1}
    assert layers["stack"]["status"] == "ok"
    assert layers["stack"]["evidence"] == {
        "runc": "1.2.5",
        "container_toolkit": "1.17.8",
        "container_toolkit_required": "1.17.8",
        "driver": "560.35.03",
        "docker": "27.3.1",
    }
    assert layers["worker"]["status"] == "unknown"  # the host reported no agent hash
    assert [layers[k]["status"] for k in ("container", "volumes")] == ["ok", "ok"]

    world.sql(
        "UPDATE host_verifications SET checks = %s::jsonb WHERE host_id = %s",
        (
            '[{"check_name": "security_posture", "status": "pass", "passed": true,'
            ' "actual": "All checks passed"}]',
            host,
        ),
    )
    layers = {
        layer["key"]: layer
        for layer in world.cursor_call(track_record.protection_of, me, now=world.now)["layers"]
    }
    assert layers["stack"]["evidence"] == {}


def test_an_account_without_hosts_has_no_status_and_no_protection(world):
    me = world.person()
    assert world.cursor_call(track_record.host_status, me, now=world.now) is None
    assert world.cursor_call(track_record.protection_of, me, now=world.now) is None


def test_status_is_online_while_the_worker_reports_and_held_when_a_check_is_due(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=30)
    world.gpu(host)
    world.verified(host, checks=[PASSING_POSTURE, IDENTITY])
    world.seen(host, 30)
    status = world.cursor_call(track_record.host_status, me, now=world.now)
    assert (status["online"], status["hold"], status["free_gpus"]) == (True, False, 1)

    world.seen(host, 3600)
    world.sql(
        "UPDATE host_verifications SET checks = %s::jsonb WHERE host_id = %s",
        ('[{"check_name": "security_posture", "status": "fail", "passed": false}]', host),
    )
    status = world.cursor_call(track_record.host_status, me, now=world.now)
    assert (status["online"], status["hold"], status["free_gpus"]) == (False, True, 0)


def test_a_profile_names_the_region_a_host_is_in_for_any_country():
    from track_record import _subdivision_name

    assert _subdivision_name("US", "TX") == "Texas"
    assert _subdivision_name("DE", "BY") == "Bayern"
    assert _subdivision_name("BR", "SP") == "São Paulo"
    assert _subdivision_name("IN", "KA") == "Karnātaka"
    assert _subdivision_name("XX", "ZZ") is None
    assert _subdivision_name("US", None) is None
