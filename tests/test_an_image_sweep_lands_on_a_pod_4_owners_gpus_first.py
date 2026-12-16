"""Pod 4's perk: an image sweep lands on a Pod 4 owner's GPUs first, all else equal.

A host owner whose pod holds four racked GPUs on verified hosts gets an image
sweep's members before another owner's host. It is a preference, never a
filter: it reorders candidates every constraint already admitted, and only
between candidates of equal score and equal price, so a cheaper host (or one
ranked higher on packing or reliability) still wins and no renter pays more.
A sweep member is known from the moment it is queued, because the sweep
records each member's job id before submitting it.
"""

from __future__ import annotations

import json
import time
import uuid

import pytest

from control_plane.scheduler.pod_preference import pod_first
from control_plane.scheduler.scoring import ScoreBreakdown, deterministic_tie_break, score_host
from tests._db_helpers import postgres_is_reachable

needs_db = pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL")


def _host(host_id: str, cost: float, free_vram_gb: float = 24.0) -> dict:
    return {
        "host_id": host_id,
        "cost_per_hour": cost,
        "free_vram_gb": free_vram_gb,
        "inventory_generation": 1,
    }


def _ranked(job: dict, hosts: list[dict]) -> list[ScoreBreakdown]:
    from control_plane.scheduler.scoring import rank_candidates

    return rank_candidates(job, hosts)


# ── The ordering rule ──────────────────────────────────────────────────


def test_a_pod_4_host_wins_a_tie_whichever_way_the_hash_falls():
    hosts = [_host("h-plain", 0.40), _host("h-pod", 0.40)]
    by_id = {h["host_id"]: h for h in hosts}
    for n in range(20):
        job = {"job_id": f"swp-tie-m{n}", "vram_needed_gb": 8}
        ranked = _ranked(job, hosts)
        assert ranked[0].total == ranked[1].total
        assert [c.host_id for c in pod_first(ranked, by_id, {"h-pod"})][0] == "h-pod"


def test_a_cheaper_host_without_a_pod_still_wins():
    hosts = [_host("h-plain", 0.30), _host("h-pod", 0.45)]
    by_id = {h["host_id"]: h for h in hosts}
    job = {"job_id": "swp-cheap-m0", "vram_needed_gb": 8, "max_price_per_hour": 1.0}
    ranked = _ranked(job, hosts)
    assert [c.host_id for c in pod_first(ranked, by_id, {"h-pod"})] == ["h-plain", "h-pod"]


def test_an_equal_score_at_a_higher_price_is_not_a_tie():
    # Two hosts the score cannot tell apart, the pod host asking more: the
    # renter must not pay more for the perk.
    plain = ScoreBreakdown(host_id="h-plain", total=5000, tie_break=1)
    pod = ScoreBreakdown(host_id="h-pod", total=5000, tie_break=2)
    by_id = {"h-plain": _host("h-plain", 0.40), "h-pod": _host("h-pod", 0.41)}
    assert [c.host_id for c in pod_first([pod, plain], by_id, {"h-pod"})] == [
        "h-plain",
        "h-pod",
    ]


def test_a_host_the_score_ranks_higher_keeps_its_place():
    # Same price, but the plain host fits the request more tightly.
    hosts = [_host("h-plain", 0.40, free_vram_gb=8.0), _host("h-pod", 0.40, free_vram_gb=48.0)]
    by_id = {h["host_id"]: h for h in hosts}
    job = {"job_id": "swp-pack-m0", "vram_needed_gb": 8}
    ranked = _ranked(job, hosts)
    assert ranked[0].host_id == "h-plain" and ranked[0].total > ranked[1].total
    assert [c.host_id for c in pod_first(ranked, by_id, {"h-pod"})] == ["h-plain", "h-pod"]


def test_it_only_reorders_the_candidates_it_was_given():
    hosts = [_host(f"h-{n}", 0.40) for n in range(5)]
    by_id = {h["host_id"]: h for h in hosts}
    ranked = _ranked({"job_id": "swp-perm-m0", "vram_needed_gb": 8}, hosts)
    out = pod_first(ranked, by_id, {"h-3", "h-not-a-candidate"})
    assert sorted(c.host_id for c in out) == sorted(c.host_id for c in ranked)
    assert out[0].host_id == "h-3"


def test_the_perk_never_blocks_a_placement(monkeypatch):
    import control_plane.db as cp_db
    from control_plane.scheduler import pod_preference

    def broken(*args, **kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(cp_db, "run_transaction", broken)
    hosts = [_host("h-a", 0.40), _host("h-b", 0.40)]
    ranked = _ranked({"job_id": "swp-open-m0", "vram_needed_gb": 8}, hosts)
    assert pod_preference.apply("swp-open-m0", ranked, {h["host_id"]: h for h in hosts}) == ranked


def test_the_levels_come_from_one_place():
    import pod

    assert pod.SWEEPS_FIRST_LEVEL == pod.POD_LEVELS[1] == 4
    assert pod.pod_perks(0) == []
    assert pod.pod_perks(2) == ["pod_tag"]
    assert pod.pod_perks(4) == ["pod_tag", "sweeps_first"]
    assert pod.pod_perks(8) == ["pod_tag", "sweeps_first", "holo_frame"]


# ── Through the scheduler ──────────────────────────────────────────────


@pytest.fixture
def world():
    from tests._pod_people import World

    import pod

    pod.clear_cache()
    w = World()
    yield w
    w.clean()
    with _pool().connection() as conn:
        sweeps = getattr(w, "sweeps", [])
        conn.execute("DELETE FROM image_sweeps WHERE sweep_id = ANY(%s)", (sweeps,))
        conn.commit()
    pod.clear_cache()


def _pool():
    from tests._pod_people import pool

    return pool()


def _sweep(world, owner: str) -> str:
    """An opened sweep (its row and no members yet); returns its id."""
    sweep_id = f"swp-{uuid.uuid4().hex[:12]}"
    with _pool().connection() as conn:
        conn.execute(
            """INSERT INTO image_sweeps (sweep_id, tenant_id, owner_id, image_id, image_digest,
                                         requested_count, state)
               VALUES (%s, %s, %s, 'img-pod-first', %s, 8, 'launching')""",
            (sweep_id, owner, owner, "reg.example/o/img@sha256:" + "b" * 64),
        )
        conn.commit()
    world.sweeps = [*getattr(world, "sweeps", []), sweep_id]
    return sweep_id


def _queue(world, job_id: str, model: str, renter: str, *, member_of: str | None = None) -> None:
    from control_plane.image_sweeps import member_job_id
    from tests._db_helpers import quote_test_launch
    from tests.native_jobs import admit_fixture_job

    # A renter's launch is quoted its GPU's published rate and funded.
    quote = quote_test_launch(model, owner=renter, job_id=job_id)
    with _pool().connection() as conn:
        if member_of:
            index = int(job_id.rsplit("-m", 1)[1])
            assert member_job_id(member_of, index) == job_id
            conn.execute(
                """INSERT INTO image_sweep_members (sweep_id, member_index, tenant_id, job_id)
                   VALUES (%s, %s, %s, %s)""",
                (member_of, index, renter, job_id),
            )
        conn.execute(
            """INSERT INTO jobs (job_id, status, priority, submitted_at, payload, owner_id,
                                 phase, desired_state, queued_at, effective_priority)
               VALUES (%s, 'queued', 0, %s, %s, %s, 'pending', 'running', now(), 0)""",
            (
                job_id,
                time.time(),
                json.dumps(
                    {"name": job_id, "gpu_model": model.lower(), "service_tier_quote": quote}
                ),
                renter,
            ),
        )
        admit_fixture_job(conn, job_id)
        conn.commit()
    world.jobs.append(job_id)


def _place(job_id: str, model: str, host_ids: list[str]) -> str:
    from control_plane.scheduler.config import SchedulerConfig, SchedulerMode
    from control_plane.scheduler.service import SchedulerService

    cfg = SchedulerConfig(
        mode=SchedulerMode.CANARY,
        replica_id=f"pod-first-{uuid.uuid4().hex[:8]}",
        canary_gpu_models=frozenset({model.lower()}),
        canary_host_ids=frozenset(h.lower() for h in host_ids),
    )
    report = SchedulerService(cfg).tick()
    placed = {r.job_id: r.host_id for r in report.placements}
    assert job_id in placed, report
    return placed[job_id]


def _generation(host_id: str) -> int:
    with _pool().connection() as conn:
        row = conn.execute(
            "SELECT inventory_generation FROM hosts WHERE host_id=%s", (host_id,)
        ).fetchone()
    return int(row[0] or 0)


def _member_the_hash_hands_to(sweep_id: str, loser: str, winner: str) -> str:
    """A member id whose tie-break puts ``winner`` ahead of ``loser`` without the perk."""
    for index in range(64):
        job_id = f"{sweep_id}-m{index}"
        if deterministic_tie_break(job_id, winner, _generation(winner)) > deterministic_tie_break(
            job_id, loser, _generation(loser)
        ):
            return job_id
    raise AssertionError("no member index favours the plain host")


@pytest.mark.needs_db
@needs_db
def test_a_sweep_member_lands_on_the_pod_4_owners_host(world):
    import pod

    model = f"NVIDIA GeForce RTX 4090 pod-first-{uuid.uuid4().hex[:6]}"
    pod_owner, plain_owner, renter = world.person(), world.person(), world.person()
    pod_host, pod_gpus = world.host(pod_owner, gpus=4, model=model)
    world.rack(pod_owner, dict(enumerate(pod_gpus)))
    plain_host, _ = world.host(plain_owner, gpus=4, model=model)
    with pod.cursor() as cur:
        assert pod.owner_pod_level(cur, pod_owner["user_id"]) == 4
        assert pod.owner_pod_level(cur, plain_owner["user_id"]) == 0

    sweep_id = _sweep(world, renter["user_id"])
    job_id = _member_the_hash_hands_to(sweep_id, loser=pod_host, winner=plain_host)
    _queue(world, job_id, model, renter["user_id"], member_of=sweep_id)
    assert _place(job_id, model, [pod_host, plain_host]) == pod_host


@pytest.mark.needs_db
@needs_db
def test_a_job_that_is_not_a_sweep_member_is_placed_as_before(world):
    model = f"NVIDIA GeForce RTX 4090 pod-plain-{uuid.uuid4().hex[:6]}"
    pod_owner, plain_owner, renter = world.person(), world.person(), world.person()
    pod_host, pod_gpus = world.host(pod_owner, gpus=4, model=model)
    world.rack(pod_owner, dict(enumerate(pod_gpus)))
    plain_host, _ = world.host(plain_owner, gpus=4, model=model)
    job_id = _member_the_hash_hands_to(
        f"job-{uuid.uuid4().hex[:8]}", loser=pod_host, winner=plain_host
    )
    _queue(world, job_id, model, renter["user_id"])
    assert _place(job_id, model, [pod_host, plain_host]) == plain_host


@pytest.mark.needs_db
@needs_db
def test_a_pod_4_host_that_cannot_take_the_job_is_never_chosen(world):
    model = f"NVIDIA GeForce RTX 4090 pod-fits-{uuid.uuid4().hex[:6]}"
    pod_owner, plain_owner, renter = world.person(), world.person(), world.person()
    # The pod owner's GPUs are another model: the filter refuses them, and the
    # perk cannot bring them back.
    pod_host, pod_gpus = world.host(pod_owner, gpus=4, model=f"NVIDIA A100 {model[-16:]}-x")
    world.rack(pod_owner, dict(enumerate(pod_gpus)))
    plain_host, _ = world.host(plain_owner, gpus=1, model=model)
    sweep_id = _sweep(world, renter["user_id"])
    job_id = f"{sweep_id}-m0"
    _queue(world, job_id, model, renter["user_id"], member_of=sweep_id)
    assert _place(job_id, model, [pod_host, plain_host]) == plain_host


@pytest.mark.needs_db
@needs_db
def test_a_sweep_records_its_members_job_ids_before_any_launch():
    from control_plane.image_sweeps import launch_sweep, member_job_id, open_sweep
    from db import _get_pg_pool

    image_id = f"img-{uuid.uuid4().hex[:12]}"
    owner = f"owner-{uuid.uuid4().hex[:8]}"
    digest = "reg.example/o/img@sha256:" + "c" * 64
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO user_images (image_id, owner_id, name, tag, image_ref, image_digest,
                                        status, created_at, deleted_at)
               VALUES (%s, %s, 'pod-first', 'v1', 'reg.example/o/img:v1', %s, 'ready', 0, 0)""",
            (image_id, owner, digest),
        )
        conn.commit()
    try:
        with _get_pg_pool().connection() as conn:
            opened = open_sweep(conn, tenant_id=owner, owner_id=owner, image_id=image_id, count=2)
            conn.commit()

        seen: list[bool] = []

        def launch(image_digest: str, index: int) -> dict:
            job_id = member_job_id(opened.sweep_id, index)
            # Another connection (the scheduler's) already sees the member.
            with _get_pg_pool().connection() as other:
                from control_plane.image_sweeps import is_sweep_member

                seen.append(is_sweep_member(other, job_id))
            return {"job_id": job_id, "host_id": "h-1"}

        with _get_pg_pool().connection() as conn:
            sweep = launch_sweep(conn, opened, launch)
            conn.commit()
        assert seen == [True, True]
        assert [m.job_id for m in sweep.members] == [
            f"{opened.sweep_id}-m0",
            f"{opened.sweep_id}-m1",
        ]
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM image_sweeps WHERE image_id = %s", (image_id,))
            conn.execute("DELETE FROM user_images WHERE image_id = %s", (image_id,))
            conn.commit()


def test_score_host_is_what_the_tie_is_judged_on():
    # The rule reads the scheduler's own score; equal inputs give equal totals.
    job = {"job_id": "swp-x-m0", "vram_needed_gb": 8}
    assert score_host(job, _host("a", 0.4)).total == score_host(job, _host("b", 0.4)).total
