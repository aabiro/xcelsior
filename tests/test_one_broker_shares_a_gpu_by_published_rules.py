"""One broker owns a shared GPU: provider work and Xcelsior work lease it by the
rules in api/docs/shared-gpu-scheduler.md, and neither side starves silently."""

import os
import threading

import pytest

import gpu_broker
from gpu_broker import (
    GRANTED,
    OVERDUE,
    PROVIDER,
    WAITING,
    XCELSIOR,
    YIELDING,
    BrokerError,
    BrokerServer,
    GpuBroker,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def broker(clock):
    # A 12 GB card, the shared host's size.
    return GpuBroker(12288, clock=clock)


def kinds(actions):
    return [(a.kind, a.holder) for a in actions]


def test_work_that_fits_is_granted_at_once(broker):
    render = broker.request("render", "batch", 4000)
    serverless = broker.request("vllm", "interactive", 7000, side=XCELSIOR)
    actions = broker.tick()
    assert ("grant", "render") in kinds(actions) and ("grant", "vllm") in kinds(actions)
    assert render.state == GRANTED and serverless.state == GRANTED


def test_reservations_are_capped_so_resident_services_cannot_take_the_card(broker):
    broker.reserve("inference-service", 2200)
    broker.reserve("mps", 100)
    with pytest.raises(BrokerError, match="cap"):
        broker.reserve("another", 2000)
    assert broker.claimable_vram_mb() == 12288 - 2300


def test_a_request_larger_than_the_card_after_reservations_is_refused(broker):
    broker.reserve("inference-service", 2200)
    with pytest.raises(BrokerError, match="can ever give"):
        broker.request("renter", "committed", 12288, side=XCELSIOR, exclusive=True)


def test_a_renter_instance_is_exclusive_of_provider_work_but_not_of_reservations(broker):
    broker.reserve("inference-service", 2200)
    render = broker.request("render", "batch", 3000)
    broker.tick()
    instance = broker.request("renter", "committed", 9000, side=XCELSIOR, exclusive=True)
    actions = broker.tick()
    assert ("yield", "render") in kinds(actions)
    assert instance.state == WAITING and render.state == YIELDING
    broker.release(render.lease_id)
    broker.tick()
    assert instance.state == GRANTED
    # While it runs, provider work waits rather than sharing the renter's card.
    later = broker.request("render-2", "batch", 500)
    broker.tick()
    assert later.state == WAITING


def test_a_committed_instance_is_never_asked_to_yield_for_provider_work(broker, clock):
    instance = broker.request("renter", "committed", 9000, side=XCELSIOR, exclusive=True)
    broker.tick()
    render = broker.request("render", "batch", 4000)
    for _ in range(10):
        clock.advance(600)
        actions = broker.tick()
        assert ("yield", "renter") not in kinds(actions)
    assert instance.state == GRANTED and render.state == WAITING


def test_draining_stops_new_instances_and_lets_provider_work_in(broker):
    broker.set_draining(True)
    instance = broker.request("renter", "committed", 9000, side=XCELSIOR, exclusive=True)
    render = broker.request("render", "batch", 4000)
    broker.tick()
    assert instance.state == WAITING and render.state == GRANTED
    assert broker.host_workloads()["draining"] is True


def test_serverless_preempts_batch_newest_first_and_only_as_much_as_it_needs(broker):
    old = broker.request("render-old", "batch", 5000)
    broker.tick()
    new = broker.request("render-new", "batch", 5000)
    broker.tick()
    vllm = broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    actions = broker.tick()
    assert ("yield", "render-new") in kinds(actions)
    assert ("yield", "render-old") not in kinds(actions)
    assert old.state == GRANTED and new.state == YIELDING and vllm.state == WAITING
    broker.release(new.lease_id)
    broker.tick()
    assert vllm.state == GRANTED


def test_waiting_batch_work_ages_past_an_idle_serverless_hold(broker, clock):
    vllm = broker.request("vllm", "interactive", 9000, side=XCELSIOR)
    broker.tick()
    render = broker.request("render", "batch", 6000)
    broker.tick()
    assert render.state == WAITING and vllm.state == GRANTED
    clock.advance(600)
    actions = broker.tick()
    # Rank 1 + one aging step = 2: equal to interactive, not above it, so no yield yet.
    assert ("yield", "vllm") not in kinds(actions)
    assert ("starving", "render") in kinds(actions)
    clock.advance(600)
    actions = broker.tick()
    # Aging stops at interactive: a batch job never preempts serverless by waiting.
    assert ("yield", "vllm") not in kinds(actions)
    assert broker.effective_rank(render) == 2


def test_waiting_spot_ages_into_a_batch_preemption(broker, clock):
    render = broker.request("render", "batch", 9000)
    broker.tick()
    spot = broker.request("spot-job", "spot", 9000, side=XCELSIOR)
    broker.tick()
    clock.advance(1200)
    actions = broker.tick()
    assert broker.effective_rank(spot) == 2
    assert ("yield", "render") in kinds(actions)


def test_past_its_hold_a_batch_lease_keeps_an_idle_card_and_yields_to_the_next_render(
    broker, clock
):
    render = broker.request("render", "batch", 9000)
    broker.tick()
    clock.advance(5400)
    assert broker.tick() == [] and render.state == GRANTED
    broker.request("render-2", "batch", 9000)
    actions = broker.tick()
    assert ("yield", "render") in kinds(actions)
    assert broker.should_yield(render.lease_id)


def test_two_renders_do_not_take_turns_every_aging_step(broker, clock):
    first = broker.request("render-1", "batch", 9000)
    broker.tick()
    broker.request("render-2", "batch", 9000)
    for _ in range(8):
        clock.advance(600)
        assert ("yield", "render-1") not in kinds(broker.tick())
    assert first.state == GRANTED


def test_a_waiting_render_and_a_serverless_worker_that_never_scales_down_take_turns(broker, clock):
    vllm = broker.request("vllm", "interactive", 9000, side=XCELSIOR)
    broker.tick()
    render = broker.request("render", "batch", 6000)
    clock.advance(1799)
    assert ("yield", "vllm") not in kinds(broker.tick())
    clock.advance(1)
    assert ("yield", "vllm") in kinds(broker.tick())
    broker.release(vllm.lease_id)
    broker.tick()
    assert render.state == GRANTED
    # The worker comes back at once: it waits for the render it let in, which
    # keeps the rank aging gave it for its hold, so the two do not ping-pong.
    again = broker.request("vllm", "interactive", 9000, side=XCELSIOR)
    clock.advance(600)
    assert ("yield", "render") not in kinds(broker.tick())
    assert again.state == WAITING and broker.effective_rank(again) == 2


def test_serverless_preempts_a_fresh_render_at_once(broker):
    render = broker.request("render", "batch", 9000)
    broker.tick()
    broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    assert ("yield", "render") in kinds(broker.tick())
    assert render.state == YIELDING


def test_work_that_cannot_yield_and_outruns_its_declared_hold_is_overdue(broker, clock):
    vtt = broker.request("vtt", "batch", 8000, yieldable=False, max_hold_s=7200)
    broker.tick()
    clock.advance(7200)
    actions = broker.tick()
    assert ("overdue", "vtt") in kinds(actions) and vtt.state == OVERDUE
    assert broker.owner_busy()


def test_provider_work_that_ignores_a_yield_is_marked_and_never_killed(broker, clock):
    render = broker.request("render", "batch", 9000)
    broker.tick()
    broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    broker.tick()
    clock.advance(121)
    actions = broker.tick()
    assert ("overdue", "render") in kinds(actions)
    assert ("stop", "render") not in kinds(actions)
    assert render.state == OVERDUE and broker.owner_busy()
    assert broker.host_workloads()["owner_busy"] is True


def test_xcelsior_work_that_ignores_a_yield_is_stopped(broker, clock):
    spot = broker.request("spot-job", "spot", 9000, side=XCELSIOR)
    broker.tick()
    broker.request("render", "batch", 6000)
    clock.advance(1200)  # the waiting render has aged to rank 2, above spot
    broker.tick()
    clock.advance(31)
    actions = broker.tick()
    assert ("stop", "spot-job") in kinds(actions)
    assert spot.state == OVERDUE
    assert not broker.owner_busy()


def test_a_lease_that_cannot_yield_must_declare_how_long_it_holds(broker):
    with pytest.raises(BrokerError, match="max_hold_s"):
        broker.request("vtt", "interactive", 8000, yieldable=False)
    vtt = broker.request("vtt", "batch", 8000, yieldable=False, max_hold_s=7200)
    broker.tick()
    broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    actions = broker.tick()
    assert ("yield", "vtt") not in kinds(actions)
    assert vtt.state == GRANTED


def test_nothing_backfills_the_capacity_a_preempting_request_is_waiting_for(broker):
    broker.request("render", "batch", 10000)
    broker.tick()
    vllm = broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    broker.tick()
    small = broker.request("spot-job", "spot", 1500, side=XCELSIOR)
    broker.tick()
    assert vllm.state == WAITING and small.state == WAITING


def test_status_shows_every_waiter_and_what_holds_the_card(broker, clock):
    broker.reserve("inference-service", 2200)
    broker.request("render", "batch", 9000)
    broker.tick()
    broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    clock.advance(5)
    broker.tick()
    status = broker.status()
    assert status["reserved_mb"] == 2200 and status["claimable_vram_mb"] == 12288 - 2200
    assert [lease["holder"] for lease in status["leases"]] == ["inference-service", "render"]
    (waiter,) = status["waiting"]
    assert waiter["holder"] == "vllm" and waiter["waited_s"] == 5.0
    assert status["leases"][1]["state"] == YIELDING


def test_host_workloads_count_only_the_provider_side(broker):
    broker.reserve("inference-service", 2200)
    broker.request("vllm", "interactive", 6000, side=XCELSIOR)
    broker.request("render", "batch", 3000, side=PROVIDER)
    broker.tick()
    assert broker.host_workloads() == {
        "leases": 2,
        "vram_mb": 5200,
        "reserved_mb": 2200,
        "unyielding_mb": 0,
        "owner_busy": False,
        "draining": False,
    }


# ── Over the socket ───────────────────────────────────────────────────


@pytest.fixture
def server(tmp_path, monkeypatch):
    path = str(tmp_path / "broker.sock")
    srv = BrokerServer(GpuBroker(12288), path)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    import gpu_lease_client

    monkeypatch.setattr(gpu_lease_client, "SOCKET_PATH", path)
    yield srv
    srv.shutdown()
    srv.server_close()


def test_a_provider_process_leases_over_the_socket_and_is_attributed_by_pid(server):
    import gpu_lease_client

    with gpu_lease_client.gpu_lease("batch", vram_mb=4000, holder="render:1") as lease:
        assert lease.managed and lease.state == "granted"
        assert not lease.should_yield()
        held = server.broker.holder_of_pid(os.getpid())
        assert held is not None and held.holder == "render:1"
    assert server.broker.status()["leases"] == []


def test_a_lease_ends_when_its_connection_does(server):
    import gpu_lease_client

    lease = gpu_lease_client.acquire("batch", vram_mb=4000, holder="render:2")
    assert len(server.broker.status()["leases"]) == 1
    lease.close()  # the process died without releasing
    for _ in range(100):
        if not server.broker.status()["leases"]:
            break
        threading.Event().wait(0.02)
    assert server.broker.status()["leases"] == []


def test_a_client_cannot_touch_another_clients_lease(server):
    import gpu_lease_client

    first = gpu_lease_client.acquire("batch", vram_mb=1000, holder="a")
    second = gpu_lease_client.acquire("batch", vram_mb=1000, holder="b")
    with pytest.raises(gpu_lease_client.LeaseError, match="not your lease"):
        second._call({"op": "release", "lease_id": first.lease_id})
    first.release()
    second.release()


def test_without_a_broker_the_lease_is_unmanaged_unless_one_is_required(tmp_path, monkeypatch):
    import gpu_lease_client

    monkeypatch.setattr(gpu_lease_client, "SOCKET_PATH", str(tmp_path / "missing.sock"))
    with gpu_lease_client.gpu_lease("batch", vram_mb=1000, holder="x") as lease:
        assert not lease.managed and not lease.should_yield()
    monkeypatch.setenv("XCELSIOR_GPU_BROKER_REQUIRED", "1")
    with pytest.raises(gpu_lease_client.LeaseError, match="unavailable"):
        gpu_lease_client.acquire("batch", vram_mb=1000, holder="x")


def test_the_socket_is_not_world_writable(server):
    assert os.stat(server.path).st_mode & 0o777 == 0o660


def test_the_module_names_the_rules_document():
    doc = gpu_broker.__doc__ or ""
    assert "api/docs/shared-gpu-scheduler.md" in doc


def test_a_decision_made_while_serving_a_request_reaches_the_host(tmp_path):
    seen = []
    srv = BrokerServer(GpuBroker(12288), str(tmp_path / "b.sock"), on_action=seen.append)
    try:
        render = srv.dispatch(
            {"op": "acquire", "class": "batch", "vram_mb": 9000, "holder": "render"}, 1, set()
        )
        assert render["state"] == GRANTED
        srv.dispatch(
            {"op": "acquire", "class": "interactive", "vram_mb": 6000, "holder": "vllm"},
            2,
            set(),
        )
        assert ("yield", "render") in kinds(seen)
    finally:
        srv.server_close()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may give the socket to any group")
def test_a_lease_group_the_service_user_is_not_in_still_starts_the_broker(tmp_path):
    path = str(tmp_path / "b.sock")
    srv = BrokerServer(GpuBroker(12288), path, group_gid=0)
    try:
        assert os.stat(path).st_mode & 0o777 == 0o660
        assert os.stat(path).st_gid != 0
    finally:
        srv.server_close()


# ── The host side ─────────────────────────────────────────────────────

from gpu_broker import HostBroker, ProcessFacts, parse_host_config  # noqa: E402

TOWER = {
    "max_reserved_fraction": 0.5,
    "declared": [
        {"holder": "inference-service", "vram_mb": 3000, "match": {"container_name": "infer"}},
        {"holder": "mps", "vram_mb": 64, "match": {"comm": "nvidia-cuda-mps"}},
        {
            "holder": "validation-worker",
            "kind": "work",
            "match": {"argv0_prefix": "/srv/work/validation/"},
        },
    ],
}


@pytest.fixture
def host(clock):
    return HostBroker(
        gpu_uuid="GPU-test",
        total_vram_mb=12288,
        config=parse_host_config(TOWER),
        clock=clock,
        serve=False,
    )


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"surprise": 1}, "keys"),
        ({"max_reserved_fraction": 0.9, "declared": []}, None),
        ({"declared": [{"holder": "a", "vram_mb": 100, "match": {}}]}, "exactly one match"),
        (
            {
                "declared": [
                    {"holder": "a", "vram_mb": 100, "match": {"comm": "x"}},
                    {"holder": "a", "vram_mb": 100, "match": {"comm": "y"}},
                ]
            },
            "unique holder",
        ),
        ({"declared": [{"holder": "a", "match": {"comm": "x"}}]}, "vram_mb"),
        ({"aging_s": -1}, "non-negative"),
    ],
)
def test_the_host_config_is_refused_when_it_is_not_exact(raw, message, clock):
    with pytest.raises(BrokerError, match=message or "max_reserved_fraction"):
        HostBroker(
            gpu_uuid="GPU-test",
            total_vram_mb=12288,
            config=parse_host_config(raw),
            clock=clock,
            serve=False,
        )


def test_declared_services_are_reservations_and_the_rest_is_claimable(host):
    assert host.broker.reserved_mb() == 3064
    assert host.broker.claimable_vram_mb() == 12288 - 3064


def test_processes_are_attributed_to_their_lease_or_declaration_or_are_outside_use(host):
    render = host.broker.request("render", "batch", 2000)
    render.pids.add(500)
    host.tick()
    procs = [
        ProcessFacts(pid=510, vram_mb=1800, ancestors=(505, 500, 1)),  # the render's child
        ProcessFacts(pid=600, vram_mb=2900, container_id="c" * 64, container_name="infer"),
        ProcessFacts(pid=700, vram_mb=30, comm="nvidia-cuda-mps"),
        ProcessFacts(pid=800, vram_mb=120, argv0="/srv/work/validation/.venv/bin/python3"),
        ProcessFacts(pid=900, vram_mb=400, comm="ffmpeg"),
        # Named like the MPS daemon but inside some container: not the host's daemon.
        ProcessFacts(pid=950, vram_mb=10, comm="nvidia-cuda-mps", container_id="d" * 64),
    ]
    outside, attributed = host.classify(procs)
    assert sorted(p.pid for p in outside) == [900, 950]
    assert sorted(attributed) == ["inference-service", "mps", "render", "validation-worker"]
    status = host.status()
    observed = [lease for lease in status["leases"] if lease["kind"] == "observed"]
    assert observed == [
        {**observed[0], "holder": "validation-worker", "vram_mb": 120, "observed_mb": 120}
    ]
    assert not host.broker.owner_busy()


def test_a_resident_service_over_its_reservation_keeps_new_xcelsior_work_away(host):
    host.classify(
        [ProcessFacts(pid=600, vram_mb=5400, container_id="c" * 64, container_name="infer")]
    )
    assert host.host_workloads()["owner_busy"] is True
    host.classify(
        [ProcessFacts(pid=600, vram_mb=2100, container_id="c" * 64, container_name="infer")]
    )
    assert host.host_workloads()["owner_busy"] is False


def test_declared_work_beside_a_renters_exclusive_lease_is_outside_use(host):
    host.acquire_for_job("job-1", cls="committed", vram_mb=None, exclusive=True, timeout_s=0)
    outside, _ = host.classify(
        [ProcessFacts(pid=800, vram_mb=120, argv0="/srv/work/validation/.venv/bin/python3")]
    )
    assert [p.pid for p in outside] == [800]


def test_an_exclusive_xcelsior_start_waits_for_provider_work_to_yield(host, clock):
    render = host.broker.request("render", "batch", 6000)
    host.tick()
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock.advance(seconds)
        if len(sleeps) == 4:  # the render stops at its next frame
            host.broker.release(render.lease_id)

    lease = host.acquire_for_job(
        "job-1", cls="committed", vram_mb=None, exclusive=True, timeout_s=180, sleep=sleep
    )
    assert lease.state == GRANTED and lease.exclusive
    assert lease.vram_mb == host.broker.claimable_vram_mb()
    assert render.yield_requested_at is not None


def test_a_start_that_is_not_granted_in_time_withdraws_its_request(host, clock):
    host.broker.request("vtt", "batch", 8000, yieldable=False, max_hold_s=7200)
    host.tick()
    with pytest.raises(BrokerError, match="not granted within"):
        host.acquire_for_job(
            "job-1",
            cls="committed",
            vram_mb=None,
            exclusive=True,
            timeout_s=2,
            sleep=clock.advance,
        )
    assert [lease["holder"] for lease in host.status()["waiting"]] == []


def test_a_managed_serverless_engine_shares_the_card_within_its_budget(host, clock):
    render = host.broker.request("render", "batch", 2000)
    host.tick()
    lease = host.acquire_for_job(
        "job-2", cls="interactive", vram_mb=6000, exclusive=False, timeout_s=0
    )
    assert lease.state == GRANTED and render.state == GRANTED


def test_leases_follow_the_jobs_the_agent_holds(host):
    host.acquire_for_job("ended", cls="interactive", vram_mb=2000, exclusive=False, timeout_s=0)
    host.sync_jobs({"adopted": {"class": "interactive", "vram_mb": 3000, "exclusive": False}})
    holders = {lease["holder"]: lease for lease in host.status()["leases"]}
    assert "xcelsior:ended" not in holders
    assert holders["xcelsior:adopted"]["state"] == GRANTED
    assert holders["xcelsior:adopted"]["vram_mb"] == 3000
    host.sync_jobs({})
    assert "xcelsior:adopted" not in {lease["holder"] for lease in host.status()["leases"]}
