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


def test_a_batch_lease_must_be_requested_again_after_its_maximum_hold(broker, clock):
    render = broker.request("render", "batch", 4000)
    broker.tick()
    clock.advance(5400)
    actions = broker.tick()
    assert ("yield", "render") in kinds(actions)
    assert broker.should_yield(render.lease_id)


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
