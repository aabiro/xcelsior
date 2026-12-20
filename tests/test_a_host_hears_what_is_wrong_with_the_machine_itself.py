"""A host hears what is wrong with the machine itself, not only with its GPUs.

Agent 2.6.6 (2026-12-20). A GPU check does not see a machine that went to
sleep, Docker that stopped, Docker's disk filling up or a clock that is off,
and each stops rentals all the same. The worker now says so on its owner's
panel when it starts and when it ends, and the panel shows each with its fix.
Held here:

* the worker says a condition once when it starts, again only every six hours
  while it lasts, and once when it ends, and a disk at the edge does not flap;
* a machine that slept says for how long, measured by the boot clock;
* the worker measures its clock against the API's answer and dates its lines
  by Xcelsior's clock;
* the panel shows what the worker last said, in the reader's language, and
  drops it on the worker's word, on a new run of the worker, or once stale;
* a driver updated but not loaded is named as that, not as a lost GPU;
* the Xids NVIDIA's catalog puts on the machine reach the panel until it
  restarts, and a renter's program's do not;
* a failed thermal check says whether it was heat, power, or a card that
  stopped under load.
"""

from __future__ import annotations

import os
import time
import uuid
from email.utils import formatdate
from types import SimpleNamespace

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import worker_agent  # noqa: E402

T0 = 1_766_000_000.0
DOCKER_GONE = (
    "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. "
    "Is the docker daemon running?"
)


@pytest.fixture
def machine(monkeypatch):
    """A worker with an empty panel queue, and a machine a test describes."""
    agent = worker_agent
    monkeypatch.setattr(agent, "_host_events", [])
    monkeypatch.setattr(agent, "_host_events_overflow", 0)
    monkeypatch.setattr(agent, "flush_host_events_soon", lambda: None)
    monkeypatch.setattr(agent, "_machine_warned", {})
    monkeypatch.setattr(agent, "_machine_checked_at", 0.0)
    monkeypatch.setattr(agent, "_suspended_seen", None)
    monkeypatch.setattr(agent, "_clock_offset_sec", None)
    monkeypatch.setattr(agent, "_docker_storage", {"root": "/", "quota": False})
    state = SimpleNamespace(docker=None, free_gb=200.0, suspended=0.0)
    monkeypatch.setattr(agent, "_docker_answer", lambda: state.docker)
    monkeypatch.setattr(
        agent,
        "_disk_usage_gb",
        lambda path: {"path": path, "total_gb": 500.0, "free_gb": state.free_gb},
    )
    monkeypatch.setattr(agent, "_suspended_sec", lambda: state.suspended)
    return state


def _said(agent=worker_agent) -> list[tuple[str, str]]:
    return [(e["kind"], (e.get("data") or {}).get("condition", "")) for e in agent._host_events]


# ── The worker ────────────────────────────────────────────────────────


def test_a_condition_is_said_when_it_starts_every_six_hours_while_it_lasts_and_when_it_ends(
    machine,
):
    agent = worker_agent
    machine.docker = DOCKER_GONE
    agent.check_machine_health(now=T0)
    first = agent._host_events[0]
    assert first["kind"] == "machine.warning" and first["issue_code"] == "docker_down"
    assert first["level"] == "error" and first["data"]["error"] == DOCKER_GONE
    assert "Docker does not answer" in first["message"]

    agent.check_machine_health(now=T0 + 700)  # still down: nothing new
    assert _said() == [("machine.warning", "docker_down")]
    agent.check_machine_health(now=T0 + 6 * 3600 + 1)  # still down, six hours on
    assert _said() == [("machine.warning", "docker_down")] * 2

    machine.docker = None
    agent.check_machine_health(now=T0 + 6 * 3600 + 60)  # too soon to look again
    assert len(agent._host_events) == 2
    agent.check_machine_health(now=T0 + 6 * 3600 + 700)
    ended = agent._host_events[-1]
    assert (ended["kind"], ended["data"]) == ("machine.ok", {"condition": "docker_down"})
    assert "issue_code" not in ended and ended["message"] == "Docker answers again."
    agent.check_machine_health(now=T0 + 6 * 3600 + 1400)
    assert len(agent._host_events) == 3


def test_a_disk_at_the_edge_is_nearly_full_until_it_has_room_again(machine):
    agent = worker_agent
    low = agent.DISK_LOW_GB
    machine.free_gb = low - 8
    agent.check_machine_health(now=T0)
    warning = agent._host_events[0]
    assert warning["issue_code"] == "disk_low" and warning["level"] == "warn"
    assert warning["data"] == {
        "condition": "disk_low",
        "path": "/",
        "total_gb": 500.0,
        "free_gb": low - 8,
        "floor_gb": low,
    }
    machine.free_gb = low + 2  # over the line, not yet room again
    agent.check_machine_health(now=T0 + 700)
    assert _said() == [("machine.warning", "disk_low")]
    machine.free_gb = agent.DISK_ROOM_AGAIN_GB + 1
    agent.check_machine_health(now=T0 + 1400)
    assert _said() == [("machine.warning", "disk_low"), ("machine.ok", "disk_low")]
    assert "room again" in agent._host_events[-1]["message"]


def test_a_machine_that_slept_says_for_how_long_and_a_short_nap_says_nothing(machine):
    agent = worker_agent
    machine.suspended = 5.0
    agent.check_machine_health(now=T0)  # the first look only sets the mark
    machine.suspended = 5.0 + 42 * 60 + 10
    agent.check_machine_health(now=T0 + 30)  # noticed on the next pass, not ten minutes on
    assert _said() == [("machine.warning", "host_sleeps")]
    slept = agent._host_events[0]
    assert slept["issue_code"] == "host_sleeps" and slept["data"]["minutes"] == 42
    assert "asleep for 42 minutes" in slept["message"]
    machine.suspended += agent.SLEEP_NOTED_SEC - 1
    agent.check_machine_health(now=T0 + 60)
    assert len(agent._host_events) == 1


def test_the_boot_clock_tells_sleep_from_a_busy_loop():
    asleep = worker_agent._suspended_sec()
    if asleep is None:
        pytest.skip("no CLOCK_BOOTTIME here")
    time.sleep(0.2)
    assert abs(worker_agent._suspended_sec() - asleep) < 0.1


def test_the_clock_is_measured_by_the_apis_answer_and_dates_every_line(machine):
    agent = worker_agent
    now = time.time()
    answer = SimpleNamespace(headers={"Date": formatdate(now + 300, usegmt=True)})
    agent.note_clock(now - 0.1, now + 0.1, answer)
    assert 299 <= agent._clock_offset_sec <= 301.5
    # Neither a slow answer, nor one with no Date, nor a bad one moves it.
    for slow in (
        (now, now + 9, SimpleNamespace(headers={"Date": formatdate(now, usegmt=True)})),
        (now, now, object()),
        (now, now, SimpleNamespace(headers={"Date": "not a date"})),
        (now, now, SimpleNamespace(headers=None)),
    ):
        agent.note_clock(*slow)
        assert 299 <= agent._clock_offset_sec <= 301.5

    agent.check_machine_health(now=now)
    skew = agent._host_events[0]
    assert skew["issue_code"] == "clock_skew" and skew["data"]["limit_sec"] == 120
    assert 299 <= skew["data"]["offset_sec"] <= 301.5 and "behind" in skew["message"]
    assert abs(skew["at"] - (time.time() + 300)) < 5  # dated by Xcelsior's clock

    agent.note_clock(now, now, SimpleNamespace(headers={"Date": formatdate(now, usegmt=True)}))
    agent.check_machine_health(now=now + 700)
    ended = agent._host_events[-1]
    assert (ended["kind"], ended["data"]["condition"]) == ("machine.ok", "clock_skew")
    assert abs(ended["at"] - time.time()) < 5


def test_a_heartbeat_the_api_answers_measures_the_clock(machine, monkeypatch):
    import requests

    agent = worker_agent
    monkeypatch.setattr(agent, "HOST_ID", "rig-01")
    monkeypatch.setattr(agent, "SCHEDULER_URL", "http://localhost:8000")
    monkeypatch.setattr(agent, "API_TOKEN", None)

    def put(url, json=None, headers=None, timeout=None):
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.headers["Date"] = formatdate(time.time() - 600, usegmt=True)
        return response

    monkeypatch.setattr(agent.requests, "put", put)
    gpu = {"gpu_model": "RTX 2060", "total_vram_gb": 6.0, "free_vram_gb": 4.5}
    assert agent.heartbeat(gpu, "127.0.0.1") is True
    assert -601.5 <= agent._clock_offset_sec <= -598.5


def test_docker_that_does_not_answer_says_why():
    words = worker_agent._docker_answer()
    assert words is None or isinstance(words, str) and words


# ── The panel ─────────────────────────────────────────────────────────


@pytest.fixture
def host():
    from control_plane.db import control_plane_transaction
    from tests._db_helpers import db_now, insert_host_row

    host_id = f"cond-{uuid.uuid4().hex[:10]}"
    columns = {
        "payload": {"hostname": "cond-rig", "gpu_model": "RTX 3060", "agent_version": "2.6.6"},
        "admission_state": "admitted",
        "admitted_at": db_now(),
        "last_observed_at": db_now(),
    }
    with control_plane_transaction() as conn:
        insert_host_row(conn, host_id, **columns)
    yield host_id
    with control_plane_transaction() as conn:
        for table in ("host_events", "host_verifications", "hosts"):
            conn.execute(f"DELETE FROM {table} WHERE host_id = %s", (host_id,))


def _line(host_id, kind, code, at, **data):
    import host_events

    assert host_events.record(
        host_id,
        kind,
        f"{kind} {code}",
        source="agent",
        level="warn" if kind == "machine.warning" else "info",
        issue_code=code if kind == "machine.warning" else None,
        data={"condition": code, **data} if code else data,
        at=at,
    )


def _codes(host_id, *, now, last_seen=None, lang="en"):
    from host_health import machine_conditions

    return [
        i["code"] for i in machine_conditions(host_id, lang, last_seen=last_seen or now, now=now)
    ]


@pytest.mark.needs_db
def test_the_panel_shows_each_condition_with_the_machines_numbers_in_the_readers_language(host):
    from host_health import machine_conditions

    now = time.time()
    _line(
        host,
        "machine.warning",
        "disk_low",
        now - 60,
        path="/var/lib/docker",
        total_gb=500.0,
        free_gb=12.5,
        floor_gb=20,
    )
    _line(host, "machine.warning", "clock_skew", now - 50, offset_sec=-301.2, limit_sec=120)
    _line(host, "machine.warning", "host_sleeps", now - 40, minutes=42)
    _line(host, "machine.warning", "docker_down", now - 30, error=DOCKER_GONE)

    en = {i["code"]: i for i in machine_conditions(host, "en", last_seen=now, now=now)}
    assert list(en) == ["docker_down", "disk_low", "clock_skew", "host_sleeps"]
    facts = lambda issue: {f["key"]: f["value"] for f in issue["facts"]}  # noqa: E731
    assert facts(en["disk_low"]) == {
        "measured": "12.5 GB free of 500 GB (/var/lib/docker)",
        "required": "20 GB free",
    }
    assert facts(en["clock_skew"]) == {
        "measured": "301 s ahead of Xcelsior",
        "required": "Within 120 s",
    }
    assert facts(en["docker_down"]) == {"details": DOCKER_GONE}
    assert "asleep for 42 minutes" in en["host_sleeps"]["plain"]
    assert en["docker_down"]["severity"] == "blocking"

    fr = {i["code"]: i for i in machine_conditions(host, "fr", last_seen=now, now=now)}
    assert facts(fr["disk_low"])["measured"] == "12,5 Go libres sur 500 Go (/var/lib/docker)"
    assert facts(fr["clock_skew"])["measured"] == "301 s d'avance sur Xcelsior"
    assert "42 minutes" in fr["host_sleeps"]["plain"]


@pytest.mark.needs_db
def test_a_condition_ends_on_the_workers_word_on_a_new_run_or_once_stale(host):
    now = time.time()
    _line(host, "machine.warning", "disk_low", now - 3000, free_gb=12.0)
    _line(host, "machine.warning", "docker_down", now - 2900, error="gone")
    _line(host, "machine.warning", "host_sleeps", now - 2800, minutes=30)
    _line(host, "machine.ok", "disk_low", now - 2000)
    assert _codes(host, now=now) == ["docker_down", "host_sleeps"]

    # A new run says again what still holds; what happened stays the day.
    _line(host, "agent.started", "", now - 1000, version="2.6.6")
    assert _codes(host, now=now) == ["host_sleeps"]
    _line(host, "machine.warning", "docker_down", now - 900, error="gone")
    assert _codes(host, now=now) == ["docker_down", "host_sleeps"]

    # Unrepeated for seven hours, a condition is stale; a sleep is shown for a day.
    later = now + 7 * 3600
    assert _codes(host, now=later) == ["host_sleeps"]
    assert _codes(host, now=now + 25 * 3600) == []


@pytest.mark.needs_db
def test_a_machine_that_went_quiet_is_read_as_of_its_last_word(host):
    now = time.time()
    _line(host, "machine.warning", "disk_low", now - 3600, free_gb=12.0)
    # Offline for nine hours after it last spoke: its last word still stands.
    assert _codes(host, now=now + 9 * 3600, last_seen=now - 60) == ["disk_low"]
    assert _codes(host, now=now + 9 * 3600, last_seen=now + 9 * 3600) == []


@pytest.mark.needs_db
def test_docker_down_holds_the_machine_and_its_log_line_carries_the_fix(host):
    import host_events
    from host_health import event_issue, host_views

    now = time.time()
    _line(host, "machine.warning", "docker_down", now - 30, error=DOCKER_GONE)
    view = host_views([host], "en")[0]
    assert view["issues"][0]["code"] == "docker_down"
    assert view["readiness"]["state"] == "attention"

    line = host_events.last_event(host, ("machine.warning",))
    issue = event_issue(line, "en")
    assert issue["code"] == "docker_down"
    assert {f["key"]: f["value"] for f in issue["facts"]} == {"details": DOCKER_GONE}
    assert "sudo systemctl restart docker" in issue["commands"]


# ── The NVIDIA driver ─────────────────────────────────────────────────

#: /proc/driver/nvidia/version as Xcelsior's two machines print it (2026-12-20).
PROPRIETARY = (
    "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.196.07  Wed Oct  7 19:57:28 UTC 2026\n"
)
OPEN = (
    "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.112.07  Release Build  "
    "(dvs-builder@U22-I3-AL23-31-2)  Tue Oct 20 09:16:38 UTC 2026\n"
)


@pytest.fixture
def driver(monkeypatch, tmp_path):
    """A /proc/driver/nvidia/version and a libnvidia-ml.so.1 a test writes."""
    from pathlib import Path

    proc = tmp_path / "version"
    lib = tmp_path / "lib"
    lib.mkdir()
    real_path = Path

    def fake_path(value, *rest):
        if str(value) == "/proc/driver/nvidia/version":
            return real_path(proc)
        return real_path(value, *rest)

    monkeypatch.setattr(worker_agent, "Path", fake_path)
    monkeypatch.setattr(worker_agent, "_DRIVER_LIB_DIRS", (str(lib),))

    def install(proc_text: str, library_version: str | None):
        proc.write_text(proc_text)
        for old in lib.iterdir():
            old.unlink()
        if library_version:
            target = lib / f"libnvidia-ml.so.{library_version}"
            target.write_text("")
            (lib / "libnvidia-ml.so.1").symlink_to(target.name)

    return install


def test_the_loaded_and_installed_driver_are_read_from_both_kernel_modules(driver):
    driver(PROPRIETARY, "580.196.07")
    assert worker_agent.driver_versions() == ("580.196.07", "580.196.07")
    driver(OPEN, "595.112.07")
    assert worker_agent.driver_versions() == ("595.112.07", "595.112.07")
    driver(PROPRIETARY, None)
    assert worker_agent.driver_versions() is None


def test_a_driver_updated_but_not_loaded_holds_the_machine_until_it_restarts(machine, driver):
    # What both machines' kernel logs show on 2026-12-04: the module still
    # loaded is the old one, and every new program is refused.
    agent = worker_agent
    driver(PROPRIETARY.replace("580.196.07", "580.178.04"), "580.196.07")
    agent.check_machine_health(now=T0)
    line = agent._host_events[0]
    assert line["issue_code"] == "driver_mismatch" and line["level"] == "error"
    assert line["data"] == {
        "condition": "driver_mismatch",
        "loaded": "580.178.04",
        "installed": "580.196.07",
    }
    driver(PROPRIETARY, "580.196.07")  # restarted
    agent.check_machine_health(now=T0 + 700)
    assert _said() == [("machine.warning", "driver_mismatch"), ("machine.ok", "driver_mismatch")]


def test_a_worker_that_cannot_start_for_a_driver_update_says_a_restart_fixes_it(
    machine, driver, monkeypatch, tmp_path
):
    agent = worker_agent
    monkeypatch.setattr(agent, "_gpu_lost_mark_path", lambda: tmp_path / ".gpu-lost-said")
    monkeypatch.setattr(agent, "_send_host_events_before_exit", lambda: None)
    driver(OPEN.replace("595.112.07", "595.99.02"), "595.112.07")
    agent._say_gpu_lost("Failed to initialize NVML: Driver/library version mismatch")
    line = agent._host_events[0]
    assert (line["kind"], line["issue_code"]) == ("agent.gpu_lost", "driver_mismatch")
    assert line["data"]["loaded"] == "595.99.02" and line["data"]["installed"] == "595.112.07"

    (tmp_path / ".gpu-lost-said").unlink()
    driver(OPEN, None)  # no driver loaded at all: the GPU is lost
    agent._say_gpu_lost("NVIDIA-SMI has failed because it couldn't communicate with the driver")
    assert agent._host_events[-1]["issue_code"] == "gpu_lost"


# ── The driver's Xid events ──────────────────────────────────────────


class _NVML:
    """pynvml as one GPU answers: an RTX 2060's supported events (0xc19c, read
    on Xcelsior's laptop host) and the Xids a test queues."""

    nvmlEventTypeXidCriticalError = 0x8
    NVML_ERROR_TIMEOUT = 10

    class NVMLError(Exception):
        def __init__(self, value):
            super().__init__(value)
            self.value = value

    def __init__(self, xids, done, uuid="GPU-f22a551d-2bee-2f17-22af-454481edcdc7"):
        self.queue = [SimpleNamespace(eventData=x, device="gpu0", eventType=0x8) for x in xids]
        self.done, self.uuid, self.registered, self.freed = done, uuid, [], False

    def nvmlEventSetCreate(self):
        return "events"

    def nvmlDeviceGetCount(self):
        return 1

    def nvmlDeviceGetHandleByIndex(self, index):
        return f"gpu{index}"

    def nvmlDeviceGetSupportedEventTypes(self, handle):
        return 0xC19C

    def nvmlDeviceRegisterEvents(self, handle, kinds, events):
        self.registered.append((handle, kinds))

    def nvmlEventSetWait_v2(self, events, timeout_ms):
        if self.queue:
            return self.queue.pop(0)
        self.done.set()
        raise self.NVMLError(self.NVML_ERROR_TIMEOUT)

    def nvmlDeviceGetUUID(self, handle):
        return self.uuid.encode()

    def nvmlEventSetFree(self, events):
        self.freed = True


def test_the_xids_nvidia_puts_on_the_machine_reach_the_panel_and_a_renters_do_not(
    machine, monkeypatch
):
    import sys
    import threading

    agent = worker_agent
    done = threading.Event()
    nvml = _NVML([13, 79, 79, 31, 48], done)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(agent, "_shutdown", done)
    monkeypatch.setattr(agent, "_boot_id", lambda: "boot-a")
    agent.xid_listener()

    assert nvml.registered == [("gpu0", 0x8)] and nvml.freed
    said = [(e["issue_code"], e["data"]["xid"]) for e in agent._host_events]
    # 13 and 31 are a program's faults; the second 79 within the hour is not said again.
    assert said == [("gpu_fell_off_bus", 79), ("gpu_memory_errors", 48)]
    fell = agent._host_events[0]
    assert fell["data"]["gpu_uuid"] == nvml.uuid and fell["data"]["boot_id"] == "boot-a"
    assert "GPU has fallen off the bus" in fell["message"]


def test_an_xid_on_a_gpu_this_host_does_not_offer_is_not_said(machine, monkeypatch):
    import threading

    agent = worker_agent
    monkeypatch.setattr(agent, "gpu_is_offered", lambda uuid: False)
    nvml = _NVML([], threading.Event())
    event = SimpleNamespace(eventData=79, device="gpu0")
    assert agent.note_xid(nvml, event, {}, "boot-a") is None
    assert agent._host_events == []


# ── The panel: the driver, the GPU, and heat or power ────────────────


@pytest.mark.needs_db
def test_the_driver_and_xid_issues_show_with_their_versions_until_the_machine_restarts(host):
    from host_health import machine_conditions

    now = time.time()
    _line(host, "agent.started", "", now - 4000, version="2.6.6", boot_id="boot-a")
    _line(
        host,
        "machine.warning",
        "driver_mismatch",
        now - 3000,
        loaded="580.178.04",
        installed="580.196.07",
    )
    _line(
        host,
        "machine.warning",
        "gpu_fell_off_bus",
        now - 2000,
        xid=79,
        words="GPU has fallen off the bus",
        gpu_uuid="GPU-1234",
        boot_id="boot-a",
    )
    issues = {i["code"]: i for i in machine_conditions(host, "en", last_seen=now, now=now)}
    assert list(issues) == ["driver_mismatch", "gpu_fell_off_bus"]
    facts = lambda issue: {f["key"]: f["value"] for f in issue["facts"]}  # noqa: E731
    assert facts(issues["driver_mismatch"]) == {
        "measured": "580.178.04 loaded, 580.196.07 installed",
        "required": "The same version",
    }
    assert facts(issues["gpu_fell_off_bus"]) == {
        "measured": "Xid 79 (GPU has fallen off the bus), GPU-1234"
    }
    fr = {i["code"]: i for i in machine_conditions(host, "fr", last_seen=now, now=now)}
    assert facts(fr["driver_mismatch"])["measured"] == "580.178.04 chargé, 580.196.07 installé"

    # The worker restarted on the same boot: the GPU was not reset.
    _line(host, "agent.started", "", now - 1000, version="2.6.6", boot_id="boot-a")
    assert _codes(host, now=now) == ["gpu_fell_off_bus"]
    # The machine restarted.
    _line(host, "agent.started", "", now - 500, version="2.6.6", boot_id="boot-b")
    assert _codes(host, now=now) == []


@pytest.mark.needs_db
def test_an_offline_machine_whose_driver_was_updated_shows_one_card_for_it(host):
    import host_events
    from host_health import host_views

    from control_plane.db import control_plane_transaction

    now = time.time()
    with control_plane_transaction() as conn:
        conn.execute(
            "UPDATE hosts SET last_observed_at = now() - interval '30 minutes' WHERE host_id = %s",
            (host,),
        )
    _line(
        host,
        "machine.warning",
        "driver_mismatch",
        now - 1900,
        loaded="595.99.02",
        installed="595.112.07",
    )
    host_events.record(
        host,
        "agent.gpu_lost",
        "The worker could not read the GPU and stopped",
        source="agent",
        level="error",
        issue_code="driver_mismatch",
        data={
            "error": "Driver/library version mismatch",
            "loaded": "595.99.02",
            "installed": "595.112.07",
        },
        at=now - 1800,
    )
    view = host_views([host], "en")[0]
    codes = [i["code"] for i in view["issues"]]
    assert view["online"] is False and codes[0] == "driver_mismatch"
    assert codes.count("driver_mismatch") == 1


def _thermal(samples: list[dict]) -> dict:
    """A report whose one card held ``samples`` for the five-minute sustained load."""
    import xcelsior_bench

    run = {
        "schema": xcelsior_bench.SCHEMA,
        "bench_version": xcelsior_bench.BENCH_VERSION,
        "gpu_model": "NVIDIA GeForce RTX 3060",
        "gpu_uuid": "GPU-f22a551d-2bee-2f17-22af-454481edcdc7",
        "sustained": xcelsior_bench.summarize_sustained(samples * 300, 300.0),
        "errors": {},
    }
    return dict(worker_agent._verification_fields(run))


def _layer_issue(check) -> str | None:
    from host_health import layer_views

    layer = next(v for v in layer_views([check.to_dict()]) if v["code"] == "thermal_stability")
    return layer["issue"]["code"] if layer["issue"] else None


def test_a_thermal_check_names_power_heat_or_a_card_that_stopped():
    from verification import check_thermal_stability

    power = check_thermal_stability(
        _thermal([{"sm_clock_mhz": 1500, "temp_c": 68.0, "power_w": 170.0, "throttle_bits": 0x80}])
    )
    assert not power.passed and power.measured["power_fault_share"] == 1.0
    assert _layer_issue(power) == "thermal_power"

    hot = check_thermal_stability(
        _thermal([{"sm_clock_mhz": 1100, "temp_c": 93.0, "power_w": 170.0, "throttle_bits": 0x40}])
    )
    assert not hot.passed and hot.measured["heat_fault"] and hot.measured["too_hot"]
    assert _layer_issue(hot) == "thermal_stability"

    report = _thermal(
        [{"sm_clock_mhz": 1800, "temp_c": 70.0, "power_w": 170.0, "throttle_bits": 4}]
    )
    assert check_thermal_stability(report).passed
    report["bench_failed"] = [{"gpu_uuid": "GPU-b", "reason": "the benchmark exited with code 1"}]
    stopped = check_thermal_stability(report)
    assert _layer_issue(stopped) == "gpu_unstable_under_load"

    # A check recorded before the figures were kept is the heat issue, as before.
    old = power.to_dict()
    old["measured"] = {}
    from host_health import layer_views

    layer = next(v for v in layer_views([old]) if v["code"] == "thermal_stability")
    assert layer["issue"]["code"] == "thermal_stability"
