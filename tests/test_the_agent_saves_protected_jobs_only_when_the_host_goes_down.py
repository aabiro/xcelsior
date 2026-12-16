"""Automatic Resume, Phase 1, in the worker agent: which jobs are set up for it,
when they are paused (a reboot or power-off, never an agent restart), what the
renter is told, and how a paused job comes back at adoption or its run ends as
a host failure. The engine itself (criu_hosts.pause_job / restore_job) is
replaced here; its own tests are in
test_a_paused_job_comes_back_on_its_own_host_or_its_run_ends.py.
"""

from __future__ import annotations

import base64
import json
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

import criu_hosts
import worker_agent as worker

KEY = bytes(range(32))


def _auth(job_id="job-ar", attempt_id="att-ar-0001", **extra):
    return {
        "job_id": job_id,
        "attempt_id": attempt_id,
        "lease_id": f"lease-{job_id}",
        "fencing_token": 5,
        "renewal_ttl_sec": 300,
        "last_renewed_at": 1_000_000.0,
        "container_name": f"xcl-{job_id}-{attempt_id[:8]}",
        "stop": threading.Event(),
        **extra,
    }


def _protected(**record):
    return {
        "protected": True,
        "reason": "protected",
        "state": "running",
        "pause_windows": [],
        "live": True,
        **record,
    }


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_V2_JOURNAL_PATH", str(tmp_path / "attempts.json"))
    monkeypatch.setattr(worker, "_v2_attempts", {})
    monkeypatch.setattr(worker, "_v2_completed_commands", {})
    monkeypatch.setattr(worker, "_v2_journal_loaded", True)
    monkeypatch.setattr(worker, "_v2_enabled", True)
    monkeypatch.setattr(worker, "_protocol_negotiated", True)
    monkeypatch.setattr(worker, "_v2_features", frozenset({worker._RESUME_FEATURE}))
    monkeypatch.setattr(worker, "_shutdown", threading.Event())
    monkeypatch.setattr(worker, "_active_containers", {})
    monkeypatch.setattr(worker, "_adopted_containers", set())
    monkeypatch.setenv("XCELSIOR_AUTOMATIC_RESUME", "1")
    monkeypatch.setenv("XCELSIOR_RESUME_DIR", str(tmp_path / "resume"))
    posts: list[tuple[str, dict]] = []
    replies: dict[str, object] = {
        "/agent/v2/leases/renew": (200, {}),
        "/agent/v2/attempts/status": (200, {}),
        "/agent/v2/attempts/checkpoint-key": (200, {"key": base64.b64encode(KEY).decode()}),
        "/agent/v2/attempts/checkpoint-key/erase": (200, {"erased": True}),
    }

    def post(path, body, timeout=10):
        posts.append((path, body))
        reply = replies[path]
        return reply.pop(0) if isinstance(reply, list) else reply

    monkeypatch.setattr(worker, "_v2_post", post)
    return SimpleNamespace(posts=posts, replies=replies, tmp=tmp_path)


def _hold(*auths):
    for auth in auths:
        worker._v2_attempts[auth["job_id"]] = auth


def _paths(posts):
    return [path for path, _ in posts]


def _status_reports(posts):
    return [body for path, body in posts if path == "/agent/v2/attempts/status"]


# ── what the control plane offers, and what the renter is told ─────────


def test_checkpoint_keys_are_used_only_when_the_control_plane_offers_them(monkeypatch):
    body = {
        "v2": True,
        "protocol": 2,
        "features": [
            "commands.host_claim_ack",
            "commands.session_fencing",
            "attempts.runtime_metadata",
            "leases.gpu_device_binding",
            "leases.start_authority",
        ],
    }
    response = SimpleNamespace(status_code=200, json=lambda: body)
    monkeypatch.setattr(worker, "_api_request", mock.Mock(return_value=response))
    monkeypatch.setenv("XCELSIOR_AUTOMATIC_RESUME", "1")
    assert worker.negotiate_protocol_v2() and not worker._resume_offered()
    body["features"] = [*body["features"], "attempts.checkpoint_key"]
    assert worker.negotiate_protocol_v2() and worker._resume_offered()
    monkeypatch.delenv("XCELSIOR_AUTOMATIC_RESUME")
    assert not worker._resume_offered()  # the host owner has to turn it on


def test_a_running_report_carries_the_attempts_resume_record(agent):
    auth = _auth(automatic_resume=_protected(pause_windows=[[10.0, 20.0]]))
    _hold(auth)
    assert worker.report_job_status(auth["job_id"], "running", expected_v2_auth=auth)
    metadata = _status_reports(agent.posts)[-1]["runtime_metadata"]["automatic_resume"]
    assert metadata == {
        "attempt_id": auth["attempt_id"],
        "protected": True,
        "reason": "protected",
        "state": "running",
        "pause_windows": [[10.0, 20.0]],
    }  # nothing internal ("live") is sent
    worker.report_job_status(auth["job_id"], "starting", expected_v2_auth=auth)
    assert "runtime_metadata" not in _status_reports(agent.posts)[-1]


def test_a_control_plane_without_the_feature_never_gets_the_record(agent, monkeypatch):
    monkeypatch.setattr(worker, "_v2_features", frozenset())
    auth = _auth(automatic_resume=_protected())
    _hold(auth)
    worker.report_job_status(auth["job_id"], "running", expected_v2_auth=auth)
    assert "automatic_resume" not in (
        _status_reports(agent.posts)[-1].get("runtime_metadata") or {}
    )


def test_the_resume_record_survives_an_agent_restart_and_a_bad_one_does_not(agent):
    auth = _auth(automatic_resume=_protected(pause_windows=[[10.0, None]], state="paused"))
    _hold(auth)
    assert worker._v2_journal_save()
    record = json.loads((agent.tmp / "attempts.json").read_text())[auth["job_id"]]
    restored = worker._v2_auth_from_record(record, 0.0)
    assert restored["automatic_resume"] == {
        "protected": True,
        "reason": "protected",
        "state": "paused",
        "pause_windows": [[10.0, None]],
        "live": True,
    }
    record["automatic_resume"] = {"state": "dancing"}
    assert "automatic_resume" not in worker._v2_auth_from_record(record, 0.0)


def test_only_a_job_the_renter_has_seen_running_is_marked_for_pausing(agent):
    auth = _auth(automatic_resume=_protected(live=False))
    del auth["automatic_resume"]["live"]
    _hold(auth)
    assert not worker._resume_may_pause(auth)
    assert worker._v2_report_running(
        auth, container_id="abc", container_name=auth["container_name"]
    )
    assert auth["automatic_resume"]["live"] is True and worker._resume_may_pause(auth)


# ── the launch ─────────────────────────────────────────────────────────


def test_a_protected_launch_gets_a_holder_and_any_other_launch_runs_as_today(monkeypatch):
    probe = {"checkpoint_class": "docker-criu", "gpu_checkpoint_ready": True}
    monkeypatch.setattr(criu_hosts, "probe_checkpoint_stack", lambda: probe)
    name = "xcl-job-attempt1"
    argv = [
        "docker", "run", "-d", "--name", name, "--device", "nvidia.com/gpu=GPU-1",
        "--network", "xcelsior-tenant", "img:1", "python", "train.py",
    ]  # fmt: skip
    common = {"image": "img:1", "command": ["python", "train.py"], "container_name": name}
    reason, job, holder = worker._resume_launch_plan(argv, interactive=False, num_gpus=1, **common)
    assert reason == "protected" and "container:" + criu_hosts.holder_name(name) in job
    assert holder[:5] == ["docker", "run", "-d", "--name", criu_hosts.holder_name(name)]
    reason, job, holder = worker._resume_launch_plan(argv, interactive=True, num_gpus=1, **common)
    assert (reason, job, holder) == ("interactive", argv, None)

    def broken():
        raise OSError("criu missing")

    monkeypatch.setattr(criu_hosts, "probe_checkpoint_stack", broken)
    reason, job, holder = worker._resume_launch_plan(argv, interactive=False, num_gpus=1, **common)
    assert (reason, job, holder) == ("no_checkpoint_stack", argv, None)


def test_the_holder_and_snapshot_go_with_their_job_container(monkeypatch):
    calls = []
    monkeypatch.setattr(
        worker.subprocess,
        "run",
        lambda argv, **kw: calls.append(argv)
        or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    name = "xcl-job-attempt1"
    worker._remove_container(name)
    assert calls.index(["docker", "rm", "-f", name]) < calls.index(
        ["docker", "rmi", criu_hosts.snapshot_image(name)]
    )
    assert [
        "docker",
        "rm",
        "-f",
        criu_hosts.holder_name(name),
        criu_hosts.parked_name(name),
    ] in calls


# ── shutdown ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "system,jobs,going_down",
    [
        ("stopping\n", "", True),
        ("running\n", "123 docker.service stop waiting\n", True),
        ("running\n", "", False),
        ("degraded\n", "124 docker.service start waiting\n", False),
    ],
)
def test_the_host_is_going_down_only_on_a_reboot_power_off_or_docker_stop(
    monkeypatch, system, jobs, going_down
):
    def run(argv, **kw):
        out = system if argv[1] == "is-system-running" else jobs
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(worker.subprocess, "run", run)
    assert worker._host_going_down() is going_down


def test_an_agent_restart_without_a_reboot_pauses_nothing(agent, monkeypatch):
    _hold(_auth(automatic_resume=_protected()))
    monkeypatch.setattr(worker, "_host_going_down", lambda: False)
    pause = mock.Mock()
    monkeypatch.setattr(criu_hosts, "pause_job", pause)
    assert worker._resume_pause_on_shutdown() == 0
    pause.assert_not_called()
    assert agent.posts == []


def test_a_reboot_saves_each_live_protected_job_and_reports_its_open_window(agent, monkeypatch):
    protected = _auth(automatic_resume=_protected())
    interactive = _auth(
        job_id="job-ssh", automatic_resume=_protected(protected=False, reason="interactive")
    )
    _hold(protected, interactive)
    monkeypatch.setattr(worker, "_host_going_down", lambda: True)
    monkeypatch.setattr(worker.time, "time", lambda: 1234.5)
    seen_before_pause = []

    def pause(**kw):
        seen_before_pause.extend(_status_reports(agent.posts))
        return {"ok": True, "paused_at": 1235.0, "image_bytes": 400, "seconds": 14.0}

    monkeypatch.setattr(criu_hosts, "pause_job", mock.Mock(side_effect=pause))
    assert worker._resume_pause_on_shutdown() == 1
    assert criu_hosts.pause_job.call_count == 1
    assert criu_hosts.pause_job.call_args.kwargs["key"] == KEY
    assert criu_hosts.pause_job.call_args.kwargs["container_name"] == protected["container_name"]
    # Billing heard of the open window before anything was frozen.
    first = seen_before_pause[0]["runtime_metadata"]["automatic_resume"]
    assert first["state"] == "running" and first["pause_windows"] == [[1234.5, None]]
    assert protected["automatic_resume"]["state"] == "paused"
    assert protected["automatic_resume"]["pause_windows"] == [[1234.5, None]]
    assert protected.get("_resume_pausing") is True  # the exit monitor leaves it alone
    assert _paths(agent.posts) == [
        "/agent/v2/leases/renew",  # a whole lease window for the reboot
        "/agent/v2/attempts/status",
        "/agent/v2/attempts/checkpoint-key",
        "/agent/v2/leases/renew",  # counted from the end of the pause
        "/agent/v2/attempts/status",
    ]
    reported = _status_reports(agent.posts)[-1]["runtime_metadata"]["automatic_resume"]
    assert reported["state"] == "paused" and reported["pause_windows"] == [[1234.5, None]]
    journal = json.loads((agent.tmp / "attempts.json").read_text())
    assert journal[protected["job_id"]]["automatic_resume"]["state"] == "paused"
    assert base64.b64encode(KEY).decode() not in json.dumps(journal)


def test_no_pause_happens_unless_billing_has_heard_of_it(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected())
    _hold(auth)
    agent.replies["/agent/v2/attempts/status"] = (503, {})
    monkeypatch.setattr(worker, "_host_going_down", lambda: True)
    pause = mock.Mock()
    monkeypatch.setattr(criu_hosts, "pause_job", pause)
    assert worker._resume_pause_on_shutdown() == 0
    pause.assert_not_called()
    assert auth["automatic_resume"]["pause_windows"] == []
    assert "_resume_pausing" not in auth


def test_a_refused_pause_turns_protection_off_and_tells_the_renter_why(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected())
    _hold(auth)
    monkeypatch.setattr(worker, "_host_going_down", lambda: True)
    now = {"t": 100.0}
    monkeypatch.setattr(worker.time, "time", lambda: now["t"])

    def refused(**kw):
        now["t"] = 103.0  # the attempt took three seconds
        return {"ok": False, "reason": "unsupported_memory", "stopped": False}

    monkeypatch.setattr(criu_hosts, "pause_job", refused)
    assert worker._resume_pause_on_shutdown() == 0
    record = auth["automatic_resume"]
    assert record["protected"] is False and record["reason"] == "unsupported_memory"
    assert record["state"] == "running" and "cold_start" not in record
    assert record["pause_windows"] == [[100.0, 103.0]]  # it runs on, so the window closes
    assert "_resume_pausing" not in auth
    reported = _status_reports(agent.posts)[-1]["runtime_metadata"]["automatic_resume"]
    assert reported["protected"] is False and reported["reason"] == "unsupported_memory"


def test_a_pause_the_dump_already_stopped_stays_open_until_the_cold_start(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected())
    _hold(auth)
    monkeypatch.setattr(worker, "_host_going_down", lambda: True)
    monkeypatch.setattr(
        criu_hosts,
        "pause_job",
        mock.Mock(return_value={"ok": False, "reason": "checkpoint_failed", "stopped": True}),
    )
    worker._resume_pause_on_shutdown()
    record = auth["automatic_resume"]
    assert record["cold_start"] is True and record["pause_windows"][-1][1] is None


def test_a_pause_that_never_finished_is_closed_and_cuda_released_at_adoption(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(pause_windows=[[100.0, None]]))
    _hold(auth)
    monkeypatch.setattr(
        worker, "_v2_container_state", mock.Mock(return_value=("running", 0, auth["attempt_id"]))
    )
    release = mock.Mock(return_value=True)
    monkeypatch.setattr(criu_hosts, "release_cuda", release)
    assert not worker._resume_take_over(auth["job_id"], auth)  # today's adoption goes on
    release.assert_called_once()
    assert auth["automatic_resume"]["pause_windows"][0][1] is not None
    reported = _status_reports(agent.posts)[-1]["runtime_metadata"]["automatic_resume"]
    assert reported["pause_windows"][0][1] is not None


def test_a_pause_without_a_lease_renewal_is_not_tried(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected())
    _hold(auth)
    agent.replies["/agent/v2/leases/renew"] = (503, {})
    monkeypatch.setattr(worker, "_host_going_down", lambda: True)
    pause = mock.Mock()
    monkeypatch.setattr(criu_hosts, "pause_job", pause)
    worker._resume_pause_on_shutdown()
    pause.assert_not_called()
    assert "_resume_pausing" not in auth


def test_the_exit_monitor_does_not_report_a_container_it_is_pausing(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(state="paused"), _resume_pausing=True)
    _hold(auth)

    class Once(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    monkeypatch.setattr(worker, "_shutdown", Once())
    state = mock.Mock(return_value=("exited", 137, auth["attempt_id"]))
    monkeypatch.setattr(worker, "_v2_container_state", state)
    worker._v2_monitor_container(auth)
    state.assert_not_called()
    assert agent.posts == []


# ── adoption ───────────────────────────────────────────────────────────


def _save_manifest(auth, root):
    directory = root / auth["job_id"] / auth["attempt_id"]
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "format": criu_hosts.RESUME_FORMAT,
                "job_id": auth["job_id"],
                "attempt_id": auth["attempt_id"],
                "fencing_token": auth["fencing_token"],
            }
        )
    )


def test_adoption_hands_a_paused_attempt_to_its_restore_thread(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(pause_windows=[[1.0, 2.0]]))
    _hold(auth)
    threads = mock.Mock()
    monkeypatch.setattr(worker.threading, "Thread", threads)
    monkeypatch.setattr(worker, "LogForwarder", mock.Mock())
    state = mock.Mock(return_value=("exited", 137, auth["attempt_id"]))
    monkeypatch.setattr(worker, "_v2_container_state", state)
    assert not worker._resume_take_over(auth["job_id"], auth)  # nothing saved
    _save_manifest(auth, agent.tmp / "resume")
    assert worker._resume_take_over(auth["job_id"], auth)
    assert threads.call_args.kwargs["target"] is worker._resume_restore_attempt
    assert threads.call_args.kwargs["args"] == (auth, True)
    state.return_value = ("running", 0, auth["attempt_id"])
    assert not worker._resume_take_over(auth["job_id"], auth)  # Docker already started it
    state.return_value = ("exited", 137, "someone-else")
    assert not worker._resume_take_over(auth["job_id"], auth)


def test_an_exited_job_whose_pause_never_finished_goes_to_its_restore_thread_unsaved(
    agent, monkeypatch
):
    auth = _auth(automatic_resume=_protected(pause_windows=[[1.0, None]]))
    _hold(auth)
    threads = mock.Mock()
    monkeypatch.setattr(worker.threading, "Thread", threads)
    monkeypatch.setattr(worker, "LogForwarder", mock.Mock())
    monkeypatch.setattr(
        worker, "_v2_container_state", mock.Mock(return_value=("exited", 137, auth["attempt_id"]))
    )
    assert worker._resume_take_over(auth["job_id"], auth)  # no saved image: its run ends
    assert threads.call_args.kwargs["args"] == (auth, False)


def test_a_job_docker_started_again_after_a_save_that_stopped_it_goes_to_its_restore_thread(
    agent, monkeypatch
):
    """An agent before 2.6.2 gave a stopped job its restart policy back, so Docker
    started it again from the beginning on boot. Its run must still end."""
    auth = _auth(automatic_resume={**_protected(pause_windows=[[1.0, None]]), "cold_start": True})
    _hold(auth)
    threads = mock.Mock()
    monkeypatch.setattr(worker.threading, "Thread", threads)
    monkeypatch.setattr(worker, "LogForwarder", mock.Mock())
    monkeypatch.setattr(
        worker, "_v2_container_state", mock.Mock(return_value=("running", 0, auth["attempt_id"]))
    )
    release = mock.Mock()
    monkeypatch.setattr(criu_hosts, "release_cuda", release)
    assert worker._resume_take_over(auth["job_id"], auth)
    assert threads.call_args.kwargs["args"] == (auth, False)
    release.assert_not_called()
    assert auth["automatic_resume"]["pause_windows"] == [[1.0, None]], "still paused"


def test_a_paused_job_is_restored_its_window_closed_and_then_adopted(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(state="paused", pause_windows=[[100.0, None]]))
    _hold(auth)
    restore = mock.Mock(return_value={"ok": True, "resumed_at": 160.0, "seconds": 11.0})
    adopt = mock.Mock(return_value=True)
    monkeypatch.setattr(criu_hosts, "restore_job", restore)
    monkeypatch.setattr(worker, "_v2_adopt_one", adopt)
    worker._resume_restore_attempt(auth, True)
    assert restore.call_args.kwargs["key"] == KEY
    record = auth["automatic_resume"]
    assert record["state"] == "resumed" and record["pause_windows"] == [[100.0, 160.0]]
    assert record["protected"] is True
    erase = [b for p, b in agent.posts if p.endswith("/erase")]
    assert erase[0]["reason"] == "restored"
    reported = _status_reports(agent.posts)[-1]["runtime_metadata"]["automatic_resume"]
    assert reported["state"] == "resumed"
    adopt.assert_called_once_with(auth["job_id"], auth)


def test_a_failed_restore_ends_the_run_and_never_starts_the_job_again(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(state="paused", pause_windows=[[100.0, None]]))
    _hold(auth)
    # The control plane ends the run as a host failure and answers as to a
    # fenced worker.
    agent.replies["/agent/v2/attempts/status"] = (409, {"error": {"code": "fencing_violation"}})
    monkeypatch.setattr(
        criu_hosts,
        "restore_job",
        mock.Mock(return_value={"ok": False, "reason": "restore_failed", "error": "criu"}),
    )
    monkeypatch.setattr(
        criu_hosts,
        "discard_resume",
        mock.Mock(return_value={"discarded": True, "blob_sha256": "ab"}),
    )
    adopt, stop = mock.Mock(return_value=True), mock.Mock()
    monkeypatch.setattr(worker, "_v2_adopt_one", adopt)
    monkeypatch.setattr(worker, "_v2_stop_container", stop)
    worker._resume_restore_attempt(auth, True)
    record = auth["automatic_resume"]
    assert record["state"] == "restore_failed" and record["protected"] is False
    # The job never ran again: the pause is still open when it is reported.
    assert record["reason"] == "restore_failed" and record["pause_windows"] == [[100.0, None]]
    reported = _status_reports(agent.posts)[-1]["runtime_metadata"]["automatic_resume"]
    assert reported["state"] == "restore_failed" and reported["pause_windows"] == [[100.0, None]]
    erase = [b for p, b in agent.posts if p.endswith("/erase")]
    assert erase == [
        {
            "host_id": worker.HOST_ID,
            "job_id": auth["job_id"],
            "attempt_id": auth["attempt_id"],
            "fencing_token": 5,
            "reason": "restore_failed",
            "blob_sha256": "ab",
        }
    ]
    adopt.assert_not_called()
    assert auth["job_id"] not in worker._v2_attempts
    stop.assert_called_once_with(
        auth["job_id"], "status report fenced", auth["container_name"], auth["attempt_id"]
    )


def test_a_failed_restore_the_control_plane_never_heard_still_gives_up_the_run(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(state="paused", pause_windows=[[100.0, None]]))
    _hold(auth)
    agent.replies["/agent/v2/attempts/status"] = (503, {})
    monkeypatch.setattr(
        criu_hosts, "restore_job", mock.Mock(return_value={"ok": False, "reason": "restore_failed"})
    )
    monkeypatch.setattr(criu_hosts, "discard_resume", mock.Mock(return_value={"discarded": True}))
    adopt, stop = mock.Mock(), mock.Mock()
    monkeypatch.setattr(worker, "_v2_adopt_one", adopt)
    monkeypatch.setattr(worker, "_v2_stop_container", stop)
    worker._resume_restore_attempt(auth, True)
    adopt.assert_not_called()
    assert auth["job_id"] not in worker._v2_attempts  # its lease expires: a host failure
    stop.assert_called_once_with(
        auth["job_id"], "run ended as a host failure", auth["container_name"], auth["attempt_id"]
    )


def test_a_paused_job_that_lost_its_lease_is_never_started_here(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(state="paused", pause_windows=[[100.0, None]]))
    _hold(auth)
    agent.replies["/agent/v2/leases/renew"] = (409, {})
    restore, adopt, stop = mock.Mock(), mock.Mock(), mock.Mock()
    monkeypatch.setattr(criu_hosts, "restore_job", restore)
    monkeypatch.setattr(
        criu_hosts,
        "discard_resume",
        mock.Mock(return_value={"discarded": True, "blob_sha256": "cd"}),
    )
    monkeypatch.setattr(worker, "_v2_adopt_one", adopt)
    monkeypatch.setattr(worker, "_v2_stop_container", stop)
    worker._resume_restore_attempt(auth, True)
    restore.assert_not_called()
    adopt.assert_not_called()
    assert auth["job_id"] not in worker._v2_attempts
    assert [b["reason"] for p, b in agent.posts if p.endswith("/erase")] == ["attempt_lost"]
    stop.assert_called_once()


# ── leftovers ──────────────────────────────────────────────────────────


def test_the_sweep_deletes_saved_images_and_holders_no_attempt_here_owns(agent, monkeypatch):
    held = _auth()
    _hold(held)
    root = agent.tmp / "resume"
    _save_manifest(held, root)
    ended = _auth(job_id="job-ended", attempt_id="att-ended-01")
    _save_manifest(ended, root)
    discarded = []
    monkeypatch.setattr(
        criu_hosts,
        "discard_resume",
        lambda job_id, attempt_id, **kw: discarded.append((job_id, attempt_id))
        or {"discarded": True, "blob_sha256": "ef"},
    )
    holders = (
        f"{criu_hosts.holder_name(held['container_name'])}\t{held['container_name']}\n"
        f"{criu_hosts.holder_name(ended['container_name'])}\t{ended['container_name']}\n"
    )
    monkeypatch.setattr(
        worker.subprocess,
        "run",
        lambda argv, **kw: SimpleNamespace(returncode=0, stdout=holders, stderr=""),
    )
    monkeypatch.setattr(worker, "_v2_container_state", lambda *a: ("exited", 0, ""))
    removed = mock.Mock()
    monkeypatch.setattr(worker, "_remove_resume_companions", removed)
    worker._resume_sweep()
    assert discarded == [(ended["job_id"], ended["attempt_id"])]
    assert [b["reason"] for p, b in agent.posts if p.endswith("/erase")] == ["attempt_ended"]
    removed.assert_called_once_with(ended["container_name"])


def test_the_sweep_waits_for_the_journal(agent, monkeypatch):
    monkeypatch.setattr(worker, "_v2_journal_loaded", False)
    discard = mock.Mock()
    monkeypatch.setattr(criu_hosts, "discard_resume", discard)
    _save_manifest(_auth(job_id="job-x"), agent.tmp / "resume")
    worker._resume_sweep()
    discard.assert_not_called()


def test_a_job_stopped_while_it_was_being_restored_does_not_run_on(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(state="paused", pause_windows=[[100.0, None]]))
    _hold(auth)

    def restore(**kw):
        worker._v2_forget_attempt(auth["job_id"], auth)  # the renter's stop arrives
        return {"ok": True, "resumed_at": 160.0}

    monkeypatch.setattr(criu_hosts, "restore_job", restore)
    adopt, stop = mock.Mock(), mock.Mock()
    monkeypatch.setattr(worker, "_v2_adopt_one", adopt)
    monkeypatch.setattr(worker, "_v2_stop_container", stop)
    worker._resume_restore_attempt(auth, True)
    stop.assert_called_once_with(
        auth["job_id"], "attempt ended during restore", auth["container_name"], auth["attempt_id"]
    )
    adopt.assert_not_called()


@pytest.mark.parametrize(
    "record",
    [
        _protected(),
        _protected(state="paused", pause_windows=[[100.0, 160.0], [200.5, None]]),
        _protected(protected=False, reason="restore_failed", state="restore_failed"),
        _protected(protected=False, reason="interactive"),
    ],
)
def test_what_the_agent_reports_is_what_the_control_plane_accepts(agent, record):
    from control_plane.automatic_resume import REASONS, validate_automatic_resume

    auth = _auth(attempt_id="6f1c2a3b-0000-4000-8000-000000000001", automatic_resume=record)
    sent = worker._resume_metadata(auth)
    assert (
        validate_automatic_resume(sent, attempt_id=auth["attempt_id"])["state"] == record["state"]
    )
    assert REASONS == criu_hosts.RESUME_REASONS


def test_a_run_whose_pause_never_saved_ends_and_never_reads_as_protected(agent, monkeypatch):
    auth = _auth(automatic_resume=_protected(pause_windows=[[100.0, None]]))
    _hold(auth)
    restore = mock.Mock()
    monkeypatch.setattr(criu_hosts, "restore_job", restore)
    monkeypatch.setattr(criu_hosts, "discard_resume", mock.Mock(return_value={"discarded": True}))
    adopt, stop = mock.Mock(return_value=True), mock.Mock()
    monkeypatch.setattr(worker, "_v2_adopt_one", adopt)
    monkeypatch.setattr(worker, "_v2_stop_container", stop)
    worker._resume_restore_attempt(auth, False)
    record = auth["automatic_resume"]
    assert (record["protected"], record["reason"], record["state"]) == (
        False,
        "checkpoint_failed",
        "restore_failed",
    )
    assert record["pause_windows"] == [[100.0, None]]
    restore.assert_not_called()
    adopt.assert_not_called()
    stop.assert_called_once()


def test_the_agents_resume_limits_are_the_control_planes():
    from control_plane.automatic_resume import MAX_PAUSE_WINDOWS, STATES
    from routes.agent_v2 import FEATURES

    assert worker._RESUME_MAX_WINDOWS == MAX_PAUSE_WINDOWS
    assert set(worker._RESUME_STATES) == STATES
    assert worker._RESUME_FEATURE in FEATURES


def test_shutdown_waits_for_pauses_for_less_time_than_systemd_waits_for_the_agent():
    import re
    from pathlib import Path

    install = (Path(__file__).resolve().parents[1] / "api" / "scripts" / "install.sh").read_text()
    stop_timeouts = [int(s) for s in re.findall(r"^TimeoutStopSec=(\d+)$", install, re.M)]
    assert stop_timeouts, "the agent unit sets TimeoutStopSec"
    # The budget plus the rest of shutdown must fit inside what systemd allows.
    assert worker._RESUME_PAUSE_BUDGET_SEC + 30 <= min(stop_timeouts)
