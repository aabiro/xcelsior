"""Failure paths in the existing Docker checkpoint resume code.

These do not add a resume feature. They check that a bad name cannot leave
the checkpoint directory, that scp does not nest the image one directory too
deep, and that a failed cross-host start puts the source container back.
"""

from __future__ import annotations

import subprocess
from contextlib import contextmanager


@contextmanager
def _db():
    yield None


def test_checkpoint_container_rejects_parent_segments(monkeypatch):
    import scheduler

    def boom():
        raise AssertionError("a rejected name must not open a database connection")

    monkeypatch.setattr(scheduler, "_db_connection", boom)
    assert scheduler.checkpoint_container("host-1", "../evil") is None
    assert scheduler.checkpoint_container("host-1", "job/../../tmp") is None
    assert scheduler.checkpoint_container("host-1", "job1", container_name="../ctr") is None


def test_resume_scp_lands_in_the_parent_and_restarts_the_source(monkeypatch, tmp_path):
    import scheduler

    calls = {"ssh": [], "scp": []}

    def fake_ssh(ip, cmd, timeout=30):
        calls["ssh"].append((ip, cmd))
        if ip == "10.0.0.2":
            return 1, "", "target start failed"
        return 0, "", ""

    def fake_run(cmd, **kwargs):
        calls["scp"].append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(scheduler, "CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(scheduler, "_db_connection", _db)
    monkeypatch.setattr(
        scheduler,
        "_get_host_by_id_conn",
        lambda conn, hid: {"ip": "10.0.0.2", "host_id": hid},
    )
    monkeypatch.setattr(scheduler, "ssh_exec", fake_ssh)
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)

    def status_must_not_change(*args, **kwargs):
        raise AssertionError("a failed resume must not mark the job running")

    monkeypatch.setattr(scheduler, "update_job_status", status_must_not_change)

    meta = {
        "checkpoint_name": "ckpt-job-1",
        "checkpoint_path": "/tmp/xcelsior-checkpoints/ckpt-job-1",
        "host_ip": "10.0.0.1",
        "container": "xcl-job-1",
    }
    assert scheduler.resume_from_checkpoint("job-1", "host-b", meta) is False
    assert meta["source_restarted"] is True

    pull = calls["scp"][0]
    assert pull[-1] == str(tmp_path) + "/"
    assert pull[-1] != str(tmp_path / "ckpt-job-1")
    source_starts = [
        cmd for ip, cmd in calls["ssh"] if ip == "10.0.0.1" and cmd.startswith("docker start")
    ]
    assert len(source_starts) == 1
    assert "--checkpoint=ckpt-job-1" in source_starts[0]


def test_resume_failed_detail_names_a_restarted_source():
    from control_plane.scheduler.migration_executor import _resume_failed_detail

    assert "frozen rather than removed" in _resume_failed_detail({})
    assert "started again" in _resume_failed_detail({"source_restarted": True})
    assert "starting it again failed" in _resume_failed_detail({"source_restarted": False})
