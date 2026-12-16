"""Real journal and GPU-lock recovery, with privileged operations and Docker isolated.

A whole-machine rental holds a lock per physical GPU (hardware_isolation); a
restarted agent reacquires those locks before it adopts the rental, and
releases them only once the rental's container has stopped.
"""

import fcntl
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import hardware_isolation
import worker_agent as worker

GPU = "GPU-one"


@pytest.fixture
def resources(tmp_path, monkeypatch):
    auth = dict(
        job_id="job",
        attempt_id="attempt",
        lease_id="lease",
        fencing_token=7,
        container_name="xcl-job-attempt",
        stop=threading.Event(),
    )
    monkeypatch.setattr(worker, "HOST_ID", "host")
    monkeypatch.setattr(worker, "_V2_JOURNAL_PATH", str(tmp_path / "journal.json"))
    restore = hardware_isolation.restore_scope
    monkeypatch.setattr(
        hardware_isolation,
        "restore_scope",
        lambda uuids: restore(uuids, lock_dir=str(tmp_path)),
    )
    monkeypatch.setattr(worker, "_v2_attempts", {"job": auth})
    monkeypatch.setattr(worker, "_v2_cleanup_pending", {})
    monkeypatch.setattr(worker, "_v2_completed_commands", {})
    monkeypatch.setattr(worker, "_v2_enabled", True)
    monkeypatch.setattr(worker, "_shutdown", threading.Event())
    monkeypatch.setattr(worker, "_active_containers", {})
    monkeypatch.setattr(worker, "_adopted_containers", set())
    monkeypatch.setattr(worker, "LogForwarder", mock.Mock())
    monkeypatch.setattr(worker, "_v2_post", mock.Mock(return_value=(200, {})))
    monkeypatch.setattr(
        worker, "_v2_container_state", mock.Mock(return_value=("exited", 0, "attempt"))
    )
    monkeypatch.setattr(
        worker.requests, "post", mock.Mock(return_value=SimpleNamespace(status_code=200))
    )
    monkeypatch.setattr(worker.worker_privileged, "call", mock.Mock(return_value={"ok": True}))
    for name in ["_unmount_nfs", "detach_encrypted_volume", "destroy_encrypted_volume"]:
        monkeypatch.setattr(worker, name, mock.Mock(return_value=True))
    auth["lock_path"] = str(tmp_path / f"exclusive-{GPU}.lock")
    yield auth
    for attempt in [auth, *worker._v2_attempts.values()]:
        scope = (attempt.get("_exclusive_state") or {}).get("hardware_scope")
        if scope:
            hardware_isolation.release_scope(scope)


def own(auth, *, exclusive=False):
    worker._v2_resource_intent(auth, "nfs_mounts", "/mnt/xcelsior-volumes/volume")
    worker._v2_resource_intent(auth, "encrypted_volumes", "volume")
    worker._v2_resource_intent(auth, "workspaces", "ws-job-attempt")
    if exclusive:
        worker._v2_resource_intent(auth, "exclusive", {"kind": "paid_hardware", "gpu_uuids": [GPU]})
        assert worker._v2_restore_resource_lock(auth)


def _gpu_lock_is_free(path: str) -> bool:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o660)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def test_a_restarted_agent_holds_the_whole_machine_gpus_until_the_rental_stops(resources):
    auth = resources
    own(auth, exclusive=True)
    # The agent process dies: its GPU locks go with it.
    hardware_isolation.release_scope(auth["_exclusive_state"]["hardware_scope"])
    auth["_exclusive_state"] = {}
    worker._v2_attempts.clear()
    worker._v2_container_state.return_value = ("running", 0, "attempt")
    with mock.patch.object(worker.threading, "Thread"):
        assert worker.v2_adopt_attempts() == 1
    restored = worker._v2_attempts["job"]
    assert restored["resources"]["exclusive"] == {"kind": "paid_hardware", "gpu_uuids": [GPU]}
    assert not _gpu_lock_is_free(auth["lock_path"])
    worker._v2_forget_attempt("job", restored)
    record = json.loads(Path(worker._V2_JOURNAL_PATH).read_text())
    assert "attempt" in record[worker._V2_CLEANUP_KEY]
    assert "hardware_scope" not in json.dumps(record)
    worker._v2_container_state.return_value = ("exited", 0, "attempt")
    worker._v2_retry_resource_cleanup()
    assert worker._v2_cleanup_pending == {}
    worker._unmount_nfs.assert_called_once_with("/mnt/xcelsior-volumes/volume")
    worker.detach_encrypted_volume.assert_called_once_with("volume")
    worker.destroy_encrypted_volume.assert_called_once_with("ws-job-attempt")
    worker.worker_privileged.call.assert_not_called()
    assert _gpu_lock_is_free(auth["lock_path"])


@pytest.mark.parametrize(
    "state,label", [("running", "attempt"), ("unknown", ""), ("exited", "other")]
)
def test_cleanup_requires_matching_quiescent_container(resources, state, label):
    own(resources)
    worker._v2_forget_attempt("job", resources)
    worker._v2_container_state.return_value = (state, 0, label)
    worker._v2_retry_resource_cleanup()
    worker._unmount_nfs.assert_not_called()
    worker.detach_encrypted_volume.assert_not_called()
    worker.destroy_encrypted_volume.assert_not_called()
    assert "attempt" in worker._v2_cleanup_pending


def test_failed_cleanup_is_journaled_and_only_unfinished_operations_repeat(resources):
    own(resources, exclusive=True)
    worker._v2_forget_attempt("job", resources)
    worker._unmount_nfs.return_value = False
    worker._v2_retry_resource_cleanup()
    worker.destroy_encrypted_volume.assert_called_once()
    worker.detach_encrypted_volume.assert_called_once()
    assert not _gpu_lock_is_free(resources["lock_path"])
    saved = json.loads(Path(worker._V2_JOURNAL_PATH).read_text())[worker._V2_CLEANUP_KEY]["attempt"]
    assert saved["resources"]["nfs_mounts"]
    assert not saved["resources"]["workspaces"]
    worker._unmount_nfs.return_value = True
    worker._v2_retry_resource_cleanup()
    worker.destroy_encrypted_volume.assert_called_once()
    worker.detach_encrypted_volume.assert_called_once()
    assert worker._unmount_nfs.call_count == 2
    assert worker._v2_cleanup_pending == {}
    assert _gpu_lock_is_free(resources["lock_path"])


def test_shared_resources_transfer_to_last_owner(resources):
    own(resources)
    other = dict(
        resources,
        job_id="next",
        attempt_id="next",
        lease_id="next",
        fencing_token=8,
        container_name="xcl-next",
        resources={},
    )
    worker._v2_attempts["next"] = other
    own(other)
    worker._v2_forget_attempt("job", resources)
    worker._v2_retry_resource_cleanup()
    worker._unmount_nfs.assert_not_called()
    worker.detach_encrypted_volume.assert_not_called()
    worker.destroy_encrypted_volume.assert_not_called()
    worker._v2_forget_attempt("next", other)
    worker._v2_container_state.return_value = ("exited", 0, "next")
    worker._v2_retry_resource_cleanup()
    worker._unmount_nfs.assert_called_once()
    worker.detach_encrypted_volume.assert_called_once()
    worker.destroy_encrypted_volume.assert_called_once()


def test_stale_attempt_cannot_record_resource_intent(resources):
    worker._v2_attempts["job"] = dict(resources, attempt_id="new", fencing_token=8)
    with pytest.raises(RuntimeError, match="lost its local fenced authority"):
        worker._v2_resource_intent(resources, "nfs_mounts", "/mnt/xcelsior-nfs")
    assert "resources" not in resources


def test_resource_intent_requires_durable_journal_before_io(resources, monkeypatch):
    monkeypatch.setattr(worker, "_v2_journal_save", lambda: False)
    with pytest.raises(OSError, match="persist fenced resource ownership"):
        worker._v2_resource_intent(resources, "workspaces", "ws-job-attempt")
    worker.destroy_encrypted_volume.assert_not_called()


def test_another_host_cannot_cleanup_a_copied_journal(resources, monkeypatch):
    own(resources)
    worker._v2_forget_attempt("job", resources)
    monkeypatch.setattr(worker, "HOST_ID", "different")
    assert worker._v2_restore_resource_lock(resources) is False
    worker._v2_retry_resource_cleanup()
    worker._unmount_nfs.assert_not_called()
    assert worker._v2_cleanup_pending


def test_a_whole_machine_gpu_held_elsewhere_defers_adoption(resources):
    own(resources, exclusive=True)
    worker._v2_attempts.clear()
    worker._v2_container_state.return_value = ("running", 0, "attempt")
    with mock.patch.object(worker.threading, "Thread") as thread:
        assert worker.v2_adopt_attempts() == 0
    worker.LogForwarder.assert_not_called()
    assert thread.call_args.kwargs["target"] is worker._v2_pending_adoption_loop
