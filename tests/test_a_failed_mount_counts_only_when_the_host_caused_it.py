"""A failed mount of the platform's storage counts only when the host caused it.

Until agent 2.5.3 a job that could not mount a managed volume or the shared NFS
dataset reported only that it failed, so the record could not say whose fault it
was: the platform's export list, the network, or the host's own NFS client. The
agent now reads the answer mount.nfs gave (through the root helper) and reports
one of three codes, and the control plane judges each:

* ``storage_export_refused`` (the server refused the host, or has no such
  export) is the platform's: never counted against the host, and paged;
* ``storage_unreachable`` (the server did not answer) is the network's: not
  counted, and paged;
* ``host_nfs_client_failed`` (the host could not mount at all) is the host's:
  counted toward de-verification, classed ``host_environment``, which does not
  demote. Penalties stay as they are until strikes are built.

An answer the agent does not recognise keeps the old code and is judged as before.
"""

from __future__ import annotations

import threading
from unittest.mock import ANY, Mock

import pytest

import failure_fault
import ladder
import worker_agent as worker
import worker_nfs
from worker_nfs import EXPORT_REFUSED, HOST_CLIENT, UNREACHABLE

# What the root helper answers, as its ``_run`` and ``call`` word it.
HELPER_ANSWERS = [
    (
        "RuntimeError: mount -t failed: mount.nfs: access denied by server while "
        "mounting 100.127.0.1:/exports/volumes/vol-a",
        EXPORT_REFUSED,
    ),
    (
        "RuntimeError: mount -t failed: mount.nfs: mounting 100.127.0.1:/exports/volumes/vol-a "
        "failed, reason given by server: No such file or directory",
        EXPORT_REFUSED,
    ),
    (
        "RuntimeError: mount -t failed: mount.nfs4: mounting 100.127.0.1:/exports/volumes/vol-a "
        "failed, reason given by server: Permission denied",
        EXPORT_REFUSED,
    ),
    ("RuntimeError: mount -t failed: mount.nfs: Stale file handle", EXPORT_REFUSED),
    ("RuntimeError: mount -t failed: mount.nfs: Connection timed out", UNREACHABLE),
    ("RuntimeError: mount -t failed: mount.nfs: Connection refused", UNREACHABLE),
    ("RuntimeError: mount -t failed: mount.nfs: No route to host", UNREACHABLE),
    (
        "TimeoutExpired: Command '['mount', '-t', 'nfs4', '-o', 'hard', "
        "'100.127.0.1:/exports/volumes/vol-a', '/mnt/xcelsior-volumes/vol-a']' "
        "timed out after 30 seconds",
        UNREACHABLE,
    ),
    (
        "RuntimeError: mount -t failed: mount: /mnt/xcelsior-volumes/vol-a: bad option; for "
        "several filesystems (e.g. nfs, cifs) you might need a /sbin/mount.<type> helper program.",
        HOST_CLIENT,
    ),
    (
        "/run/xcelsior/privd.sock missing: privileged helper not installed "
        "(run install.sh --update)",
        HOST_CLIENT,
    ),
    ("protocol 1, helper speaks 2: run install.sh --update", HOST_CLIENT),
    (
        "PermissionError: [Errno 13] Permission denied: '/mnt/xcelsior-volumes/vol-a'",
        HOST_CLIENT,
    ),
    ("OSError: [Errno 28] No space left on device: '/mnt/xcelsior-volumes'", HOST_CLIENT),
    # Not clear whose: judged as before.
    ("NFS server 203.0.113.9 is neither on the mesh nor in NFS_SERVERS", ""),
    ("RuntimeError: mount -t failed: mount.nfs: mount system call failed", ""),
    ("RuntimeError: mount -t failed: mount.nfs: Protocol not supported", ""),
]


@pytest.mark.parametrize("answer, cause", HELPER_ANSWERS)
def test_the_agent_reads_whose_fault_a_mount_was_from_the_helpers_answer(answer, cause):
    assert worker_nfs.mount_failure_cause(answer) == cause


def test_a_failed_mount_keeps_its_cause_until_the_next_attempt(monkeypatch):
    mount_point = f"{worker_nfs.MANAGED_VOLUME_HOST_DIR}/vol-a"
    answers = iter(
        [
            {"ok": False, "error": HELPER_ANSWERS[0][0]},
            {"ok": True, "mount_point": mount_point},
        ]
    )
    monkeypatch.setattr(worker_nfs.worker_privileged, "call", lambda *a, **k: next(answers))

    assert worker_nfs._mount_nfs("100.127.0.1", "/exports/volumes/vol-a", mount_point) is False
    assert worker_nfs.mount_failure_code(mount_point) == EXPORT_REFUSED
    assert worker_nfs._mount_nfs("100.127.0.1", "/exports/volumes/vol-a", mount_point) is True
    assert worker_nfs.mount_failure_code(mount_point) == ""


def test_a_root_helper_that_cannot_be_reached_is_the_hosts(monkeypatch):
    mount_point = f"{worker_nfs.MANAGED_VOLUME_HOST_DIR}/vol-b"

    def unreachable_helper(*_args, **_kwargs):
        raise ConnectionRefusedError(111, "Connection refused")

    monkeypatch.setattr(worker_nfs.worker_privileged, "call", unreachable_helper)
    assert worker_nfs._mount_nfs("100.127.0.1", "/exports/volumes/vol-b", mount_point) is False
    assert worker_nfs.mount_failure_code(mount_point) == HOST_CLIENT


@pytest.mark.parametrize(
    "causes, code",
    [
        ([EXPORT_REFUSED], EXPORT_REFUSED),
        ([EXPORT_REFUSED, UNREACHABLE], UNREACHABLE),
        ([UNREACHABLE, ""], "host_volume_mount_failed"),
        ([EXPORT_REFUSED, "", HOST_CLIENT], HOST_CLIENT),
        ([], "host_volume_mount_failed"),
    ],
)
def test_a_job_whose_mounts_failed_for_several_causes_is_the_hosts_if_any_was(causes, code):
    assert worker_nfs.job_failure_code(causes, "host_volume_mount_failed") == code


def test_every_cause_the_agent_reports_is_one_the_server_judges():
    causes = {EXPORT_REFUSED, UNREACHABLE, HOST_CLIENT}
    assert set(worker_nfs.CAUSE_TEXT) == causes
    assert failure_fault.STORAGE_NOT_HOST_CODES == {EXPORT_REFUSED, UNREACHABLE}
    assert HOST_CLIENT in failure_fault.HOST_FAULT_CODES
    assert set(ladder.STORAGE_CAUSE_CLASSES) == causes
    assert set(ladder.STORAGE_CAUSE_CLASSES.values()) <= set(ladder.FAULT_CLASSES)


@pytest.mark.parametrize(
    "code, fault, fault_class",
    [
        (EXPORT_REFUSED, failure_fault.UNKNOWN, "platform"),
        (UNREACHABLE, failure_fault.UNKNOWN, "network"),
        (HOST_CLIENT, failure_fault.HOST, "host_environment"),
        # An agent before 2.5.3: counted for verification, never a drop.
        ("host_volume_mount_failed", failure_fault.HOST, "platform"),
        ("host_nfs_mount_failed", failure_fault.HOST, "platform"),
    ],
)
def test_the_server_counts_only_the_hosts_own_mount_failures(code, fault, fault_class):
    error = "required volume mount failed: vol-a" + (
        f" ({worker_nfs.CAUSE_TEXT[code]})" if code in worker_nfs.CAUSE_TEXT else ""
    )
    assert failure_fault.classify_failure(code, {"error": error}) == fault
    assert ladder.fault_class(f"{code}: {error}") == fault_class
    assert fault_class not in ladder.DEMOTING_FAULT_CLASSES


def test_a_host_whose_own_encrypted_volume_failed_still_drops():
    reason = "host_volume_mount_failed: required encrypted volume attach failed: vol-a"
    assert ladder.fault_class(reason) == "host_dropped"


# ── The agent reports the cause with the job ─────────────────────────


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_protocol_negotiated", True)
    monkeypatch.setattr(worker, "_v2_enabled", True)
    monkeypatch.setattr(worker, "_v2_attempts", {})
    monkeypatch.setattr(worker, "_active_containers", {})
    monkeypatch.setattr(worker, "_v2_cleanup_pending", {})
    monkeypatch.setattr(worker, "_v2_completed_commands", {})
    monkeypatch.setattr(worker, "_V2_JOURNAL_PATH", str(tmp_path / "journal.json"))
    monkeypatch.setattr(worker, "_v2_container_state", Mock(return_value=("missing", -1, "")))
    for name in ("get_gpu_info", "build_platform_env"):
        monkeypatch.setattr(worker, name, Mock(return_value={}))
    for name in ("_kill_container", "_remove_container", "destroy_encrypted_volume"):
        monkeypatch.setattr(worker, name, Mock())
    monkeypatch.setattr(worker.time, "sleep", Mock())
    monkeypatch.setattr(worker, "_unmount_nfs", Mock())
    report = Mock(return_value=True)
    monkeypatch.setattr(worker, "report_job_status", report)
    return report


def _job(job_id, **spec):
    cname = f"xcl-{job_id}-attempt"
    worker._v2_attempts[job_id] = {
        "job_id": job_id,
        "attempt_id": "attempt",
        "lease_id": f"lease-{job_id}",
        "fencing_token": 7,
        "container_name": cname,
        "stop": threading.Event(),
    }
    return dict(
        spec, job_id=job_id, _v2_attempt_id="attempt", _v2_fencing_token=7, _v2_container_name=cname
    )


@pytest.mark.parametrize(
    "answer, code, said",
    [
        (HELPER_ANSWERS[0][0], EXPORT_REFUSED, " (the storage server refused this host)"),
        (HELPER_ANSWERS[4][0], UNREACHABLE, " (the storage server could not be reached)"),
        (HELPER_ANSWERS[8][0], HOST_CLIENT, " (this host could not mount network storage)"),
        (HELPER_ANSWERS[-1][0], "host_volume_mount_failed", ""),
    ],
)
def test_a_job_whose_volume_would_not_mount_reports_whose_fault_it_was(
    agent, monkeypatch, answer, code, said
):
    def helper(op, **args):
        assert op == "nfs_mount"
        if args["volume_id"] == "vol-present":
            return {"ok": True, "mount_point": f"/mnt/xcelsior-volumes/{args['volume_id']}"}
        return {"ok": False, "error": answer}

    monkeypatch.setattr(worker_nfs.worker_privileged, "call", helper)
    job_id = f"mount-cause-{code}"
    worker.run_job(
        _job(
            job_id,
            image="test/image:1",
            volume_ids=["vol-present", "vol-missing"],
            nfs_server="192.0.2.1",
        )
    )

    agent.assert_any_call(
        job_id,
        "failed",
        error_message=f"required volume mount failed: vol-missing{said}",
        policy_reason=code,
        expected_v2_auth=ANY,
    )


# ── The control plane pages the platform's, and counts the host's ─────


@pytest.mark.needs_db
@pytest.mark.parametrize(
    "code, counted",
    [(EXPORT_REFUSED, False), (UNREACHABLE, False), (HOST_CLIENT, True)],
)
def test_a_failed_job_pages_a_mount_the_platform_must_fix_without_counting_it(
    monkeypatch, code, counted
):
    import scheduler

    pages, recorded = [], []
    monkeypatch.setattr(
        scheduler, "alert_job_failed", lambda *a, failure_code=None: pages.append(failure_code)
    )
    monkeypatch.setattr(
        failure_fault, "record_failed_attempt", lambda host, job, c, d=None: recorded.append(c)
    )
    job = scheduler.submit_job("mount-cause", 8)
    try:
        scheduler.update_job_status(job["job_id"], "running", host_id="mount-cause-host")
        scheduler.update_job_status(
            job["job_id"],
            "failed",
            failure_code=code,
            error_message=f"required volume mount failed: vol-a ({worker_nfs.CAUSE_TEXT[code]})",
        )
    finally:
        with scheduler._atomic_mutation() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (job["job_id"],))

    assert pages == [code], "the operator hears of every mount that failed"
    assert recorded == ([code] if counted else [])
