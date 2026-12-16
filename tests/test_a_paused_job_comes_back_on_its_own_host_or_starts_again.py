"""Automatic Resume, Phase 1: the engine in criu_hosts.py, with Docker and the root
helper replaced by fakes. The same code ran for real on an RTX 2060 host on
2026-12-13 with the hardened batch launch (read-only root, user 1000, tmpfs,
restricted egress): saved, refused with a wrong key and a changed image, restored
into a fresh container, and started cold after a refused restore.
"""

from __future__ import annotations

import copy
import json
import secrets
from pathlib import Path

import pytest

import criu_hosts as ch

JOB = "job123"
ATT = "6f1c2a3b-0000-4000-8000-000000000001"
NAME = f"xcl-{JOB}-{ATT[:8]}"
HOLDER = ch.holder_name(NAME)
FENCE = 4
CDI = "nvidia.com/gpu=GPU-11111111-2222-3333-4444-555555555555"
IMAGE = "example/train:1"
DRIVER = "580.65.06"


class FakeDocker:
    """Containers by name; the API and CLI calls criu_hosts makes, recorded."""

    def __init__(self) -> None:
        self.containers: dict[str, dict] = {}
        self.calls: list[list[str]] = []
        self.fail: dict[str, str] = {}  # CLI verb ("commit", "start", ...) -> stderr
        self.created: list[dict] = []

    def add(self, name: str, *, running: bool, attempt: str = ATT, mode: str = "") -> dict:
        record = {
            "Id": f"{name}-id",
            "Name": f"/{name}",
            "State": {"Running": running, "Status": "running" if running else "exited"},
            "Config": {
                "Image": IMAGE,
                "Hostname": "abc",
                "Labels": {"ai.xcelsior.managed": "true", "ai.xcelsior.attempt_id": attempt},
            },
            "HostConfig": {
                "NetworkMode": mode,
                "RestartPolicy": {"Name": "on-failure", "MaximumRetryCount": 3},
                "Binds": ["/mnt/xcelsior-volumes/v1:/data:rw"],
                "Tmpfs": {"/tmp": "rw,noexec,nosuid,size=1g"},
            },
            "Mounts": [],
        }
        self.containers[name] = record
        return record

    def api(self, method: str, path: str, body=None, timeout: float = 60.0):
        if method == "GET" and path.startswith("/containers/") and path.endswith("/json"):
            name = path[len("/containers/") : -len("/json")]
            record = self.containers.get(name)
            return (200, copy.deepcopy(record)) if record else (404, None)
        if method == "POST" and path.startswith("/containers/create?name="):
            name = path.split("=", 1)[1]
            if name in self.containers:
                return 409, {"message": "name in use"}
            self.created.append(body)
            labels = (body or {}).get("Labels") or {}
            self.containers[name] = {
                "Id": f"{name}-new",
                "State": {"Running": False, "Status": "created"},
                "Config": {"Labels": labels},
                "HostConfig": dict((body or {}).get("HostConfig") or {}),
            }
            return 201, {"Id": f"{name}-new"}
        return 500, "unexpected"

    def run(self, cmd: list[str], timeout: float = 15.0):
        self.calls.append(list(cmd))
        verb = cmd[1] if cmd[1] != "checkpoint" else f"checkpoint {cmd[2]}"
        if verb in self.fail:
            return 1, "", self.fail[verb]
        if verb == "checkpoint create":
            dump = Path(cmd[3].split("=", 1)[1]) / cmd[5]
            dump.mkdir(parents=True)
            (dump / "pages-1.img").write_bytes(secrets.token_bytes(4096))
            (dump / "inventory.img").write_bytes(b"inventory")
            self._state(cmd[4], running=False)
        elif verb == "start":
            self._state(cmd[-1], running=True)
        elif verb == "rename":
            self.containers[cmd[3]] = self.containers.pop(cmd[2])
        elif verb == "rm":
            for name in cmd[3:]:
                self.containers.pop(name, None)
        elif verb == "update":
            name, flag = cmd[-1], cmd[3]
            if name in self.containers:
                policy, _, retries = flag.partition(":")
                self.containers[name]["HostConfig"]["RestartPolicy"] = {
                    "Name": policy,
                    "MaximumRetryCount": int(retries or 0),
                }
        return 0, "", ""

    def _state(self, name: str, *, running: bool) -> None:
        self.containers[name]["State"] = {
            "Running": running,
            "Status": "running" if running else "exited",
        }

    def verbs(self) -> list[str]:
        return [" ".join(c[1:3]) if c[1] == "checkpoint" else c[1] for c in self.calls]


class FakeHelper:
    """The root helper's Automatic Resume operations."""

    def __init__(self, pids: int = 1) -> None:
        self.pids = pids
        self.calls: list[tuple[str, dict]] = []
        self.reply: dict[tuple[str, str], dict] = {}
        self.state = "running"

    def __call__(self, op: str, **args) -> dict:
        self.calls.append((op, args))
        action = args.get("action", "")
        if (op, action) in self.reply:
            return self.reply[(op, action)]
        if op == "cuda_checkpoint" and action == "state":
            return {
                "ok": True,
                "pids": [{"pid": 100 + i, "state": self.state} for i in range(self.pids)],
            }
        if op == "cuda_checkpoint":
            self.state = {"lock": "locked", "checkpoint": "checkpointed", "restore": "locked"}.get(
                action, "running"
            )
        return {"ok": True}

    def actions(self) -> list[str]:
        return [a.get("action", op) for op, a in self.calls if op == "cuda_checkpoint"]


@pytest.fixture
def docker():
    d = FakeDocker()
    holder = d.add(HOLDER, running=True)
    holder["HostConfig"]["NetworkMode"] = "xcelsior-tenant"
    d.add(NAME, running=True, mode=f"container:{holder['Id']}")
    return d


def _pause(docker, helper, root, key):
    return ch.pause_job(
        job_id=JOB,
        attempt_id=ATT,
        fencing_token=FENCE,
        container_name=NAME,
        key=key,
        privd=helper,
        run=docker.run,
        api=docker.api,
        root=root,
    )


def _restore(docker, helper, root, key, fence=FENCE):
    return ch.restore_job(
        job_id=JOB,
        attempt_id=ATT,
        fencing_token=fence,
        container_name=NAME,
        key=key,
        privd=helper,
        run=docker.run,
        api=docker.api,
        root=root,
        driver=lambda: DRIVER,
    )


# ── who is protected ───────────────────────────────────────────────────


def test_holder_and_parked_names_never_match_the_agents_job_filter():
    for name in (NAME, "xcl-xcl-a", "xcl-job-xcl-1234"):
        assert "xcl-" not in ch.holder_name(name)
        assert "xcl-" not in ch.parked_name(name)
    assert ch.holder_name(NAME) != ch.parked_name(NAME)


def _argv(*extra: str) -> list[str]:
    return [
        "docker",
        "run",
        "-d",
        "--name",
        NAME,
        "--read-only",
        *extra,
        IMAGE,
        "python",
        "train.py",
    ]


@pytest.mark.parametrize(
    "enabled,probe,interactive,gpus,argv,reason",
    [
        (False, {}, False, 1, _argv("--device", CDI), "off"),
        (
            True,
            {"checkpoint_class": "docker-criu"},
            False,
            1,
            _argv("--device", CDI),
            "no_checkpoint_stack",
        ),
        (
            True,
            {"checkpoint_class": "gpu-criu", "gpu_checkpoint_ready": False},
            False,
            1,
            _argv("--device", CDI),
            "no_checkpoint_stack",
        ),
        (True, None, True, 1, _argv("--device", CDI), "interactive"),
        (True, None, False, 2, _argv("--device", CDI, "--device", CDI), "gpu_count"),
        (True, None, False, 1, _argv("--device", CDI, "--runtime", "runsc"), "runtime"),
        (True, None, False, 1, _argv("--gpus", '"device=GPU-1"'), "gpu_not_cdi"),
        (True, None, False, 1, _argv("--device", CDI), "protected"),
    ],
)
def test_only_a_single_cdi_gpu_batch_job_under_runc_is_protected(
    enabled, probe, interactive, gpus, argv, reason
):
    if probe is None:
        probe = {"checkpoint_class": "docker-criu", "gpu_checkpoint_ready": True}
    assert (
        ch.resume_launch_reason(
            enabled=enabled, probe=probe, interactive=interactive, num_gpus=gpus, docker_args=argv
        )
        == reason
    )


def test_every_reason_the_engine_reports_is_one_the_control_plane_knows():
    assert ch.RESUME_REASONS == {
        "protected",
        "off",
        "no_checkpoint_stack",
        "interactive",
        "gpu_count",
        "gpu_not_cdi",
        "runtime",
        "launch_shape",
        "no_holder",
        "cuda_processes",
        "unsupported_memory",
        "checkpoint_failed",
        "restore_failed",
        "no_key",
    }
    assert ch.ResumeRefused("not-a-reason").reason == "restore_failed"


def test_the_holder_takes_every_network_flag_and_the_job_joins_it():
    command = ["python", "serve.py", "-p", "9000", "--dns", "x"]
    argv = [
        "docker", "run", "-d", "--name", NAME, "--read-only",
        "-p", "40001:8000", "--publish=40002:8001", "--network", "xcelsior-tenant",
        "--dns", "10.0.0.1", "--device", CDI, "-e", "A=1",
        IMAGE, *command,
    ]  # fmt: skip
    job, holder = ch.split_launch_for_holder(
        argv, image=IMAGE, command=command, container_name=NAME
    )
    options = job[3 : job.index(IMAGE)]
    assert job[job.index(IMAGE) :] == [IMAGE, *command]  # the job's own -p is untouched
    assert "-p" not in options and "--dns" not in options
    assert not any(o.startswith("--publish") for o in options)
    assert options[-2:] == ["--network", f"container:{HOLDER}"]
    assert ["--device", CDI] == options[options.index("--device") : options.index("--device") + 2]
    for flag in ("-p", "40001:8000", "--publish=40002:8001", "xcelsior-tenant", "10.0.0.1"):
        assert flag in holder
    assert holder[:5] == ["docker", "run", "-d", "--name", HOLDER]
    assert "--device" not in holder and "--cap-drop" in holder and "--read-only" in holder
    assert holder[-3:] == ["sleep", IMAGE, "infinity"]


def test_a_launch_of_another_shape_is_not_split():
    assert (
        ch.split_launch_for_holder(
            ["docker", "create", NAME, IMAGE], image=IMAGE, command=None, container_name=NAME
        )
        is None
    )
    assert (
        ch.split_launch_for_holder(
            _argv("--device", CDI),
            image="other:image",
            command=["python", "train.py"],
            container_name=NAME,
        )
        is None
    )
    assert (
        ch.split_launch_for_holder(
            _argv("--device", CDI, "-p"),
            image=IMAGE,
            command=["python", "train.py"],
            container_name=NAME,
        )
        is None
    )


def test_the_fresh_container_keeps_the_sources_anonymous_volumes_and_joins_the_holder():
    source = FakeDocker().add(NAME, running=False)
    source["Mounts"] = [
        {"Type": "volume", "Name": "abc123", "Destination": "/cache"},
        {"Type": "bind", "Source": "/mnt/xcelsior-volumes/v1", "Destination": "/data"},
        {"Type": "volume", "Name": "tmpvol", "Destination": "/tmp"},
    ]
    body = ch.fresh_container_body(source, image="xcelsior-resume:x", holder_id="h1")
    host = body["HostConfig"]
    assert body["Image"] == "xcelsior-resume:x" and "Hostname" not in body
    assert host["NetworkMode"] == "container:h1" and host["PortBindings"] == {}
    assert host["RestartPolicy"] == {"Name": "no", "MaximumRetryCount": 0}
    assert host["Mounts"] == [{"Type": "volume", "Source": "abc123", "Target": "/cache"}]
    assert host["Binds"] == ["/mnt/xcelsior-volumes/v1:/data:rw"]


def test_a_restart_policy_it_does_not_know_becomes_no():
    assert (
        ch._restart_flag({"restart_policy": {"Name": "on-failure", "MaximumRetryCount": 3}})
        == "on-failure:3"
    )
    assert ch._restart_flag({"restart_policy": {"Name": "always; rm -rf /"}}) == "no"
    assert (
        ch._restart_flag({"restart_policy": {"Name": "on-failure", "MaximumRetryCount": "3"}})
        == "on-failure"
    )
    assert ch._restart_flag({}) == "no"


# ── sealing ────────────────────────────────────────────────────────────


def test_a_saved_image_opens_only_with_its_key_its_fence_and_its_bytes(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    directory = tmp_path / JOB / ATT
    assert sorted(p.name for p in directory.iterdir()) == ["image.enc", "manifest.json"]
    blob = (directory / "image.enc").read_bytes()
    assert b"inventory" not in blob  # encrypted at rest

    with pytest.raises(ch.ResumeRefused, match="failed verification"):
        ch._verified_manifest(tmp_path, JOB, ATT, FENCE, secrets.token_bytes(32))
    with pytest.raises(ch.ResumeRefused, match="failed verification"):
        ch._verified_manifest(tmp_path, JOB, ATT, FENCE + 1, key)  # the fence is in the key
    manifest = ch._verified_manifest(tmp_path, JOB, ATT, FENCE, key)
    ident = ch._ident(JOB, ATT, FENCE)

    changed = bytearray(blob)
    changed[len(changed) // 2] ^= 0xFF
    (directory / "image.enc").write_bytes(bytes(changed))
    with pytest.raises(ch.ResumeRefused, match="does not match"):
        ch.open_resume_image(directory / "image.enc", manifest, key, ident, tmp_path / "out1")
    assert not (tmp_path / "out1").exists()

    (directory / "image.enc").write_bytes(blob)
    ch.open_resume_image(directory / "image.enc", manifest, key, ident, tmp_path / "out2")
    assert (tmp_path / "out2" / "image" / "inventory.img").read_bytes() == b"inventory"
    assert json.loads((tmp_path / "out2" / "container.json").read_text())["Name"] == f"/{NAME}"

    edited = dict(manifest, restart_policy={"Name": "always"})
    (directory / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ch.ResumeRefused, match="failed verification"):
        ch._verified_manifest(tmp_path, JOB, ATT, FENCE, key)


# ── pause ──────────────────────────────────────────────────────────────


def test_a_pause_stops_the_container_only_after_cuda_is_saved(tmp_path, docker):
    helper = FakeHelper()
    result = _pause(docker, helper, tmp_path, secrets.token_bytes(32))
    assert result["ok"] and result["stopped"] and result["cuda_processes"] == 1
    assert helper.actions() == ["state", "lock", "checkpoint"]
    assert docker.verbs() == ["update", "checkpoint create", "commit"]
    assert docker.calls[0][-2:] == ["no", NAME]  # Docker must not restart it on exit
    manifest = json.loads((tmp_path / JOB / ATT / "manifest.json").read_text())
    assert manifest["restart_policy"] == {"Name": "on-failure", "MaximumRetryCount": 3}
    assert manifest["fencing_token"] == FENCE and manifest["holder_name"] == HOLDER


def test_a_pause_refused_before_the_dump_leaves_the_job_running_as_it_was(tmp_path, docker):
    helper = FakeHelper()
    helper.reply[("cuda_checkpoint", "checkpoint")] = {
        "ok": False,
        "error": "cuda-checkpoint checkpoint failed: operation not supported",
    }
    result = _pause(docker, helper, tmp_path, secrets.token_bytes(32))
    assert not result["ok"] and result["reason"] == "unsupported_memory"
    assert not result["stopped"] and result["job_running"]
    assert helper.actions()[-1] == "unlock"
    assert "checkpoint create" not in docker.verbs()
    assert docker.containers[NAME]["State"]["Running"]
    assert not (tmp_path / JOB / ATT).exists()


def test_a_job_with_more_than_one_cuda_process_is_never_frozen(tmp_path, docker):
    helper = FakeHelper(pids=2)
    result = _pause(docker, helper, tmp_path, secrets.token_bytes(32))
    assert result["reason"] == "cuda_processes"
    assert helper.actions() == ["state"] and docker.calls == []


def test_a_job_outside_a_holder_or_without_a_key_is_not_paused(tmp_path, docker):
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, b"")["reason"] == "no_key"
    docker.containers[NAME]["HostConfig"]["NetworkMode"] = "bridge"
    assert _pause(docker, helper, tmp_path, secrets.token_bytes(32))["reason"] == "no_holder"
    assert helper.calls == [] and docker.calls == []


def test_a_pause_that_fails_after_the_dump_gives_the_restart_policy_back(tmp_path, docker):
    docker.fail["commit"] = "no space left on device"
    result = _pause(docker, FakeHelper(), tmp_path, secrets.token_bytes(32))
    assert not result["ok"] and result["stopped"]
    # Docker starts it again from the beginning on boot, as without a pause.
    assert docker.containers[NAME]["HostConfig"]["RestartPolicy"] == {
        "Name": "on-failure",
        "MaximumRetryCount": 3,
    }
    assert not (tmp_path / JOB / ATT).exists()


# ── restore ────────────────────────────────────────────────────────────


def test_a_restored_job_runs_in_a_fresh_container_with_its_own_policy(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    docker.calls.clear()
    result = _restore(docker, helper, tmp_path, key)
    assert result["ok"], result
    fresh = docker.containers[NAME]
    assert fresh["Id"] == f"{NAME}-new" and fresh["State"]["Running"]
    assert fresh["HostConfig"]["NetworkMode"] == f"container:{HOLDER}-id"
    assert fresh["HostConfig"]["RestartPolicy"] == {"Name": "on-failure", "MaximumRetryCount": 3}
    assert docker.created[-1]["Image"] == ch.snapshot_image(NAME)
    assert ch.parked_name(NAME) not in docker.containers  # the source is gone
    assert helper.actions()[-2:] == ["restore", "unlock"]
    assert (
        "resume_install",
        {"container": NAME, "job_id": JOB, "attempt_id": ATT, "name": "resume"},
    ) in helper.calls
    assert not (tmp_path / JOB / ATT).exists()
    assert ["docker", "rmi", ch.snapshot_image(NAME)] not in docker.calls  # the copy runs from it


def test_a_gpu_job_that_comes_back_proves_the_machine_can_save_one_under_its_driver(
    tmp_path, docker
):
    assert not ch.gpu_checkpoint_proven(DRIVER, root=tmp_path)
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    assert not ch.gpu_checkpoint_proven(DRIVER, root=tmp_path), "a save alone proves nothing"
    assert _restore(docker, helper, tmp_path, key)["ok"]
    assert ch.gpu_checkpoint_proven(DRIVER, root=tmp_path)
    assert not ch.gpu_checkpoint_proven(
        "590.10.01", root=tmp_path
    ), "a new driver must prove it again"


def test_a_restore_that_fails_proves_nothing(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    docker.fail["start"] = "criu failed"
    assert not _restore(docker, helper, tmp_path, key)["ok"]
    assert not ch.gpu_checkpoint_proven(DRIVER, root=tmp_path)


def test_a_failed_restore_gives_the_source_its_name_back_and_keeps_the_image(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    source_id = docker.containers[NAME]["Id"]
    docker.fail["start"] = "criu failed: type NOTIFY errno 0"
    result = _restore(docker, helper, tmp_path, key)
    assert not result["ok"] and "docker start --checkpoint" in result["error"]
    assert docker.containers[NAME]["Id"] == source_id  # renamed back, not removed
    assert ch.parked_name(NAME) not in docker.containers
    assert ch.pending_resume(JOB, ATT, root=tmp_path) is not None
    assert not (tmp_path / JOB / ATT / "staging").exists()


def test_a_restore_never_takes_the_name_from_a_container_of_another_attempt(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    docker.containers[NAME]["Config"]["Labels"]["ai.xcelsior.attempt_id"] = "someone-else"
    docker.calls.clear()
    result = _restore(docker, helper, tmp_path, key)
    assert not result["ok"] and "another attempt" in result["error"]
    assert "rename" not in docker.verbs() and "rm" not in docker.verbs()


def test_a_missing_holder_is_made_again_from_its_saved_record(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    del docker.containers[HOLDER]
    result = _restore(docker, helper, tmp_path, key)
    assert result["ok"], result
    assert docker.containers[HOLDER]["Id"] == f"{HOLDER}-new"
    assert docker.containers[NAME]["HostConfig"]["NetworkMode"] == f"container:{HOLDER}-new"


# ── cold restart and cleanup ───────────────────────────────────────────


def test_a_cold_restart_starts_only_this_attempts_stopped_container(tmp_path, docker):
    key = secrets.token_bytes(32)
    assert _pause(docker, FakeHelper(), tmp_path, key)["ok"]
    docker.containers[HOLDER]["State"] = {"Running": False, "Status": "exited"}
    cold = ch.cold_restart(
        job_id=JOB,
        attempt_id=ATT,
        container_name=NAME,
        run=docker.run,
        api=docker.api,
        root=tmp_path,
    )
    assert cold["ok"]
    assert (
        docker.containers[NAME]["State"]["Running"]
        and docker.containers[HOLDER]["State"]["Running"]
    )
    assert docker.containers[NAME]["HostConfig"]["RestartPolicy"]["Name"] == "on-failure"

    other = FakeDocker()
    other.add(NAME, running=False, attempt="someone-else")
    refused = ch.cold_restart(
        job_id=JOB, attempt_id=ATT, container_name=NAME, run=other.run, api=other.api, root=tmp_path
    )
    assert not refused["ok"] and other.calls == []


def test_a_cold_restart_with_no_saved_manifest_keeps_the_containers_restart_policy(
    tmp_path, docker
):
    docker.add(HOLDER, running=True, attempt=ATT)
    docker.add(NAME, running=False, attempt=ATT)
    docker.containers[NAME]["HostConfig"]["RestartPolicy"] = {
        "Name": "unless-stopped",
        "MaximumRetryCount": 0,
    }
    cold = ch.cold_restart(
        job_id=JOB,
        attempt_id=ATT,
        container_name=NAME,
        run=docker.run,
        api=docker.api,
        root=tmp_path,
    )
    assert cold["ok"], cold
    assert "update" not in docker.verbs()
    assert docker.containers[NAME]["HostConfig"]["RestartPolicy"]["Name"] == "unless-stopped"


def test_discarding_a_paused_attempt_deletes_its_image_and_snapshot(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    sha = ch.pending_resume(JOB, ATT, root=tmp_path)["blob_sha256"]
    gone = ch.discard_resume(JOB, ATT, privd=helper, run=docker.run, root=tmp_path)
    assert gone == {"discarded": True, "blob_sha256": sha}
    assert ["docker", "rmi", ch.snapshot_image(NAME)] in docker.calls
    assert ("resume_own", {"job_id": JOB, "attempt_id": ATT}) in helper.calls


def test_an_unsafe_id_is_never_a_path(tmp_path):
    assert ch.pending_resume("../etc", ATT, root=tmp_path) is None
    assert ch.discard_resume("../etc", ATT, privd=FakeHelper(), root=tmp_path)["discarded"] is False


def test_each_snapshot_is_labelled_and_superseded_ones_are_pruned(tmp_path, docker):
    key = secrets.token_bytes(32)
    helper = FakeHelper()
    assert _pause(docker, helper, tmp_path, key)["ok"]
    commit = next(c for c in docker.calls if c[1] == "commit")
    assert commit[3:5] == ["--change", f"LABEL {ch.SNAPSHOT_LABEL}={NAME}"]
    assert _restore(docker, helper, tmp_path, key)["ok"]
    prune = ch.prune_snapshots_command(NAME)
    assert prune == [
        "docker",
        "image",
        "prune",
        "-f",
        "--filter",
        f"label={ch.SNAPSHOT_LABEL}={NAME}",
    ]
    # Only once the source that ran from the previous snapshot is gone.
    assert docker.calls.index(prune) > docker.calls.index(
        ["docker", "rm", "-f", ch.parked_name(NAME)]
    )
