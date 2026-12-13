"""The root helper behind the unprivileged worker (worker_privileged, issue #65).

Commands are captured rather than run, so these tests need no root. The same code ran
for real on 2026-10-11 on the ASUS: LUKS provision/attach/detach/destroy, and attach
into a running container via open_tree/move_mount (rw and ro).
"""

import os
import stat
from types import SimpleNamespace

import pytest

import worker_privileged as wp


@pytest.fixture
def conf(tmp_path):
    return {
        **wp.load_config(str(tmp_path / "missing.conf")),
        "VOLUME_DIR": str(tmp_path / "volumes"),
        "VOLUME_KEY_DIR": str(tmp_path / "keys"),
    }


@pytest.fixture
def commands(monkeypatch):
    """Capture subprocess.run; per-command return codes via `commands.rc[name] = n`."""
    rec = SimpleNamespace(calls=[], rc={})

    def run(cmd, **kwargs):
        rec.calls.append(cmd)
        return SimpleNamespace(returncode=rec.rc.get(cmd[0], 0), stdout="", stderr=b"boom")

    monkeypatch.setattr(wp.subprocess, "run", run)
    return rec


def _req(op, **args):
    return {"v": wp.PROTOCOL, "op": op, "args": args}


def _names(calls):
    return [c[0] if c[0] != "cryptsetup" else f"cryptsetup {c[1]}" for c in calls]


# ── protocol ───────────────────────────────────────────────────────────


def test_protocol_mismatch_is_refused(conf):
    reply = wp.handle({"v": wp.PROTOCOL + 1, "op": "umount", "args": {}}, conf)
    assert reply["refused"] and "install.sh --update" in reply["error"]


def test_unknown_op_and_bad_args_are_refused(conf):
    assert wp.handle(_req("rm_rf"), conf)["refused"]
    assert wp.handle({"v": wp.PROTOCOL, "op": "umount", "args": ["x"]}, conf)["refused"]


def test_worker_without_helper_gets_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(wp, "SOCKET_PATH", str(tmp_path / "absent.sock"))
    monkeypatch.setattr(wp.os, "geteuid", lambda: 1000)
    reply = wp.call("umount", path="/mnt/xcelsior-nfs")
    assert not reply["ok"] and "install.sh --update" in reply["error"]


def test_pipe_caller_is_allowed_only_for_root(monkeypatch):
    r, w = os.pipe()
    try:
        monkeypatch.setattr(wp.os, "geteuid", lambda: 0)
        assert wp._peer_allowed(r)
        monkeypatch.setattr(wp.os, "geteuid", lambda: 1000)
        assert not wp._peer_allowed(r)
    finally:
        os.close(r)
        os.close(w)


# ── LUKS ───────────────────────────────────────────────────────────────


def test_provision_formats_luks2_aes_xts_512_and_mounts(conf, commands):
    reply = wp.handle(_req("luks_provision", volume_id="vol-abc123", size_gb=10), conf)
    assert reply["ok"], reply
    assert _names(commands.calls) == [
        "truncate",
        "cryptsetup luksFormat",
        "cryptsetup luksOpen",
        "mkfs.ext4",
        "mount",
    ]
    fmt = commands.calls[1]
    for flag, value in (
        ("--type", "luks2"),
        ("--cipher", "aes-xts-plain64"),
        ("--key-size", "512"),
        ("--hash", "sha256"),
    ):
        assert fmt[fmt.index(flag) + 1] == value
    assert commands.calls[0][:3] == ["truncate", "-s", "10G"]
    assert commands.calls[3][-1] == "/dev/mapper/xcelsior-vol-vol-abc123"
    assert reply["mount_point"] == os.path.join(conf["VOLUME_DIR"], "vol-abc123")


def test_provision_key_is_32_random_bytes_owner_only(conf, commands):
    wp.handle(_req("luks_provision", volume_id="keyvol", size_gb=1), conf)
    key = os.path.join(conf["VOLUME_KEY_DIR"], "keyvol.key")
    assert os.path.getsize(key) == 32
    assert stat.S_IMODE(os.stat(key).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(conf["VOLUME_KEY_DIR"]).st_mode) == 0o700


def test_provision_refuses_an_existing_volume_and_keeps_its_key(conf, commands):
    os.makedirs(conf["VOLUME_KEY_DIR"])
    key = os.path.join(conf["VOLUME_KEY_DIR"], "taken.key")
    open(key, "wb").write(b"k" * 32)
    reply = wp.handle(_req("luks_provision", volume_id="taken", size_gb=1), conf)
    assert reply["refused"] and os.path.exists(key) and commands.calls == []


def test_provision_failure_cleans_up_and_shreds_the_key(conf, commands):
    commands.rc["cryptsetup"] = 1
    reply = wp.handle(_req("luks_provision", volume_id="failfmt", size_gb=1), conf)
    assert not reply["ok"] and "cryptsetup" in reply["error"]
    assert [
        "shred",
        "-u",
        "-z",
        "-n",
        "3",
        os.path.join(conf["VOLUME_KEY_DIR"], "failfmt.key"),
    ] in commands.calls


@pytest.mark.parametrize("bad", ["../../etc", "a/b", "", "x" * 65, 7])
def test_volume_ids_are_validated(conf, commands, bad):
    assert wp.handle(_req("luks_provision", volume_id=bad, size_gb=1), conf)["refused"]
    assert commands.calls == []


@pytest.mark.parametrize("size", [0, -1, 16385, "10", 1.5])
def test_volume_size_is_validated(conf, commands, size):
    assert wp.handle(_req("luks_provision", volume_id="v1", size_gb=size), conf)["refused"]


def test_attach_needs_backing_file_and_key(conf, commands):
    assert wp.handle(_req("luks_attach", volume_id="nokey"), conf)["refused"]
    os.makedirs(conf["VOLUME_DIR"])
    os.makedirs(conf["VOLUME_KEY_DIR"])
    open(os.path.join(conf["VOLUME_DIR"], "v1.img"), "wb").close()
    open(os.path.join(conf["VOLUME_KEY_DIR"], "v1.key"), "wb").close()
    commands.rc["mountpoint"] = 1  # not mounted yet
    reply = wp.handle(_req("luks_attach", volume_id="v1"), conf)
    assert reply["ok"] and _names(commands.calls) == ["cryptsetup luksOpen", "mountpoint", "mount"]


def test_destroy_detaches_then_shreds_key_then_removes_backing(conf, commands, monkeypatch):
    os.makedirs(conf["VOLUME_DIR"])
    os.makedirs(conf["VOLUME_KEY_DIR"])
    backing = os.path.join(conf["VOLUME_DIR"], "v1.img")
    open(backing, "wb").close()
    open(os.path.join(conf["VOLUME_KEY_DIR"], "v1.key"), "wb").close()
    monkeypatch.setattr(wp, "_is_mountpoint", lambda p: True)
    real_exists = os.path.exists
    monkeypatch.setattr(
        wp.os.path, "exists", lambda p: p.startswith("/dev/mapper/") or real_exists(p)
    )
    assert wp.handle(_req("luks_destroy", volume_id="v1"), conf)["ok"]
    assert _names(commands.calls) == ["umount", "cryptsetup luksClose", "shred"]
    assert not real_exists(backing)


def test_destroy_keeps_the_backing_file_when_shred_fails(conf, commands):
    os.makedirs(conf["VOLUME_DIR"])
    os.makedirs(conf["VOLUME_KEY_DIR"])
    backing = os.path.join(conf["VOLUME_DIR"], "v1.img")
    open(backing, "wb").close()
    open(os.path.join(conf["VOLUME_KEY_DIR"], "v1.key"), "wb").close()
    commands.rc["shred"] = 1
    assert not wp.handle(_req("luks_destroy", volume_id="v1"), conf)["ok"]
    assert os.path.exists(backing)


def test_cleanup_is_best_effort(conf, monkeypatch):
    def explode(*a, **k):
        raise OSError("device busy")

    monkeypatch.setattr(wp.subprocess, "run", explode)
    assert wp.handle(_req("luks_cleanup", volume_id="v1"), conf)["ok"]


# ── NFS ─────────────────────────────────────────────────────────────────


@pytest.fixture
def no_mkdir(monkeypatch):
    monkeypatch.setattr(wp.os, "makedirs", lambda *a, **k: None)
    monkeypatch.setattr(wp, "_is_mountpoint", lambda p: False)


def test_volume_mount_uses_fixed_mount_point_and_safe_options(conf, commands, no_mkdir):
    reply = wp.handle(
        _req("nfs_mount", server="<mesh-ip>", export="/exports/volumes/v1", volume_id="v1"), conf
    )
    assert reply["ok"] and reply["mount_point"] == "/mnt/xcelsior-volumes/v1"
    cmd = commands.calls[0]
    assert cmd[:3] == ["mount", "-t", "nfs"] and cmd[-2:] == [
        "<mesh-ip>:/exports/volumes/v1",
        "/mnt/xcelsior-volumes/v1",
    ]
    opts = cmd[4].split(",")
    assert {"hard", "nosuid", "nodev"} <= set(opts) and "soft" not in opts


def test_options_from_config_gain_nosuid_nodev_and_select_nfs4(conf, commands, no_mkdir):
    conf["NFS_MOUNT_OPTS"] = "tcp,nfsvers=4.0,port=12049"
    wp.handle(_req("nfs_mount", server="<mesh-ip>", export="/exports/models"), conf)
    cmd = commands.calls[0]
    assert cmd[2] == "nfs4" and cmd[-1] == "/mnt/xcelsior-nfs"
    assert cmd[4].split(",")[-2:] == ["nosuid", "nodev"]


@pytest.mark.parametrize(
    "server,export,why",
    [
        ("8.8.8.8", "/exports/v1", "not on the mesh"),
        ("nfs.evil.example", "/exports/v1", "not listed"),
        ("<mesh-ip>", "/etc", "outside export roots"),
        ("<mesh-ip>", "relative/path", "not absolute"),
        ("<mesh-ip>;id", "/exports/v1", "shell metacharacters"),
    ],
)
def test_nfs_requests_are_validated(conf, commands, no_mkdir, server, export, why):
    assert wp.handle(_req("nfs_mount", server=server, export=export), conf)["refused"], why
    assert commands.calls == []


def test_listed_nfs_server_hostname_is_allowed(conf, commands, no_mkdir):
    conf["NFS_SERVERS"] = "nfs.xcelsior.internal"
    assert wp.handle(_req("nfs_mount", server="nfs.xcelsior.internal", export="/exports/m"), conf)[
        "ok"
    ]


def test_malformed_option_config_is_refused(conf, commands, no_mkdir):
    conf["NFS_MOUNT_OPTS"] = "hard,exec;id"
    assert wp.handle(_req("nfs_mount", server="<mesh-ip>", export="/exports/m"), conf)["refused"]


def test_umount_only_xcelsior_mounts(conf, commands, monkeypatch):
    monkeypatch.setattr(wp, "_is_mountpoint", lambda p: True)
    assert wp.handle(_req("umount", path="/mnt/xcelsior-volumes/v1", lazy=True), conf)["ok"]
    assert commands.calls == [["umount", "-l", "/mnt/xcelsior-volumes/v1"]]
    for path in ("/", "/home", "/mnt/xcelsior-volumes", "/mnt/xcelsior-volumes/../../etc"):
        assert wp.handle(_req("umount", path=path), conf)["refused"], path


# ── attach into a running job ──────────────────────────────────────────


def _inspect_as(monkeypatch, stdout, rc=0):
    monkeypatch.setattr(
        wp.subprocess,
        "run",
        lambda cmd, **k: SimpleNamespace(returncode=rc, stdout=stdout, stderr=""),
    )


@pytest.mark.parametrize("stdout", ["true 4242 ", "false 0 true", "true 4242 false"])
def test_attach_only_into_running_managed_containers(conf, monkeypatch, stdout):
    _inspect_as(monkeypatch, stdout)
    reply = wp.handle(
        _req(
            "container_attach", container="xcl-job1", source="/mnt/xcelsior-volumes/v1", dst="/data"
        ),
        conf,
    )
    assert reply["refused"]


@pytest.mark.parametrize(
    "dst", ["/", "/etc/cron.d", "/proc/1", "/data/../etc", "relative", "/usr/bin/x", "/run/secrets"]
)
def test_attach_destination_is_validated(conf, monkeypatch, dst):
    _inspect_as(monkeypatch, "true 4242 true")
    reply = wp.handle(
        _req("container_attach", container="xcl-job1", source="/mnt/xcelsior-volumes/v1", dst=dst),
        conf,
    )
    assert reply["refused"], dst


def test_attach_source_must_be_a_real_xcelsior_mount(conf, monkeypatch, tmp_path):
    _inspect_as(monkeypatch, "true 4242 true")
    os.makedirs(conf["VOLUME_DIR"])
    os.symlink("/etc", os.path.join(conf["VOLUME_DIR"], "sneaky"))
    for source in ("/etc", "/home/aaryn", os.path.join(conf["VOLUME_DIR"], "sneaky")):
        reply = wp.handle(
            _req("container_attach", container="xcl-job1", source=source, dst="/data"), conf
        )
        assert reply["refused"], source


def test_attach_mode_is_rw_or_ro(conf, monkeypatch):
    _inspect_as(monkeypatch, "true 4242 true")
    reply = wp.handle(
        _req(
            "container_attach",
            container="xcl-job1",
            source="/mnt/xcelsior-nfs",
            dst="/data",
            mode="exec",
        ),
        conf,
    )
    assert reply["refused"]


# ── exclusive GPU ──────────────────────────────────────────────────────


def test_pause_stops_ollama_and_terms_tier3(conf, monkeypatch):
    sent = []
    monkeypatch.setattr(wp, "_pids", lambda match: [11, 12] if match is wp._is_ollama else [21])
    monkeypatch.setattr(wp.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    reply = wp.handle(_req("gpu_tenants", action="pause"), conf)
    assert reply == {"ok": True, "stopped": [11, 12]}
    assert sent == [(11, 19), (12, 19), (21, 15)]


def test_resume_only_continues_ollama_pids(conf, monkeypatch):
    sent = []
    monkeypatch.setattr(wp, "_is_ollama", lambda pid: pid == 11)
    monkeypatch.setattr(wp.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    assert wp.handle(_req("gpu_tenants", action="resume", pids=[11, 1]), conf)["ok"]
    assert sent == [(11, 18)]
    assert wp.handle(_req("gpu_tenants", action="resume", pids=["1"]), conf)["refused"]
    assert wp.handle(_req("gpu_tenants", action="kill"), conf)["refused"]


# ── resource-abuse response ops (CVP-01 §3) ──────────────────────────


@pytest.fixture
def host_cmds(monkeypatch):
    """subprocess.run with canned stdout per executable, calls recorded."""
    rec = SimpleNamespace(calls=[], stdout={}, rc={})

    def run(cmd, **kwargs):
        rec.calls.append(cmd)
        out = rec.stdout.get(cmd[0], "")
        out = out(cmd) if callable(out) else out
        return SimpleNamespace(returncode=rec.rc.get(cmd[0], 0), stdout=out, stderr="")

    monkeypatch.setattr(wp.subprocess, "run", run)
    return rec


def test_gpu_power_cap_goes_to_the_device_minimum_and_restores_inside_its_range(conf, host_cmds):
    host_cmds.stdout["nvidia-smi"] = "200.00, 100.00, 240.00\n"
    reply = wp.handle(_req("gpu_power_limit", index=0, action="min"), conf)
    assert reply == {"ok": True, "previous_w": 200, "limit_w": 100}
    assert ["nvidia-smi", "-i", "0", "-pl", "100"] in host_cmds.calls
    host_cmds.stdout["nvidia-smi"] = "100.00, 100.00, 240.00\n"
    reply = wp.handle(_req("gpu_power_limit", index=0, action="restore", watts=200), conf)
    assert reply["ok"] and ["nvidia-smi", "-i", "0", "-pl", "200"] in host_cmds.calls
    # Already at the target: nothing is written.
    n = len(host_cmds.calls)
    assert wp.handle(_req("gpu_power_limit", index=0, action="min"), conf)["ok"]
    assert [c for c in host_cmds.calls[n:] if "-pl" in c] == []
    for bad in (
        {"index": 0, "action": "restore", "watts": 300},
        {"index": "0", "action": "min"},
        {"index": 0, "action": "max"},
        {"index": 0, "action": "restore", "watts": 99},
    ):
        assert wp.handle(_req("gpu_power_limit", **bad), conf)["refused"]


def test_upload_limit_is_one_rule_for_one_funded_address(conf, host_cmds):
    host_cmds.stdout["iptables"] = lambda cmd: "-N XCL-TENANT-THROTTLE\n" if "-S" in cmd else ""
    reply = wp.handle(_req("tenant_rate_limit", ip="172.30.243.7", mbps=5, action="apply"), conf)
    assert reply == {"ok": True, "mbps": 5}
    inserted = next(c for c in host_cmds.calls if "-I" in c)
    assert inserted[:6] == ["iptables", "-w", "5", "-I", "XCL-TENANT-THROTTLE", "1"]
    assert inserted[6:8] == ["-s", "172.30.243.7/32"]
    assert "--ctdir" in inserted and inserted[inserted.index("--ctdir") + 1] == "ORIGINAL"
    assert inserted[inserted.index("--hashlimit-above") + 1] == "610kb/s"
    assert inserted[-2:] == ["-j", "DROP"]
    # clear removes exactly the rules carrying that address
    host_cmds.stdout["iptables"] = lambda cmd: (
        "-N XCL-TENANT-THROTTLE\n-A XCL-TENANT-THROTTLE -s 172.30.243.7/32 -j DROP\n"
        "-A XCL-TENANT-THROTTLE -s 172.30.243.8/32 -j DROP\n"
        if "-S" in cmd
        else ""
    )
    reply = wp.handle(_req("tenant_rate_limit", ip="172.30.243.7", action="clear"), conf)
    assert reply == {"ok": True, "removed": 1}
    deleted = [c for c in host_cmds.calls if "-D" in c]
    assert deleted == [
        ["iptables", "-w", "5", "-D", "XCL-TENANT-THROTTLE", "-s", "172.30.243.7/32", "-j", "DROP"]
    ]


@pytest.mark.parametrize(
    "args",
    [
        {"ip": "172.30.242.7", "mbps": 5, "action": "apply"},  # restricted bridge: no limit there
        {"ip": "<mesh-ip>", "mbps": 5, "action": "apply"},
        {"ip": "172.30.243.7", "mbps": 0, "action": "apply"},
        {"ip": "172.30.243.7", "mbps": "5", "action": "apply"},
        {"ip": "172.30.243.7", "action": "flush"},
    ],
)
def test_upload_limit_refuses_other_addresses_and_shapes(conf, host_cmds, args):
    host_cmds.stdout["iptables"] = "-N XCL-TENANT-THROTTLE\n"
    assert wp.handle(_req("tenant_rate_limit", **args), conf)["refused"]
    assert not any("-I" in c or "-D" in c for c in host_cmds.calls)


def test_upload_limit_needs_the_provisioned_chain(conf, host_cmds):
    host_cmds.rc["iptables"] = 1
    reply = wp.handle(_req("tenant_rate_limit", ip="172.30.243.7", mbps=5, action="apply"), conf)
    assert reply["refused"] and "not provisioned" in reply["error"]


CONNTRACK = (
    "ipv4 2 tcp 6 431999 ESTABLISHED src=172.30.243.7 dst=203.0.113.9 sport=51000 dport=3333 "
    "src=203.0.113.9 dst=172.30.243.7 sport=3333 dport=51000 [ASSURED] mark=0 use=1\n"
    "ipv4 2 tcp 6 10 TIME_WAIT src=172.30.243.8 dst=203.0.113.9 sport=51001 dport=443 "
    "src=203.0.113.9 dst=172.30.243.8 sport=443 dport=51001 mark=0 use=1\n"
    "ipv4 2 udp 17 29 src=172.30.243.7 dst=1.1.1.1 sport=4000 dport=53 "
    "src=1.1.1.1 dst=172.30.243.7 sport=53 dport=4000 mark=0 use=1\n"
)


def test_net_snapshot_lists_only_that_address_tcp_original_direction(conf, host_cmds, monkeypatch):
    monkeypatch.setattr(wp, "_conntrack_lines", lambda: CONNTRACK.splitlines())
    reply = wp.handle(_req("tenant_net_snapshot", ip="172.30.243.7"), conf)
    assert reply == {
        "ok": True,
        "connections": [{"dst": "203.0.113.9", "dport": 3333, "state": "ESTABLISHED"}],
        "dropped": [],
    }
    assert not any(c[0] == "journalctl" for c in host_cmds.calls)  # funded: no drop log


def test_net_snapshot_reads_drop_log_for_the_restricted_bridge(conf, host_cmds, monkeypatch):
    monkeypatch.setattr(wp, "_conntrack_lines", lambda: [])
    host_cmds.stdout["journalctl"] = (
        "XCL-TENANT-DROP IN=xcl-tenant0 OUT=eth0 SRC=172.30.242.5 DST=203.0.113.9 PROTO=TCP SPT=4 DPT=3333\n"
        "XCL-TENANT-DROP IN=xcl-tenant0 OUT=eth0 SRC=172.30.242.6 DST=203.0.113.9 PROTO=TCP SPT=4 DPT=3333\n"
    )
    reply = wp.handle(_req("tenant_net_snapshot", ip="172.30.242.5"), conf)
    assert reply["dropped"] == [{"dst": "203.0.113.9", "dport": 3333}]
    assert wp.handle(_req("tenant_net_snapshot", ip="10.0.0.1"), conf)["refused"]


def test_net_snapshot_names_the_missing_conntrack_tool(monkeypatch):
    """Found on both fleet hosts 2026-11-13: no /proc/net/nf_conntrack and no
    conntrack binary. The helper died with a bare FileNotFoundError, and an
    empty list would have read as "no connections"."""
    monkeypatch.setattr(wp, "_CONNTRACK", "/nonexistent/nf_conntrack")

    def missing(*a, **k):
        raise FileNotFoundError(2, "No such file or directory", "conntrack")

    monkeypatch.setattr(wp.subprocess, "run", missing)
    with pytest.raises(wp.Refused, match="install the conntrack package"):
        wp._conntrack_lines()


def test_the_installer_provides_conntrack():
    from pathlib import Path

    text = (Path(__file__).parent.parent / "api/scripts/install.sh").read_text()
    assert "apt-get install -y -qq conntrack" in text


# ── Automatic Resume ───────────────────────────────────────────────────
# Run for real as root on 2026-12-13 (helper in-process): cuda-checkpoint on a
# job's CUDA process, the dump handed to the worker, the image installed into a
# fresh container that `docker start --checkpoint` then restored.

RESUME_ATTEMPT = "6f1c2a3b-0000-4000-8000-000000000001"


@pytest.fixture
def resume_conf(conf, tmp_path):
    binary = tmp_path / "cuda-checkpoint"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    return {**conf, "RESUME_DIR": str(tmp_path / "resume"), "CUDA_CHECKPOINT": str(binary)}


def _as_root_owned(monkeypatch):
    """Files the test made look root's, as Docker's dump is; record fchown."""
    real_stat, real_fstat = wp.os.stat, wp.os.fstat
    changed = []

    def rooted(st):
        values = list(st)
        values[stat.ST_UID] = 0
        return os.stat_result(values)

    monkeypatch.setattr(wp.os, "stat", lambda *a, **k: rooted(real_stat(*a, **k)))
    monkeypatch.setattr(wp.os, "fstat", lambda fd: rooted(real_fstat(fd)))
    monkeypatch.setattr(wp.os, "fchown", lambda fd, uid, gid: changed.append((fd, uid, gid)))
    _service_account(monkeypatch)
    return changed


def _service_account(monkeypatch):
    """The worker's service account, as the user database would return it.

    Faked, never looked up: a host without the account runs its worker as root,
    and `resume_own` then hands nothing over and checks nothing. The developer
    machine has the account and hosted CI does not, so a test that relied on
    the real lookup passed on one and failed on the other.
    """
    account = SimpleNamespace(pw_uid=1001, pw_gid=1001)
    monkeypatch.setattr(wp, "pwd", SimpleNamespace(getpwnam=lambda name: account))


def _docker(
    monkeypatch, *, inspect="", top="PID\n4242\n4343\n", states=None, info="/var/lib/docker"
):
    calls = []
    states = states or {}

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[:2] == ["docker", "inspect"]:
            return SimpleNamespace(returncode=0, stdout=inspect, stderr="")
        if cmd[:2] == ["docker", "top"]:
            return SimpleNamespace(returncode=0, stdout=top, stderr="")
        if cmd[:2] == ["docker", "info"]:
            return SimpleNamespace(returncode=0, stdout=info, stderr="")
        if "--get-state" in cmd:
            pid = int(cmd[-1])
            state = states.get(pid)
            return SimpleNamespace(returncode=0 if state else 1, stdout=state or "", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(wp.subprocess, "run", run)
    return calls


def test_cuda_checkpoint_runs_only_a_root_owned_binary(resume_conf, monkeypatch):
    _docker(monkeypatch, inspect="true 4242 true")
    reply = wp.handle(_req("cuda_checkpoint", container="xcl-a", action="state"), resume_conf)
    assert not reply["ok"] and "root-owned" in reply["error"]  # the test's file is not root's


def test_cuda_checkpoint_acts_on_the_one_cuda_process_it_finds_itself(resume_conf, monkeypatch):
    _as_root_owned(monkeypatch)
    calls = _docker(monkeypatch, inspect="true 4242 true", states={4343: "running"})
    reply = wp.handle(_req("cuda_checkpoint", container="xcl-a", action="state"), resume_conf)
    assert reply["ok"] and reply["pids"] == [{"pid": 4343, "state": "running"}]
    reply = wp.handle(_req("cuda_checkpoint", container="xcl-a", action="lock"), resume_conf)
    assert reply["ok"] and calls[-1][1:] == ["--action", "lock", "--pid", "4343"]


@pytest.mark.parametrize(
    "args,why",
    [
        ({"container": "xcl-a", "action": "kill"}, "invalid cuda action"),
        ({"container": "xcl-a; rm -rf /", "action": "state"}, "invalid container"),
    ],
)
def test_cuda_checkpoint_requests_are_validated(resume_conf, monkeypatch, args, why):
    _as_root_owned(monkeypatch)
    _docker(monkeypatch, inspect="true 4242 true")
    reply = wp.handle(_req("cuda_checkpoint", **args), resume_conf)
    assert reply["refused"] and why in reply["error"]


def test_cuda_checkpoint_refuses_unmanaged_containers_and_many_cuda_processes(
    resume_conf, monkeypatch
):
    _as_root_owned(monkeypatch)
    _docker(monkeypatch, inspect="true 4242 false")
    reply = wp.handle(_req("cuda_checkpoint", container="xcl-a", action="state"), resume_conf)
    assert reply["refused"] and "not a running xcelsior job container" in reply["error"]
    _docker(monkeypatch, inspect="true 4242 true", states={4242: "running", 4343: "running"})
    reply = wp.handle(_req("cuda_checkpoint", container="xcl-a", action="checkpoint"), resume_conf)
    assert reply["refused"] and "exactly one" in reply["error"]


def test_resume_own_hands_over_only_root_files_with_one_link(resume_conf, monkeypatch, tmp_path):
    changed = _as_root_owned(monkeypatch)
    attempt = tmp_path / "resume" / "job1" / RESUME_ATTEMPT
    (attempt / "dump" / "resume").mkdir(parents=True)
    (attempt / "dump" / "resume" / "pages-1.img").write_bytes(b"x")
    outside = tmp_path / "outside"
    outside.write_text("someone else's")
    os.link(outside, attempt / "dump" / "linked")  # a hard link the worker made
    os.symlink(outside, attempt / "dump" / "symlinked")
    reply = wp.handle(_req("resume_own", job_id="job1", attempt_id=RESUME_ATTEMPT), resume_conf)
    assert reply["ok"] and reply["owned"] == 3  # pages-1.img, resume/, dump/
    assert {(uid, gid) for _fd, uid, gid in changed} == {(1001, 1001)}


def test_resume_own_refuses_a_link_anywhere_in_the_path(resume_conf, monkeypatch, tmp_path):
    _service_account(monkeypatch)
    (tmp_path / "elsewhere" / RESUME_ATTEMPT).mkdir(parents=True)
    (tmp_path / "resume").mkdir()
    os.symlink(tmp_path / "elsewhere", tmp_path / "resume" / "job1")
    reply = wp.handle(_req("resume_own", job_id="job1", attempt_id=RESUME_ATTEMPT), resume_conf)
    assert reply["refused"] and "not a plain directory" in reply["error"]
    reply = wp.handle(_req("resume_own", job_id="../x", attempt_id=RESUME_ATTEMPT), resume_conf)
    assert reply["refused"]


def _staged(tmp_path):
    image = tmp_path / "resume" / "job1" / RESUME_ATTEMPT / "staging" / "image"
    image.mkdir(parents=True)
    (image / "pages-1.img").write_bytes(b"pages")
    (image / "inventory.img").write_bytes(b"inv")
    return image


def test_resume_install_copies_the_image_into_the_fresh_containers_checkpoints(
    resume_conf, monkeypatch, tmp_path
):
    _staged(tmp_path)
    cid = "a" * 64
    owners = []
    monkeypatch.setattr(wp.os, "fchown", lambda fd, uid, gid: owners.append((uid, gid)))
    _docker(
        monkeypatch,
        inspect=f"{cid} created true {RESUME_ATTEMPT}",
        info=str(tmp_path / "docker"),
    )
    reply = wp.handle(
        _req(
            "resume_install",
            container="xcl-a",
            job_id="job1",
            attempt_id=RESUME_ATTEMPT,
            name="resume",
        ),
        resume_conf,
    )
    assert reply["ok"] and reply["installed"] == 2
    dst = tmp_path / "docker" / "containers" / cid / "checkpoints" / "resume"
    assert (dst / "pages-1.img").read_bytes() == b"pages"
    assert stat.S_IMODE((dst / "pages-1.img").stat().st_mode) == 0o600
    assert owners == [(0, 0), (0, 0)]


@pytest.mark.parametrize(
    "inspect",
    [
        f"{'a' * 64} running true {RESUME_ATTEMPT}",  # already started
        f"{'a' * 64} created false {RESUME_ATTEMPT}",  # not ours
        f"{'a' * 64} created true another-attempt",  # another attempt's
        f"../../etc created true {RESUME_ATTEMPT}",  # not a container id
    ],
)
def test_resume_install_only_fills_a_created_container_of_that_attempt(
    resume_conf, monkeypatch, tmp_path, inspect
):
    _staged(tmp_path)
    _docker(monkeypatch, inspect=inspect, info=str(tmp_path / "docker"))
    reply = wp.handle(
        _req(
            "resume_install",
            container="xcl-a",
            job_id="job1",
            attempt_id=RESUME_ATTEMPT,
            name="resume",
        ),
        resume_conf,
    )
    assert reply["refused"] and not (tmp_path / "docker").exists()


def test_resume_install_refuses_a_link_in_the_image(resume_conf, monkeypatch, tmp_path):
    image = _staged(tmp_path)
    os.symlink("/etc/shadow", image / "core-1.img")
    monkeypatch.setattr(wp.os, "fchown", lambda fd, uid, gid: None)
    _docker(
        monkeypatch,
        inspect=f"{'a' * 64} created true {RESUME_ATTEMPT}",
        info=str(tmp_path / "docker"),
    )
    reply = wp.handle(
        _req(
            "resume_install",
            container="xcl-a",
            job_id="job1",
            attempt_id=RESUME_ATTEMPT,
            name="resume",
        ),
        resume_conf,
    )
    assert reply["refused"] and "unexpected entry" in reply["error"]
