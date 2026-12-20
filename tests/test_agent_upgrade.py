"""The worker's self-update installs only a signed release.

An ``upgrade_agent`` command says "upgrade". What gets installed is whatever
the signed release manifest names, fetched from the host's own configured
source and verified against the release key the agent carries. These tests run
the agent against this checkout's real manifest, signature and files, served
by the real ``/static`` route.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import worker_agent  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "api" / "scripts"
MANIFEST = worker_agent.RELEASE_MANIFEST
#: The host's configured release source. Requests to it are answered by this
#: checkout's own /static route; nothing leaves the test process.
SOURCE = "https://xcelsior.ca"


def _signer():
    spec = importlib.util.spec_from_file_location(
        "sign_static_agent", SCRIPTS / "sign-static-agent.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Served:
    """A response with the three things the agent reads from one."""

    def __init__(self, status_code: int, body: bytes, headers: dict):
        self.status_code = status_code
        self.headers = headers
        self._body = body

    def iter_content(self, chunk_size=64 * 1024):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A host one release behind: every file it runs differs from the release.

    The agent and its files live in ``tmp_path``, so the checkout is never
    written. ``host.tamper[name]`` changes what the source serves for one file
    (a callable taking and returning ``(status, body, headers)``).
    """
    from fastapi.testclient import TestClient

    from api import app

    static = TestClient(app)
    release = _signer().SIGNABLE
    agent = tmp_path / "worker_agent.py"
    agent.write_bytes(b"# the agent this host runs now\n")
    for name in release:
        if name != "worker_agent.py":
            (tmp_path / name).write_bytes(b"# previous\n")
    monkeypatch.setattr(worker_agent, "__file__", str(agent))
    monkeypatch.setattr(worker_agent, "_sibling_module_dir", lambda _name: tmp_path)
    monkeypatch.setenv("XCELSIOR_RELEASE_URL", SOURCE)
    monkeypatch.delenv("XCELSIOR_ALLOW_INSECURE_UPGRADE", raising=False)

    state = SimpleNamespace(
        dir=tmp_path, agent=agent, files=release, fetched=[], exits=[], tamper={}
    )
    monkeypatch.setattr(worker_agent.os, "_exit", lambda code: state.exits.append(code))
    # The exit for a restart sets the shutdown flag; os._exit is not real here.
    monkeypatch.setattr(worker_agent, "_shutdown", threading.Event())

    def _get(url, timeout=None, stream=None, allow_redirects=True):
        assert allow_redirects is False, "a release download must not follow redirects"
        state.fetched.append(url)
        name = url.rsplit("/", 1)[-1]
        resp = static.get("/static/" + name)
        answer = (resp.status_code, resp.content, dict(resp.headers))
        if name in state.tamper:
            answer = state.tamper[name](*answer)
        return _Served(*answer)

    monkeypatch.setattr(worker_agent.requests, "get", _get)
    return state


def _released(name: str) -> bytes:
    return _signer().source(name).read_bytes()


def _untouched(host) -> bool:
    return host.agent.read_bytes() == b"# the agent this host runs now\n" and all(
        (host.dir / name).read_bytes() == b"# previous\n"
        for name in host.files
        if name != "worker_agent.py"
    )


def test_an_upgrade_installs_the_signed_release_and_restarts(host):
    worker_agent._handle_upgrade_agent({"version": worker_agent.VERSION})

    assert host.exits == [0], "the agent exits so systemd starts the new bytes"
    for name in host.files:
        assert (host.dir / name).read_bytes() == _released(name), name
    assert (host.dir / "worker_agent.py.bak").read_bytes() == b"# the agent this host runs now\n"
    assert (host.dir / "security.py.bak").read_bytes() == b"# previous\n"
    assert (host.dir / ".upgrade_boot").is_file()
    assert not list(host.dir.glob("*.new"))


def test_a_command_cannot_name_what_is_installed_or_where_it_comes_from(host):
    """The fields an agent before 2.6.0 obeyed are ignored by this one."""
    planted = b"# not a release\n"
    worker_agent._handle_upgrade_agent(
        {
            "url": "https://elsewhere.example/static/worker_agent.py",
            "sha256": hashlib.sha256(planted).hexdigest(),
            "modules": {"security.py": hashlib.sha256(planted).hexdigest()},
            "min_version": "0.0.1",
        }
    )

    assert host.exits == [0]
    assert host.fetched and all(url.startswith(SOURCE + "/static/") for url in host.fetched)
    assert host.agent.read_bytes() == _released("worker_agent.py")
    assert (host.dir / "security.py").read_bytes() == _released("security.py")


def test_a_manifest_without_a_signature_is_refused(host):
    def _strip(status, body, headers):
        return status, body, {k: v for k, v in headers.items() if "signature" not in k.lower()}

    host.tamper[MANIFEST] = _strip
    assert worker_agent._handle_upgrade_agent({"version": worker_agent.VERSION}) is False
    assert host.exits == [] and _untouched(host)
    assert host.fetched == [f"{SOURCE}/static/{MANIFEST}"], "nothing is fetched on its word"


def test_a_manifest_changed_after_it_was_signed_is_refused(host):
    def _edit(status, body, headers):
        return status, body.replace(worker_agent.VERSION.encode(), b"9.9.9"), headers

    host.tamper[MANIFEST] = _edit
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.exits == [] and _untouched(host)


def test_a_manifest_signed_with_another_key_is_refused(host):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    other = Ed25519PrivateKey.generate()

    def _resign(status, body, headers):
        # A well-formed manifest for a newer version, validly signed, by a key
        # that is not the release key.
        forged = body.replace(worker_agent.VERSION.encode(), b"99.0.0")
        headers = dict(headers)
        for key in list(headers):
            if "signature" in key.lower():
                headers[key] = base64.b64encode(other.sign(forged)).decode()
        return status, forged, headers

    host.tamper[MANIFEST] = _resign
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.exits == [] and _untouched(host)


def test_a_signed_release_older_than_the_agent_is_refused(host, monkeypatch):
    """A release that was signed once stays signed. Replaying it is a downgrade."""
    monkeypatch.setattr(worker_agent, "VERSION", "99.0.0")
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.exits == [] and _untouched(host)


def test_a_command_for_a_version_that_is_not_the_one_released_is_refused(host):
    assert worker_agent._handle_upgrade_agent({"version": "99.0.0"}) is False
    assert worker_agent._handle_upgrade_agent({"version": "latest"}) is False
    assert host.exits == [] and _untouched(host)


def test_a_file_that_is_not_the_released_one_stops_the_whole_upgrade(host):
    def _swap(status, body, headers):
        return status, body + b"\n# added after release\n", headers

    host.tamper["egress_isolation.py"] = _swap
    assert worker_agent._handle_upgrade_agent({"version": worker_agent.VERSION}) is False
    assert host.exits == [] and _untouched(host)
    assert not list(host.dir.glob("*.new")) and not list(host.dir.glob("*.bak"))


def test_a_file_the_source_does_not_serve_stops_the_whole_upgrade(host):
    host.tamper["gpu_broker.py"] = lambda status, body, headers: (404, b"", {})
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.exits == [] and _untouched(host)


def test_a_redirect_from_the_source_is_not_a_release(host):
    host.tamper[MANIFEST] = lambda status, body, headers: (
        302,
        b"",
        {"Location": "https://elsewhere.example/agent-release.json"},
    )
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.fetched == [f"{SOURCE}/static/{MANIFEST}"]
    assert host.exits == [] and _untouched(host)


def test_an_oversized_manifest_is_refused(host):
    host.tamper[MANIFEST] = lambda status, body, headers: (
        status,
        body + b" " * worker_agent._RELEASE_MAX_MANIFEST_BYTES,
        headers,
    )
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.exits == [] and _untouched(host)


def test_a_host_already_at_the_release_fetches_only_the_manifest(host):
    for name in host.files:
        (host.dir / name).write_bytes(_released(name))
    assert worker_agent._handle_upgrade_agent({"version": worker_agent.VERSION}) is True
    assert host.exits == []
    assert host.fetched == [f"{SOURCE}/static/{MANIFEST}"]
    assert not list(host.dir.glob("*.bak"))


def test_only_the_files_that_differ_are_downloaded(host):
    (host.dir / "security.py").write_bytes(_released("security.py"))
    worker_agent._handle_upgrade_agent({})
    assert host.exits == [0]
    assert f"{SOURCE}/static/security.py" not in host.fetched
    assert not (host.dir / "security.py.bak").exists()


def test_a_release_source_that_is_not_https_is_refused(host, monkeypatch):
    monkeypatch.setenv("XCELSIOR_RELEASE_URL", "http://xcelsior.ca")
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.fetched == [] and _untouched(host)

    monkeypatch.setenv("XCELSIOR_ALLOW_INSECURE_UPGRADE", "1")
    worker_agent._handle_upgrade_agent({})
    assert host.exits == [0]


def test_an_install_that_fails_part_way_puts_the_host_back(host, monkeypatch):
    real_replace = worker_agent.os.replace

    def _replace(src, dst):
        if str(src).endswith("worker_agent.py.new"):
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(worker_agent.os, "replace", _replace)
    assert worker_agent._handle_upgrade_agent({}) is False
    assert host.exits == [] and _untouched(host)
    assert not list(host.dir.glob("*.new"))


def test_a_release_whose_agent_cannot_be_imported_is_refused_before_install(tmp_path):
    """systemd would restart such an agent for ever; nothing running could undo it."""
    agent = tmp_path / "worker_agent.py"
    assert worker_agent._staged_release_starts({agent: b"import a_module_no_host_has\n"}) is False
    assert worker_agent._staged_release_starts({agent: b"def broken(:\n"}) is False
    assert worker_agent._staged_release_starts({agent: b'VERSION = "9.9.9"\n'}) is True


def test_the_release_in_this_checkout_starts(host):
    staged = {host.dir / name: _released(name) for name in host.files}
    assert worker_agent._staged_release_starts(staged) is True


def test_a_release_that_does_not_start_here_replaces_nothing(host, monkeypatch):
    monkeypatch.setattr(worker_agent, "_staged_release_starts", lambda staged: False)
    assert worker_agent._handle_upgrade_agent({"version": worker_agent.VERSION}) is False
    assert host.exits == [] and _untouched(host)
    assert not list(host.dir.glob("*.new")) and not list(host.dir.glob("*.bak"))


# ── Rollback ───────────────────────────────────────────────────────────


def _upgraded(host) -> str:
    """Upgrade the host; return the sha256 of the agent it now runs."""
    worker_agent._handle_upgrade_agent({"version": worker_agent.VERSION})
    assert host.exits == [0]
    host.exits.clear()
    return hashlib.sha256(host.agent.read_bytes()).hexdigest()


def test_an_upgrade_records_every_file_it_replaced(host):
    import json

    running = _upgraded(host)
    record = json.loads((host.dir / worker_agent._UPGRADE_RECORD).read_text())
    assert record["to_version"] == worker_agent.VERSION
    assert record["agent_sha256"] == running
    assert sorted(record["files"]) == sorted(str(host.dir / name) for name in host.files)


def test_a_rollback_puts_back_every_file_the_upgrade_replaced(host):
    running = _upgraded(host)
    worker_agent._handle_rollback_agent({"reason": "upgrade_timeout", "target_sha": running})

    assert host.exits == [0]
    assert _untouched(host), "the agent and every file that changed with it are restored"
    assert not (host.dir / worker_agent._UPGRADE_RECORD).exists()
    assert not (host.dir / ".upgrade_boot").exists()


def test_a_rollback_for_a_release_this_host_never_installed_is_refused(host):
    """A host that was offline for the rollout has a backup from an earlier upgrade.

    Restoring it would not undo the release the watchdog is asking about. It
    would move the host back past the one it runs now.
    """
    (host.dir / "worker_agent.py.bak").write_bytes(b"# two releases ago\n")
    not_installed = hashlib.sha256(_released("worker_agent.py")).hexdigest()

    assert worker_agent._handle_rollback_agent({"target_sha": not_installed}) is False
    assert host.exits == [] and _untouched(host)
    assert (host.dir / "worker_agent.py.bak").read_bytes() == b"# two releases ago\n"


def test_a_rollback_that_names_no_release_is_refused(host):
    _upgraded(host)
    assert worker_agent._handle_rollback_agent({}) is False
    assert worker_agent._handle_rollback_agent({"reason": "upgrade_timeout"}) is False
    assert worker_agent._handle_rollback_agent({"target_sha": "the latest"}) is False
    assert host.exits == []
    assert host.agent.read_bytes() == _released("worker_agent.py")


def test_a_rollback_can_be_applied_once(host):
    running = _upgraded(host)
    worker_agent._handle_rollback_agent({"target_sha": running})
    host.exits.clear()
    previous = hashlib.sha256(host.agent.read_bytes()).hexdigest()
    assert worker_agent._handle_rollback_agent({"target_sha": previous}) is False
    assert worker_agent._handle_rollback_agent({"target_sha": running}) is False
    assert host.exits == [] and _untouched(host)


def test_an_api_that_refuses_the_new_agent_three_times_gets_the_previous_release_back(
    host, monkeypatch
):
    _upgraded(host)
    monkeypatch.setattr(worker_agent, "_last_heartbeat_failure", "refused")
    assert worker_agent._maybe_rollback_after_upgrade(2) is False
    assert host.exits == []
    worker_agent._maybe_rollback_after_upgrade(3)
    assert host.exits == [1]
    assert _untouched(host)


def test_an_api_that_does_not_answer_never_takes_a_host_off_a_release(host, monkeypatch):
    """An outage or a deploy says nothing about the agent that was just installed."""
    _upgraded(host)
    monkeypatch.setattr(worker_agent, "_last_heartbeat_failure", "unanswered")
    assert worker_agent._maybe_rollback_after_upgrade(30) is False
    assert host.exits == []
    assert host.agent.read_bytes() == _released("worker_agent.py")


def test_a_host_that_was_not_just_upgraded_never_rolls_itself_back(host, monkeypatch):
    _upgraded(host)
    (host.dir / ".upgrade_boot").unlink()  # the first successful heartbeat removes it
    monkeypatch.setattr(worker_agent, "_last_heartbeat_failure", "refused")
    assert worker_agent._maybe_rollback_after_upgrade(30) is False
    assert host.exits == []


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, "refused"), (422, "refused"), (500, "unanswered"), (503, "unanswered")],
)
def test_a_heartbeat_the_api_answered_with_a_4xx_is_a_refusal(monkeypatch, status, expected):
    import requests

    monkeypatch.setattr(worker_agent, "HOST_ID", "rig-01")
    monkeypatch.setattr(worker_agent, "SCHEDULER_URL", "http://localhost:8000")

    def _put(url, json=None, headers=None, timeout=None):
        response = requests.Response()
        response.status_code = status
        response.url = url
        return response

    monkeypatch.setattr(worker_agent.requests, "put", _put)
    gpu = {"gpu_model": "RTX 2060", "total_vram_gb": 6.0, "free_vram_gb": 4.5}
    assert worker_agent.heartbeat(gpu, "127.0.0.1") is False
    assert worker_agent._last_heartbeat_failure == expected


def test_a_heartbeat_that_gets_no_answer_is_not_a_refusal(monkeypatch):
    import requests

    monkeypatch.setattr(worker_agent, "HOST_ID", "rig-01")
    monkeypatch.setattr(worker_agent, "SCHEDULER_URL", "http://localhost:8000")

    def _put(url, json=None, headers=None, timeout=None):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(worker_agent.requests, "put", _put)
    gpu = {"gpu_model": "RTX 2060", "total_vram_gb": 6.0, "free_vram_gb": 4.5}
    assert worker_agent.heartbeat(gpu, "127.0.0.1") is False
    assert worker_agent._last_heartbeat_failure == "unanswered"


def test_the_release_source_is_the_hosts_own_setting(monkeypatch):
    monkeypatch.setattr(worker_agent, "SCHEDULER_URL", "https://agent.xcelsior.ca/")
    monkeypatch.delenv("XCELSIOR_RELEASE_URL", raising=False)
    monkeypatch.delenv("XCELSIOR_API_URL", raising=False)
    assert worker_agent._release_bases() == ["https://agent.xcelsior.ca"]
    monkeypatch.setenv("XCELSIOR_API_URL", "https://xcelsior.ca")
    assert worker_agent._release_bases() == ["https://agent.xcelsior.ca", "https://xcelsior.ca"]
    monkeypatch.setenv("XCELSIOR_RELEASE_URL", "https://xcelsior.ca/")
    assert worker_agent._release_bases() == ["https://xcelsior.ca"]


def test_the_agent_the_installer_and_the_published_key_are_one_release_key():
    from cryptography.hazmat.primitives import serialization

    pem = (SCRIPTS / "agent-signing.pub").read_bytes()
    raw = serialization.load_pem_public_key(pem).public_bytes_raw()
    assert base64.b64decode(worker_agent.RELEASE_PUBLIC_KEY_B64) == raw
    assert (SCRIPTS / "agent-signing.pub.b64").read_text().strip() == (
        worker_agent.RELEASE_PUBLIC_KEY_B64
    )
    assert pem.decode().strip() in (SCRIPTS / "install.sh").read_text()


def test_the_release_manifest_describes_the_files_as_they_are_and_is_signed():
    """Fails when a signed file or VERSION changed without re-signing."""
    signer = _signer()
    signer.verify()
    manifest = worker_agent._parse_release_manifest((SCRIPTS / MANIFEST).read_bytes())
    assert manifest is not None
    assert manifest["version"] == worker_agent.VERSION
    assert set(manifest["files"]) == set(signer.SIGNABLE)
    signature = base64.b64encode((SCRIPTS / f"{MANIFEST}.sig").read_bytes()).decode()
    assert worker_agent._verify_release_signature((SCRIPTS / MANIFEST).read_bytes(), signature)


@pytest.mark.parametrize(
    "document",
    [
        b"not json",
        b"[]",
        b'{"schema": 2, "version": "2.6.0", "files": {"worker_agent.py": "' + b"a" * 64 + b'"}}',
        b'{"schema": 1, "version": "2.6.0", "files": {}}',
        b'{"schema": 1, "version": "2.6.0", "files": {"security.py": "' + b"a" * 64 + b'"}}',
        b'{"schema": 1, "version": "newest", "files": {"worker_agent.py": "' + b"a" * 64 + b'"}}',
        b'{"schema": 1, "version": "2.6.0", "files": {"worker_agent.py": "' + b"a" * 64 + b'",'
        b' "../etc/cron.d/x.py": "' + b"a" * 64 + b'"}}',
        b'{"schema": 1, "version": "2.6.0", "files": {"worker_agent.py": "' + b"a" * 64 + b'",'
        b' "run.sh": "' + b"a" * 64 + b'"}}',
        b'{"schema": 1, "version": "2.6.0", "files": {"worker_agent.py": "abc"}}',
    ],
)
def test_a_manifest_the_agent_cannot_read_safely_is_not_a_release(document):
    assert worker_agent._parse_release_manifest(document) is None


def test_self_sha256_matches_disk():
    """_self_sha256 should match sha256(worker_agent.py on disk)."""
    path = Path(worker_agent.__file__).resolve()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert worker_agent._self_sha256() == expected


def test_version_bumped_to_2_6_3():
    """Lock: the agent that stores a stopped run's disk and starts a run from it ships as v2.6.3.

    2.3.0 sent GPU identity and allocatable VRAM (Phase 0, 2026-11-22). 2.4.0
    added each GPU's outside use to the observation (2026-11-25). 2.4.1 writes a
    banner that fits a phone's terminal and names the GPU device groups. 2.4.2
    counts a job container as its own only while it holds that attempt's
    authority, and honours stop_container remove=false; the reconciler sends a
    stop that must keep a container only to 2.4.2 or later, so that number is
    load-bearing (control_plane/reconcile.py _PRESERVING_STOP_AGENT_VERSION).
    2.4.3 gives every container it stops and keeps, or fences, restart policy
    "no", so Docker does not start it again when the host reboots (2026-11-27).
    2.4.4 reports the outside-use listing as unavailable, rather than counting
    every container process, while Docker cannot say whose containers are whose;
    a leased GPU's outside use is an SLA breach, so the old count would have
    charged the host for the renter's own job (2026-11-30).
    2.4.5 refreshes security.py with the agent, which carries the job container
    without an nproc ulimit: batch containers run as UID 1000, and RLIMIT_NPROC
    counted the host desktop user's threads, so every exec failed (2026-12-02).
    2.4.6 carries xcelsior-bench 1.2.0: thermal throttling is a fault only when
    it costs speed, so a laptop holding its temperature target passes (2026-12-02).
    2.4.7 runs the GPU broker when the host shares its GPU (XCELSIOR_GPU_SHARING):
    the host's leased and declared work is reported as host workloads, not outside
    use, and Xcelsior's jobs lease the GPU before they start (2026-12-02).
    2.4.8 carries worker_image_cache.py, whose pre-pull checks the cache cap and
    free disk before every pull (77870bf9, 2026-12-03). That fix changed only a
    sibling module, so under 2.4.7 no host would have taken it (2026-12-04).
    2.4.9 ends the image warmer with the count of images that landed: the tower's
    pre-pull skipped all five for disk and the warmer still said every image was
    cached (2026-12-04).
    2.5.0 gives a batch job a writable home, a bounded tmpfs owned by its user,
    when the image's home holds only dotfiles: Jupyter images exited at start on
    the read-only root (2026-12-07). security.py changes with it.
    2.5.1 keeps a managed engine's model cache on the host, in a Docker volume per
    owner and model, instead of on an NFS volume across the tailnet (a bge-m3
    cold start took 8.6 minutes, mostly reading and writing weights over NFS),
    and stops waiting for a warming worker's health once its container has
    exited or the attempt was stopped (it used to poll the full ten minutes).
    security.py and worker_nvme_cache.py change with it (2026-12-08).
    2.5.2 benchmarks every GPU on the host at once, one process per card given
    only that card, skips a card its host is using, reports a card that fails
    under the full load with the reason, and reports the machine's CPU, memory
    and Docker disk. Before it only CUDA's first device was ever benched, so a
    host profile showed every other card as not benched. It carries
    xcelsior-bench 1.3.0, whose sampler reads the card CUDA was given (NVML's
    index 0 can be another card) and which takes a host-wide lock for its PCIe
    copies, so cards sharing lanes are measured one at a time (2026-12-09).
    2.5.3 says why a mount of the platform's storage failed: the server refused
    the export, the server could not be reached, or the host could not mount at
    all. Before it every such failure was the platform's on the ladder and the
    host's for verification, because the record could not say which side failed;
    now only the host's own counts. worker_nfs.py changes with it (2026-12-09).
    2.5.4 refreshes every signed file a host runs, including nvml telemetry,
    env config, checkpoint probes, egress rules, the privileged helper, and the
    GPU lease client. A host still on 2.5.3 ignores those names, so the files
    stay as the installer left them until this version is what is running
    (2026-12-11).
    2.5.5 offers only the GPUs named in XCELSIOR_GPU_UUIDS when it is set, so a
    host with two GPUs can keep one for its own work: the kept GPU is not
    reported, benchmarked, watched for outside use or given to a renter. An
    empty setting in the env file takes its default, and an instance whose
    renter has an SSH key accepts key sign-in only. nvml_telemetry.py and
    security.py change with it (2026-12-11).
    2.5.6 refuses a checkpoint record that did not succeed, that has no image
    name, or that has no creation time, and it refuses a checkpoint name that
    contains a slash or "..". criu_hosts.py changes with it (2026-12-12).
    2.5.7 adds Automatic Resume, Phase 1, off unless the host owner turns it on
    and the control plane offers checkpoint keys: a protected job is saved to
    local disk when the host reboots or powers off, and continues in a fresh
    container on the same GPU when the agent starts again; a restore that fails
    starts the job again from the beginning. criu_hosts.py, worker_privileged.py
    and mining_response.py change with it (2026-12-13).
    2.6.0 installs only what a signed release manifest names: it carries the
    release key, fetches the manifest from its own configured source, and
    refuses an unsigned manifest, a release older than itself and any file that
    is not the released one. An older agent installed whatever URL and sha256
    its upgrade command carried (2026-12-15).
    2.6.1 stops a job early only for an operator's host eviction, which the
    command names as an eviction, and the GPU broker has no spot class: a rental
    is committed, and the host's own work never takes the card from it. A
    whole-machine rental holds every GPU on the host, and the root helper no
    longer pauses other users' GPU processes. gpu_broker.py, criu_hosts.py and
    worker_privileged.py change with it (2026-12-16).
    2.6.2 advertises gpu-criu only after a GPU job was saved and restored on the
    machine under the driver it runs now, and XCELSIOR_CHECKPOINT_CLASS can
    lower the class but never claim more. A protected job it cannot continue
    after a restart (a failed restore, or a save that stopped it and failed) is
    never started again from the beginning: the run ends as a host failure.
    criu_hosts.py changes with it (2026-12-16).
    2.6.3 stores a stopped run's disk in the control plane's disk registry when
    the stop asks (store_disk), with a token for that instance's repository
    alone, and carries a store on across a restart; a run that comes with a
    stored disk (restore_disk) starts from it, and one that cannot restore it
    never starts, so the instance stays stopped with its disk. It reports the
    disk_restore capability placement requires for an instance holding a disk
    (2026-12-18).
    2.6.4 leaves no benchmark running after the agent run that started it: it
    removes its own benchmark containers before it exits for a stop, an upgrade
    or a rollback, and at startup and before every benchmark it removes any an
    earlier run left. A verification cut short by a shutdown is not reported,
    and the benchmark exits on SIGTERM as a container's PID 1. xcelsior_bench.py
    changes with it (2026-12-19).
    2.6.5 sends the lines its owner's host panel shows (POST /agent/events): each
    check, what the server made of it, each network re-test and each upgrade or
    rollback. When only the network test fell short the server can ask for it
    again in the same check, and a re-test asked for later (reverify scope
    "network") measures the network alone on the day's GPU benchmark. The journal
    says what failed, what to do and where the host panel is (2026-12-19).
    2.6.6 sends a check's lines as each step happens. It says when it cannot
    see its GPU, when a check waits for a rental, and why a network reading is
    missing (missing ping evidence is 100% loss, not a perfect line), and it
    waits a full minute before a second network measurement. It also says when
    the machine slept, when Docker stops answering, when Docker's disk is nearly
    full and when its clock is off, and dates its lines by Xcelsior's clock
    (2026-12-20).
    """
    assert worker_agent.VERSION == "2.6.6"


#: The sibling modules as released under this agent version. An upgrade at the
#: same version and agent sha is skipped (and the admin rollout leaves out hosts
#: already at that sha), so a sibling changed under an old version never reaches
#: a host: 77870bf9 changed worker_image_cache.py alone under 2.4.7.
SIBLINGS_RELEASED_UNDER = {
    "version": "2.6.6",
    "sha256": {
        "security.py": "3697cbfa6308cd6b1d1ad7536313ca4441fe569654d6db0a750254d2638e655a",
        "nvml_telemetry.py": "7eaf9302f75bbd9235c3d78bc5d6c885bdc65907f9ee749d711030f91d75cc16",
        "worker_image_cache.py": "062a3ae504e7193da6221ebfcbc0317a150efe86c9c338f943a3107b8be3b5a9",
        "worker_nfs.py": "4645a694f93c3bb6a2ab942a90ac0b05ee5521d43c0eca0e6f90ebf004bacbee",
        "worker_nvme_cache.py": "4f0bc295ce693b6a0b625e454c87bb2c2a0e4937880ba72c23e21e5288b2c19c",
        "worker_luks_volumes.py": "d717cf4a0386415bcde62ffbb55bacc6be96755ebc7b2da671ac8ad8b766d06b",
        "env_config.py": "98666f091fe24d0f8a87ff6e1a330887abf44bae626de0d15cb377aa02dcdff6",
        "criu_hosts.py": "a178cd1034c85e8b4b69254618846661e025ad8e50ffbbee44af73b664c34b96",
        "egress_isolation.py": "38d7c5a02c3c3e8da4f53aa5306c6691c276a1410c00ce0bddd34a340e431542",
        "worker_privileged.py": "30dacb61ab5cd755a0ba241ce923377aae1b51d3f69049e2042a9b07740762d1",
        "hardware_isolation.py": "f6e4b207f4d7b642296c338fc5989d399ebfea22e20756995b0a8269aee5d85d",
        "mining_response.py": "4d4e123e73920fa345f500f17c66597e78def68e6a014db63748f284314e6da7",
        "xcelsior_bench.py": "6ea373be29064b7ebb597b6a0691c267a9cdd847a528a758d585cfb0a0e9dc21",
        "gpu_broker.py": "e761e9087999f31fd74831382bbd94d3c06f2bc97629feaaa29bd3c6826b281f",
        "gpu_lease_client.py": "bbe4554b32c13502c10050b5e931ca08a8e6c57745c47c902093e05022536e20",
        "worker-requirements.txt": "f18d48ccac360a3ce396515937ebae4887c1dc6b0f98c5cf808f3a9b8ca62d84",
    },
}


def test_a_sibling_module_changes_only_under_a_new_agent_version():
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "sign_static_agent", root / "api" / "scripts" / "sign-static-agent.py"
    )
    signer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(signer)
    now = {
        name: hashlib.sha256(signer.source(name).read_bytes()).hexdigest()
        for name in worker_agent._SIBLING_MODULES
    }
    released = SIBLINGS_RELEASED_UNDER
    assert (
        worker_agent.VERSION == released["version"]
    ), f"agent is now {worker_agent.VERSION}: record its siblings here: {now}"
    changed = sorted(name for name in now if now[name] != released["sha256"].get(name))
    assert not changed, (
        f"{changed} changed under agent {worker_agent.VERSION}, which every host would skip: "
        "bump VERSION in workers/worker_agent.py (or, if this version was never rolled out, "
        f"keep it), re-sign, and record these hashes: {now}"
    )


def test_the_reconciler_keeps_containers_only_on_agents_that_can():
    """The reconciler's minimum is a version that implements remove=false."""
    from control_plane.reconcile import _PRESERVING_STOP_AGENT_VERSION

    agent = tuple(int(part) for part in worker_agent.VERSION.split("."))
    assert agent >= _PRESERVING_STOP_AGENT_VERSION
    assert _PRESERVING_STOP_AGENT_VERSION == (2, 4, 2)


def test_a_gpu_model_override_without_vram_does_not_guess_from_the_catalog(monkeypatch):
    """The catalog lives with the API, not on the worker install.

    The worker's PYTHONPATH is its lib directory. host_metadata is not shipped
    there, and importing it needs the GPU catalog beside that file, so this
    fallback never filled VRAM on a host. Detection and XCELSIOR_GPU_VRAM_GB
    are what a host uses.
    """
    monkeypatch.setenv("XCELSIOR_GPU_MODEL", "RTX 4090")
    monkeypatch.delenv("XCELSIOR_GPU_VRAM_GB", raising=False)
    assert worker_agent._gpu_info_from_env() is None
    assert "host_metadata" not in Path(worker_agent.__file__).read_text()


def test_self_update_ships_every_signed_file_the_host_runs():
    """The signer, the static route and the agent list the same files.

    worker_agent.py is the upgrade itself. Everything else is fetched with it.
    """
    import ast
    import importlib.util
    import re

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "sign_static_agent_lists", root / "api" / "scripts" / "sign-static-agent.py"
    )
    signer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(signer)
    static_src = (root / "api" / "routes" / "static.py").read_text()
    match = re.search(r"^_SIGNABLE = frozenset\(\s*\{(.*?)\}\s*\)", static_src, re.M | re.S)
    assert match, "_SIGNABLE not found"
    names_only = "\n".join(
        line for line in match.group(1).splitlines() if not line.strip().startswith("#")
    )
    static_names = set(ast.literal_eval("{" + names_only + "}"))
    signed = set(signer.SIGNABLE)
    assert static_names == signed
    assert set(worker_agent._SIBLING_MODULES) == signed - {"worker_agent.py"}
