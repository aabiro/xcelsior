"""Tests for worker self-update flow (P1.2).

Covers:
- ``_handle_upgrade_agent`` downloads, verifies sha256, swaps file, exits.
- sha256 mismatch aborts without touching the installed file.
- ``min_version`` gating skips when we're already at/above target.
- Bad args (missing url/sha256, wrong sha256 length) are rejected.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import worker_agent  # noqa: E402


@pytest.fixture
def fake_agent_file(tmp_path, monkeypatch):
    """Point worker_agent.__file__ at a throwaway copy so the real file is never touched."""
    fake = tmp_path / "worker_agent.py"
    fake.write_bytes(b"# pretend this is the running agent\nVERSION = '2.0.0'\n")
    monkeypatch.setattr(worker_agent, "__file__", str(fake))
    return fake


def _fake_response(status_code: int, body: bytes, chunk_size: int = 64 * 1024):
    class R:
        def __init__(self):
            self.status_code = status_code
            self.content = body
            self._body = body
            self._chunk_size = chunk_size

        def iter_content(self, chunk_size=None):
            step = chunk_size or self._chunk_size
            for i in range(0, len(self._body), step):
                yield self._body[i : i + step]

    return R()


def test_upgrade_agent_bad_args_rejected(fake_agent_file):
    assert worker_agent._handle_upgrade_agent({}) is False
    assert worker_agent._handle_upgrade_agent({"url": "https://x/"}) is False
    # Wrong sha length
    assert worker_agent._handle_upgrade_agent({"url": "https://x/", "sha256": "abc"}) is False


def test_upgrade_agent_sha_mismatch_does_not_replace(fake_agent_file):
    original = fake_agent_file.read_bytes()
    new_bytes = b"# new agent bytes\nVERSION = '99.0.0'\n"
    wrong_sha = "0" * 64

    with patch.object(worker_agent.requests, "get", return_value=_fake_response(200, new_bytes)):
        ok = worker_agent._handle_upgrade_agent({"url": "https://x/", "sha256": wrong_sha})

    assert ok is False
    # File must be untouched
    assert fake_agent_file.read_bytes() == original
    # No leftover .new
    assert not fake_agent_file.with_suffix(".py.new").exists()


def test_upgrade_agent_success_replaces_file_and_exits(fake_agent_file, monkeypatch):
    new_bytes = b"# new agent bytes\nVERSION = '99.0.0'\n"
    correct_sha = hashlib.sha256(new_bytes).hexdigest()

    # Intercept os._exit so the test doesn't die
    exits: list[int] = []
    monkeypatch.setattr(worker_agent.os, "_exit", lambda code: exits.append(code))

    with patch.object(worker_agent.requests, "get", return_value=_fake_response(200, new_bytes)):
        worker_agent._handle_upgrade_agent(
            {"url": "https://x/worker_agent.py", "sha256": correct_sha}
        )

    # New bytes in place
    assert fake_agent_file.read_bytes() == new_bytes
    # Backup contains old bytes
    bak = fake_agent_file.with_suffix(".py.bak")
    assert bak.exists()
    # Process tried to exit 0 so systemd can respawn
    assert exits == [0]


def test_upgrade_agent_skip_when_already_at_target(fake_agent_file, monkeypatch):
    # Make _self_sha256 return exactly what the directive advertises,
    # so the "already at target" short-circuit fires.
    target_sha = "a" * 64
    monkeypatch.setattr(worker_agent, "_self_sha256", lambda: target_sha)
    # And min_version <= our VERSION
    assert worker_agent.VERSION == "2.5.7"
    ok = worker_agent._handle_upgrade_agent(
        {
            "url": "https://x/",
            "sha256": target_sha,
            "min_version": "2.0.0",  # we're at 2.5.7
        }
    )
    # Returned True (skipped cleanly) and didn't download anything.
    assert ok is True


def test_self_sha256_matches_disk():
    """_self_sha256 should match sha256(worker_agent.py on disk)."""
    path = Path(worker_agent.__file__).resolve()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert worker_agent._self_sha256() == expected


def test_version_bumped_to_2_5_7():
    """Lock: the agent with Automatic Resume, Phase 1, ships as v2.5.7.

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
    """
    assert worker_agent.VERSION == "2.5.7"


#: The sibling modules as released under this agent version. An upgrade at the
#: same version and agent sha is skipped (and the admin rollout leaves out hosts
#: already at that sha), so a sibling changed under an old version never reaches
#: a host: 77870bf9 changed worker_image_cache.py alone under 2.4.7.
SIBLINGS_RELEASED_UNDER = {
    "version": "2.5.7",
    "sha256": {
        "security.py": "3697cbfa6308cd6b1d1ad7536313ca4441fe569654d6db0a750254d2638e655a",
        "nvml_telemetry.py": "7eaf9302f75bbd9235c3d78bc5d6c885bdc65907f9ee749d711030f91d75cc16",
        "worker_image_cache.py": "062a3ae504e7193da6221ebfcbc0317a150efe86c9c338f943a3107b8be3b5a9",
        "worker_nfs.py": "4645a694f93c3bb6a2ab942a90ac0b05ee5521d43c0eca0e6f90ebf004bacbee",
        "worker_nvme_cache.py": "4f0bc295ce693b6a0b625e454c87bb2c2a0e4937880ba72c23e21e5288b2c19c",
        "worker_luks_volumes.py": "d717cf4a0386415bcde62ffbb55bacc6be96755ebc7b2da671ac8ad8b766d06b",
        "env_config.py": "98666f091fe24d0f8a87ff6e1a330887abf44bae626de0d15cb377aa02dcdff6",
        "criu_hosts.py": "6272ec38fc0e82ae2847c1af014bd5c6e293d7f69332119bc1286c80148fcb92",
        "egress_isolation.py": "38d7c5a02c3c3e8da4f53aa5306c6691c276a1410c00ce0bddd34a340e431542",
        "worker_privileged.py": "7ae21c1aa0a02da03120f624b436a792af2bb7ed4e25d36d94154b05bc06687f",
        "hardware_isolation.py": "f6e4b207f4d7b642296c338fc5989d399ebfea22e20756995b0a8269aee5d85d",
        "mining_response.py": "4d4e123e73920fa345f500f17c66597e78def68e6a014db63748f284314e6da7",
        "xcelsior_bench.py": "3638d4f524b9425f8e983f7c6494d3d57c07b6f45b44c9475be7f9c7179ffb92",
        "gpu_broker.py": "c2b33684f994ad9c0d07a2af972bf65418d9e5d9842826a9a0a49b29ab079475",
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


def test_upgrade_agent_refuses_http_url(fake_agent_file):
    # Plaintext URLs must be rejected unless the escape hatch env is set.
    sha = "b" * 64
    assert worker_agent._handle_upgrade_agent({"url": "http://x/", "sha256": sha}) is False


def test_upgrade_agent_http_url_allowed_with_escape_hatch(fake_agent_file, monkeypatch):
    new_bytes = b"# dev-mode agent\n"
    correct_sha = hashlib.sha256(new_bytes).hexdigest()
    exits: list[int] = []
    monkeypatch.setattr(worker_agent.os, "_exit", lambda code: exits.append(code))
    monkeypatch.setenv("XCELSIOR_ALLOW_INSECURE_UPGRADE", "1")

    with patch.object(worker_agent.requests, "get", return_value=_fake_response(200, new_bytes)):
        worker_agent._handle_upgrade_agent(
            {"url": "http://localhost:9500/static/worker_agent.py", "sha256": correct_sha}
        )
    assert fake_agent_file.read_bytes() == new_bytes


def test_upgrade_agent_rejects_non_hex_sha(fake_agent_file):
    bad = "z" * 64  # correct length, not hex
    assert worker_agent._handle_upgrade_agent({"url": "https://x/", "sha256": bad}) is False


def test_upgrade_agent_rejects_oversized_body(fake_agent_file):
    # Build an 11 MB body with a valid sha (not that we'll get that far).
    huge = b"A" * (11 * 1024 * 1024)
    sha = hashlib.sha256(huge).hexdigest()
    with patch.object(worker_agent.requests, "get", return_value=_fake_response(200, huge)):
        ok = worker_agent._handle_upgrade_agent({"url": "https://x/", "sha256": sha})
    assert ok is False
    # File untouched
    assert b"pretend this is the running agent" in fake_agent_file.read_bytes()


# ── Sibling module upgrade (worker_image_cache.py etc.) ────────────────


def _url_dispatch_response(responses: dict[str, bytes]):
    """requests.get side_effect that returns per-URL canned bodies."""

    def _get(url, timeout=None, stream=None):
        name = url.rsplit("/", 1)[-1]
        return _fake_response(200, responses[name])

    return _get


def test_upgrade_agent_updates_sibling_modules_on_success(fake_agent_file, tmp_path, monkeypatch):
    import worker_image_cache

    new_bytes = b"# new agent\nVERSION = '99.0.0'\n"
    correct_sha = hashlib.sha256(new_bytes).hexdigest()

    sibling_dest = tmp_path / "worker_image_cache.py"
    sibling_dest.write_text("# old sibling contents\n")
    monkeypatch.setattr(worker_image_cache, "__file__", str(sibling_dest))

    sibling_new_bytes = b"# updated sibling contents\n"
    sibling_sha = hashlib.sha256(sibling_new_bytes).hexdigest()

    exits: list[int] = []
    monkeypatch.setattr(worker_agent.os, "_exit", lambda code: exits.append(code))

    responses = {
        "worker_agent.py": new_bytes,
        "worker_image_cache.py": sibling_new_bytes,
    }
    with patch.object(worker_agent.requests, "get", side_effect=_url_dispatch_response(responses)):
        worker_agent._handle_upgrade_agent(
            {
                "url": "https://x/static/worker_agent.py",
                "sha256": correct_sha,
                "modules": {"worker_image_cache.py": sibling_sha},
            }
        )

    assert exits == [0]
    assert fake_agent_file.read_bytes() == new_bytes
    assert sibling_dest.read_bytes() == sibling_new_bytes
    assert sibling_dest.with_suffix(".py.bak").read_bytes() == b"# old sibling contents\n"


def test_upgrade_agent_aborts_everything_on_sibling_sha_mismatch(
    fake_agent_file, tmp_path, monkeypatch
):
    import worker_image_cache

    original = fake_agent_file.read_bytes()
    new_bytes = b"# new agent\nVERSION = '99.0.0'\n"
    correct_sha = hashlib.sha256(new_bytes).hexdigest()

    sibling_dest = tmp_path / "worker_image_cache.py"
    sibling_dest.write_text("# old sibling contents\n")
    monkeypatch.setattr(worker_image_cache, "__file__", str(sibling_dest))

    sibling_bytes = b"# updated sibling contents\n"
    wrong_sha = "0" * 64  # doesn't match sibling_bytes

    responses = {
        "worker_agent.py": new_bytes,
        "worker_image_cache.py": sibling_bytes,
    }
    with patch.object(worker_agent.requests, "get", side_effect=_url_dispatch_response(responses)):
        ok = worker_agent._handle_upgrade_agent(
            {
                "url": "https://x/static/worker_agent.py",
                "sha256": correct_sha,
                "modules": {"worker_image_cache.py": wrong_sha},
            }
        )

    # All-or-nothing: main agent file must be untouched too.
    assert ok is False
    assert fake_agent_file.read_bytes() == original
    assert sibling_dest.read_text() == "# old sibling contents\n"
    assert not fake_agent_file.with_suffix(".py.new").exists()


def test_upgrade_agent_ignores_unknown_module_names(fake_agent_file, monkeypatch):
    new_bytes = b"# new agent\nVERSION = '99.0.0'\n"
    correct_sha = hashlib.sha256(new_bytes).hexdigest()
    exits: list[int] = []
    monkeypatch.setattr(worker_agent.os, "_exit", lambda code: exits.append(code))

    with patch.object(worker_agent.requests, "get", return_value=_fake_response(200, new_bytes)):
        worker_agent._handle_upgrade_agent(
            {
                "url": "https://x/static/worker_agent.py",
                "sha256": correct_sha,
                "modules": {"not_a_real_module.py": "a" * 64},
            }
        )

    # Unknown module name is skipped (not fatal); main upgrade still proceeds.
    assert exits == [0]
    assert fake_agent_file.read_bytes() == new_bytes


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


def test_self_update_fetches_every_sibling_and_a_bad_signature_stops_it(
    fake_agent_file, tmp_path, monkeypatch
):
    new_bytes = b"# new agent\nVERSION = '99.0.0'\n"
    agent_sha = hashlib.sha256(new_bytes).hexdigest()
    bodies = {name: f"# {name}\n".encode() for name in worker_agent._SIBLING_MODULES}
    shas = {name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()}
    for name in bodies:
        (tmp_path / name).write_bytes(b"# previous\n")

    def _dir(_name: str) -> Path:
        return tmp_path

    monkeypatch.setattr(worker_agent, "_sibling_module_dir", _dir)
    exits: list[int] = []
    monkeypatch.setattr(worker_agent.os, "_exit", lambda code: exits.append(code))

    fetched: list[str] = []

    def _get(url, timeout=None, stream=None):
        name = url.rsplit("/", 1)[-1]
        fetched.append(name)
        payload = new_bytes if name == "worker_agent.py" else bodies[name]
        return _fake_response(200, payload)

    with patch.object(worker_agent.requests, "get", side_effect=_get):
        worker_agent._handle_upgrade_agent(
            {
                "url": "https://x/static/worker_agent.py",
                "sha256": agent_sha,
                "modules": shas,
            }
        )
    assert exits == [0]
    assert set(fetched) >= set(bodies) | {"worker_agent.py"}
    for name, body in bodies.items():
        assert (tmp_path / name).read_bytes() == body

    original = fake_agent_file.read_bytes()
    for name in bodies:
        (tmp_path / name).write_bytes(b"# previous\n")
    exits.clear()
    bad = dict(shas)
    victim = "egress_isolation.py"
    bad[victim] = "0" * 64
    with patch.object(worker_agent.requests, "get", side_effect=_get):
        ok = worker_agent._handle_upgrade_agent(
            {
                "url": "https://x/static/worker_agent.py",
                "sha256": agent_sha,
                "modules": bad,
            }
        )
    assert ok is False
    assert exits == []
    assert fake_agent_file.read_bytes() == original
    assert (tmp_path / victim).read_bytes() == b"# previous\n"
