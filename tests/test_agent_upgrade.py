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
    assert worker_agent.VERSION == "2.4.7"
    ok = worker_agent._handle_upgrade_agent(
        {
            "url": "https://x/",
            "sha256": target_sha,
            "min_version": "2.0.0",  # we're at 2.4.7
        }
    )
    # Returned True (skipped cleanly) and didn't download anything.
    assert ok is True


def test_self_sha256_matches_disk():
    """_self_sha256 should match sha256(worker_agent.py on disk)."""
    path = Path(worker_agent.__file__).resolve()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert worker_agent._self_sha256() == expected


def test_version_bumped_to_2_4_7():
    """Lock: the agent that can share its GPU through one broker ships as v2.4.7.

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
    """
    assert worker_agent.VERSION == "2.4.7"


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
