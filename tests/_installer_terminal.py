"""Run pieces of api/scripts/install.sh the way a host meets them.

`in_terminal` gives the installer a real terminal (a pseudo-terminal that is
its controlling terminal, so /dev/tty opens) while its stdin is a pipe at its
end, exactly as under `curl -fsSL .../install.sh | bash`. `without_terminal`
runs it with no controlling terminal at all, as under cloud-init or a CI job.
Both source the installer and then run `script`, so a test can stand in for
the steps that would touch the real machine.
"""

from __future__ import annotations

import os
import select
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = ROOT / "api" / "scripts" / "install.sh"

GPU_A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
GPU_B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"

ONE_GPU = f"""
case "$*" in
  *index,uuid,name,memory.total*) printf '%s\\n' "0, {GPU_A}, NVIDIA GeForce RTX 3060, 12288" ;;
  *) printf '%s\\n' "NVIDIA GeForce RTX 3060" ;;
esac
"""

TWO_GPUS = f"""
case "$*" in
  *index,uuid,name,memory.total*)
    printf '%s\\n' "0, {GPU_A}, NVIDIA GeForce RTX 3060, 12288" "1, {GPU_B}, NVIDIA GeForce RTX 4090, 24564" ;;
  *) printf '%s\\n' "NVIDIA GeForce RTX 3060" "NVIDIA GeForce RTX 4090" ;;
esac
"""

# Everything after the questions touches the real machine (users, systemd,
# downloads, enrollment). These stand-ins only say they were reached.
MACHINE_STUBS = """
check_platform() { :; }
check_deps() { :; }
check_nvidia() { :; }
check_docker() { :; }
ensure_service_user() { :; }
download_worker_files() {
    mkdir -p "$1/lib"
    : > "$1/worker_agent.py"; : > "$1/lib/worker_privileged.py"; : > "$1/worker-requirements.txt"
    echo downloaded > "$XCELSIOR_CONFIG_DIR/downloaded"
}
sudo() { :; }
setup_agent_venv() { :; }
migrate_agent_tls() { :; }
install_privd() { :; }
enroll_host() { echo "enrolled"; }
install_registry_login() { :; }
install_systemd() { echo "worker started"; }
verify_host_online() { :; }
detect_network() { HOST_IP=203.0.113.7; }
"""


@dataclass
class Run:
    returncode: int
    output: str  # everything the terminal showed, escape codes included


def host_env(tmp_path: Path, commands: dict[str, str], **extra: str) -> dict[str, str]:
    """A clean host: fake commands first on PATH, an empty config directory."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, body in {"nvidia-smi": ONE_GPU, **commands}.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    return {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TERM": "xterm",
        "LANG": "C.UTF-8",
        "XCELSIOR_CONFIG_DIR": str(tmp_path / "config"),
        **extra,
    }


def _bash(script: str) -> list[str]:
    return ["/bin/bash", "-c", f'source "{INSTALL_SH}"\n{script}']


def in_terminal(
    script: str,
    keys: list[tuple[str, bytes]],
    env: dict[str, str],
    timeout: float = 30.0,
) -> Run:
    """`keys` are (text to wait for, bytes to type) pairs, typed in order."""
    fd, terminal = os.openpty()
    # setsid -c makes the pseudo-terminal (its stdin) the controlling terminal;
    # then stdin becomes a pipe at its end, as after `curl ... |`.
    # env --default-signal=INT gives the installer Ctrl-C as a host's terminal
    # does. A test run started in the background (`&`, nohup) ignores SIGINT,
    # every child inherits that, and a shell cannot trap a signal ignored on
    # entry, so Ctrl-C did nothing and the checklist waited out the timeout.
    proc = subprocess.Popen(
        [
            "env",
            "--default-signal=INT",
            "setsid",
            "-c",
            "/bin/bash",
            "-c",
            'exec "$@" < <(:)',
            "installer",
            *_bash(script),
        ],
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        env=env,
    )
    os.close(terminal)

    output = b""
    cursor = 0
    pending = list(keys)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pending:
            wait_for = pending[0][0].encode()
            at = output.find(wait_for, cursor)
            if at >= 0:
                cursor = at + len(wait_for)
                time.sleep(0.2)  # the prompt is drawn just before the read starts
                os.write(fd, pending.pop(0)[1])
                continue
        ready, _, _ = select.select([fd], [], [], 0.1)
        if not ready:
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError:  # EIO: the installer has closed the terminal
            break
        if not chunk:
            break
        output += chunk
    else:
        proc.kill()
        proc.wait()
        os.close(fd)
        raise AssertionError(
            f"the installer did not finish within {timeout}s"
            f" (still waiting for {[k for k, _ in pending]}); it showed:\n"
            + output.decode(errors="replace")
        )
    os.close(fd)
    return Run(proc.wait(timeout=10), output.decode(errors="replace"))


def without_terminal(
    script: str, env: dict[str, str], timeout: float = 30.0
) -> subprocess.CompletedProcess:
    return subprocess.run(
        _bash(script),
        input="",  # stdin at its end, as after `curl ... |`
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
        start_new_session=True,  # no controlling terminal: /dev/tty does not open
    )
