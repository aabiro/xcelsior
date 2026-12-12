"""The host's machine says when a rental is running on its GPU, before the host uses it.

A host that also works on its machine must not start GPU work on a card a
customer holds: a process of its own there counts as an SLA breach. The beacon
(`install.sh --beacon`, also part of --agent-only and --update) tells it on the
machine: one line in each new terminal, and a desktop pop-up when a rental
starts or ends. It reads the containers the worker started from Docker
(label xcelsior.managed=true) and runs as the installing user.

These tests run the installed script and shell hook with stand-in docker,
nvidia-smi and notify-send commands.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess

from tests._installer_terminal import host_env, without_terminal

GPU_A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
GPU_B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"

DOCKER = """
case "$1" in
  ps) [ -f "$FAKE/down" ] && exit 1; cat "$FAKE/ps" 2>/dev/null ;;
  inspect) cat "$FAKE/inspect" ;;
esac
"""
NVIDIA_SMI = f"""printf '%s\\n' "0, {GPU_A}, NVIDIA GeForce RTX 3060" "1, {GPU_B}, NVIDIA GeForce RTX 4090"
"""
NOTIFY_SEND = 'printf "%s|" "$@" >> "$FAKE/popups"; echo >> "$FAKE/popups"'

NOW = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)


def _container(cid: str, requests: list) -> dict:
    return {
        "Id": cid * 4,
        "State": {"StartedAt": NOW.strftime("%Y-%m-%dT%H:%M:%S.123456789Z")},
        "HostConfig": {"DeviceRequests": requests, "Devices": []},
    }


# The worker asks Docker for GPUs by CDI name, or with --gpus device=<uuid>.
CDI_ON_A = _container("aaaa", [{"Driver": "cdi", "DeviceIDs": [f"nvidia.com/gpu={GPU_A}"]}])
GPUS_ON_B = _container("bbbb", [{"Driver": "", "Count": 0, "DeviceIDs": [GPU_B]}])


def _machine(tmp_path, **extra):
    fake = tmp_path / "fake"
    fake.mkdir(exist_ok=True)
    env = host_env(
        tmp_path,
        {"docker": DOCKER, "nvidia-smi": NVIDIA_SMI, "notify-send": NOTIFY_SEND},
        FAKE=str(fake),
        TZ="UTC",
        XDG_RUNTIME_DIR=str(tmp_path / "run"),
        **extra,
    )
    (tmp_path / "run").mkdir(exist_ok=True)
    beacon = tmp_path / "bin" / "xcelsior-beacon"
    script = without_terminal("_beacon_script", env)
    assert script.returncode == 0, script.stderr
    beacon.write_text(script.stdout)
    beacon.chmod(0o755)
    return env, fake, beacon


def _rent(fake, *containers):
    (fake / "ps").write_text("".join(c["Id"][:12] + "\n" for c in containers))
    (fake / "inspect").write_text(json.dumps(list(containers)))


def _beacon(env, beacon, *args):
    return subprocess.run(
        ["/usr/bin/python3", str(beacon), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_a_new_terminal_names_each_gpu_a_rental_holds(tmp_path):
    env, fake, beacon = _machine(tmp_path)
    _rent(fake, CDI_ON_A, GPUS_ON_B)
    lines = _beacon(env, beacon, "status").stdout.splitlines()
    since = NOW.strftime("%H:%M")
    assert lines == [
        f"Heads up: GPU 0 (RTX 3060) is running an Xcelsior rental (since {since})."
        " Your own GPU work on it counts against this host until the rental ends.",
        f"Heads up: GPU 1 (RTX 4090) is running an Xcelsior rental (since {since})."
        " Your own GPU work on it counts against this host until the rental ends.",
    ]


def test_free_gpus_and_an_unreachable_docker_say_nothing(tmp_path):
    env, fake, beacon = _machine(tmp_path)
    _rent(fake)
    free = _beacon(env, beacon, "status")
    assert (free.returncode, free.stdout) == (0, "")
    (fake / "down").write_text("")
    down = _beacon(env, beacon, "status")
    assert (down.returncode, down.stdout) == (0, "")


def test_the_desktop_pops_up_when_a_rental_starts_and_when_it_ends(tmp_path):
    env, fake, beacon = _machine(tmp_path)
    popups = fake / "popups"
    _rent(fake, CDI_ON_A)
    _beacon(env, beacon, "watch", "--once")
    _beacon(env, beacon, "watch", "--once")  # still running: no second pop-up
    (started,) = popups.read_text().splitlines()
    assert started.startswith(
        "--app-name=Xcelsior|--urgency=critical|GPU 0 (RTX 3060) is rented now|"
    )
    _rent(fake)
    _beacon(env, beacon, "watch", "--once")
    ended = popups.read_text().splitlines()[1]
    assert ended.startswith("--app-name=Xcelsior|--urgency=normal|GPU 0 (RTX 3060) is free again|")


def test_the_terminal_line_shows_once_per_shell_and_only_in_an_interactive_one(tmp_path):
    env, fake, beacon = _machine(tmp_path)
    _rent(fake, CDI_ON_A)
    hook = tmp_path / "beacon.sh"
    made = without_terminal(f'BEACON_BIN="{beacon}"; _beacon_shell', env)
    hook.write_text(made.stdout)
    # A login shell reads /etc/profile.d and then ~/.bashrc: both source the hook.
    interactive = subprocess.run(
        ["/bin/bash", "-i", "-c", f". {hook}; . {hook}"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        start_new_session=True,
    )
    assert interactive.stdout.count("Heads up: GPU 0 (RTX 3060)") == 1, interactive.stdout
    script = subprocess.run(
        ["/bin/bash", "-c", f". {hook}"], env=env, capture_output=True, text=True, timeout=30
    )
    assert script.stdout == ""


# install_beacon puts files under /usr/local and /etc with sudo; this sudo puts
# them under a fake root instead, and systemctl only records what it was asked.
SUDO_INTO_ROOT = r"""
sudo() {
    [ "$1" = install ] || return 0
    if [ "$2" = -d ]; then mkdir -p "$ROOT${@: -1}"; return 0; fi
    mkdir -p "$(dirname "$ROOT${@: -1}")"
    cp "${@: -2:1}" "$ROOT${@: -1}"
    if [ "$2" = -m ]; then chmod "$3" "$ROOT${@: -1}"; fi
}
systemctl() { echo "systemctl $*" >> "$FAKE/systemctl"; }
"""


def test_the_installer_adds_the_terminal_line_and_the_desktop_pop_up(tmp_path):
    env, fake, _ = _machine(tmp_path, ROOT=str(tmp_path / "root"), DISPLAY=":0")
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text("# the host's own settings\n")
    for _run in range(2):
        result = without_terminal(f"{SUDO_INTO_ROOT}\ninstall_beacon", env)
        assert result.returncode == 0, result.stdout + result.stderr
    root = tmp_path / "root"
    assert os.access(root / "usr/local/bin/xcelsior-beacon", os.X_OK)
    assert (root / "usr/local/lib/xcelsior/beacon.sh").exists()
    profile = (root / "etc/profile.d/xcelsior-beacon.sh").read_text()
    assert ". /usr/local/lib/xcelsior/beacon.sh" in profile
    assert bashrc.read_text().count(". /usr/local/lib/xcelsior/beacon.sh") == 1
    unit = (tmp_path / ".config/systemd/user/xcelsior-beacon.service").read_text()
    assert "ExecStart=/usr/local/bin/xcelsior-beacon watch\n" in unit
    calls = (fake / "systemctl").read_text().splitlines()
    assert "systemctl --user enable xcelsior-beacon.service" in calls
    assert "systemctl --user restart xcelsior-beacon.service" in calls
    assert "Desktop pop-up when a rental starts or ends" in result.stdout


def test_without_a_desktop_the_installer_adds_only_the_terminal_line(tmp_path):
    env, fake, _ = _machine(tmp_path, ROOT=str(tmp_path / "root"))
    result = without_terminal(f"{SUDO_INTO_ROOT}\ninstall_beacon", env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / ".config/systemd/user/xcelsior-beacon.service").exists()
    assert "run install.sh --beacon in a terminal on the desktop" in result.stdout


def test_uninstall_takes_the_line_out_of_bashrc(tmp_path):
    env, fake, _ = _machine(tmp_path, ROOT=str(tmp_path / "root"))
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text("# the host's own settings\n")
    assert without_terminal(f"{SUDO_INTO_ROOT}\ninstall_beacon", env).returncode == 0
    assert without_terminal(f"{SUDO_INTO_ROOT}\nuninstall_beacon", env).returncode == 0
    assert "beacon" not in bashrc.read_text()
    assert bashrc.read_text().startswith("# the host's own settings\n")
