"""`curl -fsSL .../install.sh | bash -s -- --agent-only` is the command the
dashboard gives a new host. Under a pipe the script's stdin is the script
itself, so its questions are read from the terminal.

Until 2026-12-11 they were read from stdin. The first question met the end of
the script, and set -e ended every first install with exit 1 and no message,
right after "Configure your worker agent:". The default `curl ... | bash`
started the wizard with the same stdin.
"""

import stat

from tests._installer_terminal import (
    MACHINE_STUBS,
    host_env,
    in_terminal,
    without_terminal,
)

ANSWERS = [("Host ID", b"host-7\r"), ("API key", b"xcel_ai_test_key\r")]


def _worker_env(tmp_path):
    return (tmp_path / "config" / "worker.env").read_text()


def test_the_dashboards_command_installs_a_new_host_from_a_pipe(tmp_path):
    run = in_terminal(f"{MACHINE_STUBS}\nmain --agent-only", ANSWERS, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    env = _worker_env(tmp_path)
    assert "XCELSIOR_HOST_ID=host-7\n" in env
    assert "XCELSIOR_API_TOKEN=xcel_ai_test_key\n" in env
    assert "enrolled" in run.output and "worker started" in run.output
    assert "Local setup complete" in run.output


def test_the_manual_install_shows_the_same_five_steps_in_order(tmp_path):
    run = in_terminal(f"{MACHINE_STUBS}\nmain --agent-only", ANSWERS, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    steps = [
        "Step 1 of 5\x1b[0m  Checking this machine",
        "Step 2 of 5\x1b[0m  Connecting your account",
        "Step 3 of 5\x1b[0m  Downloading the worker",
        "Step 4 of 5\x1b[0m  Joining the private network",
        "Step 5 of 5\x1b[0m  Starting the worker",
    ]
    positions = [run.output.find(s) for s in steps]
    assert all(p >= 0 for p in positions), run.output
    assert positions == sorted(positions)
    # The questions come before the long steps, so the host can walk away.
    assert run.output.find("Host ID") < positions[2]
    assert "Install log:" in run.output


def test_the_api_key_is_typed_without_being_shown_and_saved_privately(tmp_path):
    run = in_terminal(f"{MACHINE_STUBS}\nconfigure_worker", ANSWERS, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    assert "xcel_ai_test_key" not in run.output
    worker_env = tmp_path / "config" / "worker.env"
    assert stat.S_IMODE(worker_env.stat().st_mode) == 0o600


def test_an_empty_host_id_means_this_machines_hostname(tmp_path):
    keys = [("Host ID", b"\r"), ("API key", b"xcel_ai_test_key\r")]
    run = in_terminal(f"{MACHINE_STUBS}\nconfigure_worker", keys, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    import socket

    assert f"XCELSIOR_HOST_ID={socket.gethostname()}\n" in _worker_env(tmp_path)


def test_enter_at_the_api_key_asks_for_an_oauth_client_instead(tmp_path):
    keys = [
        ("Host ID", b"host-7\r"),
        ("API key", b"\r"),
        ("OAuth client ID", b"client-1\r"),
        ("OAuth client secret", b"secret-1\r"),
    ]
    run = in_terminal(f"{MACHINE_STUBS}\nconfigure_worker", keys, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    env = _worker_env(tmp_path)
    assert "XCELSIOR_OAUTH_CLIENT_ID=client-1\n" in env
    assert "XCELSIOR_OAUTH_CLIENT_SECRET=secret-1\n" in env
    assert "XCELSIOR_API_TOKEN" not in env
    assert "secret-1" not in run.output


def test_no_key_and_no_oauth_client_stops_with_where_to_get_one(tmp_path):
    keys = [
        ("Host ID", b"host-7\r"),
        ("API key", b"\r"),
        ("OAuth client ID", b"\r"),
        ("OAuth client secret", b"\r"),
    ]
    run = in_terminal(f"{MACHINE_STUBS}\nconfigure_worker", keys, host_env(tmp_path, {}))
    assert run.returncode != 0
    assert "Settings -> API & SSH" in run.output
    assert not (tmp_path / "config" / "worker.env").exists()


def test_without_a_terminal_the_install_says_why_it_stopped(tmp_path):
    result = without_terminal(f"{MACHINE_STUBS}\nmain --agent-only", host_env(tmp_path, {}))
    assert result.returncode != 0
    assert "No terminal is attached" in result.stdout
    assert "worker.env before running it" in result.stdout
    # It stops before downloading anything or writing a half-made worker.env.
    assert not (tmp_path / "config" / "downloaded").exists()
    assert not (tmp_path / "config" / "worker.env").exists()


def test_an_existing_worker_env_needs_no_terminal(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "worker.env").write_text("XCELSIOR_HOST_ID=host-7\nXCELSIOR_API_TOKEN=xcel_ai_k\n")
    result = without_terminal(f"{MACHINE_STUBS}\nmain --agent-only", host_env(tmp_path, {}))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Using the settings in" in result.stdout
    assert "enrolled" in result.stdout


def test_the_wizard_gets_the_terminal_when_the_installer_is_piped(tmp_path):
    npx = '[ -t 0 ] && echo "wizard stdin: terminal" || echo "wizard stdin: not a terminal"'
    run = in_terminal("run_wizard", [], host_env(tmp_path, {"npx": npx}))
    assert run.returncode == 0, run.output
    assert "wizard stdin: terminal" in run.output


def test_without_a_terminal_the_wizard_is_not_started_blind(tmp_path):
    npx = f'echo started > "{tmp_path}/npx-ran"'
    result = without_terminal(f"{MACHINE_STUBS}\nrun_wizard", host_env(tmp_path, {"npx": npx}))
    assert not (tmp_path / "npx-ran").exists()
    assert "the wizard cannot run" in result.stdout
    # The direct install it falls back to says the same thing, and stops.
    assert result.returncode != 0
    assert "No terminal is attached" in result.stdout
