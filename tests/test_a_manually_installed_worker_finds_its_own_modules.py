"""A worker installed with `install.sh --agent-only` can import its own modules.

From 2026-10-11 (the worker moved to /opt/xcelsior and its own user) the
manual install wrote `PYTHONPATH=~/.xcelsior/lib` into worker.env. systemd lets
an EnvironmentFile override the unit's `Environment=PYTHONPATH=/opt/xcelsior/lib`,
so the service looked for its modules in a home directory it is not allowed to
read and that holds none. On a fresh Ubuntu 24.04 machine (a throwaway VM,
2026-12-12) the worker stopped at `from security import ...` with
ModuleNotFoundError and systemd restarted it every ten seconds.

worker.env no longer names the module path, and an install or update removes
the line an older installer left, so the unit's path is the only one.
"""

from tests._installer_terminal import MACHINE_STUBS, host_env, in_terminal, without_terminal

ANSWERS = [("Host ID", b"host-7\r"), ("API key", b"xcel_ai_test_key\r")]

# install_systemd writes each unit to a temporary file and `sudo install`s it;
# this sudo keeps a copy of each unit next to worker.env instead.
SUDO_KEEPS_UNITS = r"""
sudo() {
    if [ "$1" = install ]; then
        cp "${@: -2:1}" "$XCELSIOR_CONFIG_DIR/unit-$(basename "${@: -1}")"
    fi
    return 0
}
install_egress_isolation() { :; }
"""


def test_the_settings_file_does_not_choose_where_the_worker_s_modules_are(tmp_path):
    run = in_terminal(f"{MACHINE_STUBS}\nconfigure_worker", ANSWERS, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    assert "PYTHONPATH" not in (tmp_path / "config" / "worker.env").read_text()


def test_an_install_removes_the_module_path_an_older_installer_wrote(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    env_file = config / "worker.env"
    env_file.write_text(
        "XCELSIOR_HOST_ID=host-7\n"
        f"PYTHONPATH={config}/lib\n"
        "XCELSIOR_API_TOKEN=xcel_ai_test_key\n"
    )
    result = without_terminal(f"{SUDO_KEEPS_UNITS}\ninstall_systemd", host_env(tmp_path, {}))
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_file.read_text() == (
        "XCELSIOR_HOST_ID=host-7\nXCELSIOR_API_TOKEN=xcel_ai_test_key\n"
    )
    unit = (config / "unit-xcelsior-worker.service").read_text()
    assert f"EnvironmentFile={env_file}\n" in unit
    assert "Environment=PYTHONPATH=/opt/xcelsior/lib\n" in unit


def test_an_install_leaves_a_settings_file_without_one_alone(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    env_file = config / "worker.env"
    env_file.write_text("XCELSIOR_HOST_ID=host-7\n")
    result = without_terminal(f"{SUDO_KEEPS_UNITS}\ninstall_systemd", host_env(tmp_path, {}))
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_file.read_text() == "XCELSIOR_HOST_ID=host-7\n"
