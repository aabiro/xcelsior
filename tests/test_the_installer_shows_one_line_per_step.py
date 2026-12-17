"""The installer shows one line per step, not every line each tool prints.

Before 2026-12-11 a first install printed two lines per worker file (each
with a 64-character hash) and about forty lines of raw pip output, and the
long steps (Python packages, Tailscale, the proxy) sat silent with no sign of
life. Now a long step's output goes to the install log behind a spinner, and
the log's last lines are shown only when a step fails.
"""

from tests._installer_terminal import host_env, in_terminal, without_terminal

CHATTY = 'for i in $(seq 40); do echo "Collecting package$i"; done'


def _log(tmp_path):
    return (tmp_path / "config" / "install.log").read_text()


def test_a_long_step_keeps_its_output_in_the_log(tmp_path):
    result = without_terminal(
        f"run_step 'Installing packages' bash -c '{CHATTY}'; ok 'Packages installed'",
        host_env(tmp_path, {}),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Collecting" not in result.stdout
    assert "Packages installed" in result.stdout
    assert _log(tmp_path).count("Collecting package") == 40


def test_a_failed_step_shows_the_last_lines_of_its_log_and_stops(tmp_path):
    failing = 'echo early; echo "ERROR: No matching distribution found"; exit 3'
    result = without_terminal(
        f"run_step 'Installing packages' bash -c '{failing}'; echo after",
        host_env(tmp_path, {}),
    )
    assert result.returncode == 3
    assert "Installing packages failed" in result.stdout
    assert "ERROR: No matching distribution found" in result.stdout
    assert str(tmp_path / "config" / "install.log") in result.stdout
    assert "after" not in result.stdout


def test_a_long_step_shows_a_spinner_on_a_terminal(tmp_path):
    run = in_terminal("run_step 'Installing packages' sleep 0.5", [], host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    assert "⠋ Installing packages" in run.output


def test_the_wizard_reads_plain_lines_with_no_spinner(tmp_path):
    # The wizard sources these functions with its stdout captured.
    result = without_terminal("run_step 'Installing packages' sleep 0.3", host_env(tmp_path, {}))
    assert result.returncode == 0
    assert "⠋" not in result.stdout


def test_a_command_s_chatter_goes_to_the_log_but_its_failure_does_not_hide(tmp_path):
    systemctl = 'echo "Created symlink /etc/systemd/system/x.service"; [ "$1" != fail ]'
    env = host_env(tmp_path, {"systemctl": systemctl})
    quiet = without_terminal("quietly systemctl enable x", env)
    assert quiet.returncode == 0
    assert "Created symlink" not in quiet.stdout
    loud = without_terminal("quietly systemctl fail x; echo after", env)
    assert loud.returncode != 0
    assert "systemctl fail x failed" in loud.stdout
    assert "Created symlink" in loud.stdout
    assert "after" not in loud.stdout


CURL = r"""
while [ $# -gt 0 ]; do
  case "$1" in -D) h="$2"; shift 2 ;; -o) o="$2"; shift 2 ;; -*) shift ;; *) url="$1"; shift ;; esac
done
case "$url" in
  */agent-release.json)
    # The release manifest names every file already downloaded, as the real
    # one names every file of the release (it is fetched last).
    python3 - "$(dirname "$o")" "$o" <<'PY'
import hashlib, json, os, sys
stage, out = sys.argv[1], sys.argv[2]
files = {}
for d in (stage, os.path.join(stage, "lib")):
    for name in sorted(os.listdir(d)):
        path = os.path.join(d, name)
        if os.path.isfile(path) and path != out:
            files[name] = hashlib.sha256(open(path, "rb").read()).hexdigest()
json.dump({"version": "9.9.9", "files": files}, open(out, "w"))
PY
    ;;
  *) printf 'worker file %s\n' "$url" > "$o" ;;
esac
printf 'X-Xcelsior-Agent-SHA256: %s\r\nX-Xcelsior-Agent-Signature: c2ln\r\n' \
  "$(sha256sum "$o" | cut -d' ' -f1)" > "$h"
"""


def test_the_worker_download_is_one_line_with_the_hashes_in_the_log(tmp_path):
    script = (
        # The real signature check needs the release key; it is tested in
        # test_install_clean_host. Here only what the host sees is in question.
        'verify_agent_signature() { echo "signature checked: $1"; }\n'
        'stage="$(mktemp -d)"\n'
        'run_step "Downloading the worker files" download_worker_files "$stage"\n'
        'ok "Worker files downloaded"'
    )
    result = without_terminal(script, host_env(tmp_path, {"curl": CURL}))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sha256=" not in result.stdout
    assert result.stdout.count("\n") == 1, result.stdout
    log = _log(tmp_path)
    # 17 worker files and the signed release manifest that names them.
    assert log.count("Downloaded ") == 18
    assert log.count("sha256=") == 18
    assert log.count("signature checked") == 18
    assert "Release 9.9.9: every file is the one its signed manifest names" in log


def test_check_nvidia_names_every_gpu(tmp_path):
    smi = "printf '%s\\n' 'NVIDIA GeForce RTX 3060' 'NVIDIA GeForce RTX 4090'"
    result = without_terminal("check_nvidia", host_env(tmp_path, {"nvidia-smi": smi}))
    assert result.returncode == 0, result.stderr
    assert "2 GPUs detected: RTX 3060, RTX 4090" in result.stdout


def test_steps_are_counted_only_on_the_manual_paths(tmp_path):
    env = host_env(tmp_path, {})
    counted = without_terminal("STEP_TOTAL=5; step 'Checking this machine'; step 'Next'", env)
    assert "Step 1 of 5\x1b[0m  Checking this machine" in counted.stdout
    assert "Step 2 of 5\x1b[0m  Next" in counted.stdout
    # The wizard sources the installer and shows its own steps.
    silent = without_terminal("step 'Checking this machine'", env)
    assert silent.returncode == 0 and silent.stdout == ""
