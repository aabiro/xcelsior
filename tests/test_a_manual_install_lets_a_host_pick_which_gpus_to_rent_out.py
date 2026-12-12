"""A host that installs without the wizard picks its GPUs in the terminal.

On a machine with more than one GPU the installer scans them (with a
spinner), then shows a checklist: arrow keys move, space ticks, enter
confirms. Every GPU starts ticked. worker.env's XCELSIOR_GPU_UUIDS then names
the ticked ones, in the same form the wizard writes, and agent 2.5.5 rents out
only those. A one-GPU machine is not asked and gets no setting.
"""

from tests._installer_terminal import (
    GPU_A,
    GPU_B,
    MACHINE_STUBS,
    TWO_GPUS,
    host_env,
    in_terminal,
    without_terminal,
)

ANSWERS = [("Host ID", b"host-7\r"), ("API key", b"xcel_ai_test_key\r")]
DOWN = b"\x1b[B"
SPACE = b" "
ENTER = b"\r"


def _configure(tmp_path, picks, **env):
    keys = ANSWERS + picks
    run = in_terminal(
        f"{MACHINE_STUBS}\nconfigure_worker",
        keys,
        host_env(tmp_path, {"nvidia-smi": TWO_GPUS}, **env),
    )
    env_file = tmp_path / "config" / "worker.env"
    return run, env_file.read_text() if env_file.exists() else ""


def test_gpus_are_listed_in_slot_order_with_the_wizards_labels(tmp_path):
    smi = f"""printf '%s\\n' \\
  "0, {GPU_A}, NVIDIA GeForce RTX 3060, 12288" \\
  "1, not-a-uuid, Something Else, 100" \\
  "2, {GPU_B}, NVIDIA GeForce RTX 4090 Laptop GPU, 12079" \\
  "3, GPU-cccccccc-1111-2222-3333-444444444444, NVIDIA A100-SXM4-80GB, [N/A]"
"""
    result = without_terminal("list_host_gpus", host_env(tmp_path, {"nvidia-smi": smi}))
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"0|{GPU_A}|RTX 3060 · 12 GB",
        f"2|{GPU_B}|RTX 4090 Laptop GPU · 11.8 GB",  # the wizard rounds to a tenth too
        "3|GPU-cccccccc-1111-2222-3333-444444444444|A100-SXM4-80GB",
    ]


def test_a_one_gpu_machine_is_not_asked_and_offers_every_gpu(tmp_path):
    run = in_terminal(f"{MACHINE_STUBS}\nconfigure_worker", ANSWERS, host_env(tmp_path, {}))
    assert run.returncode == 0, run.output
    assert "Which GPUs" not in run.output
    assert "XCELSIOR_GPU_UUIDS" not in (tmp_path / "config" / "worker.env").read_text()


def test_the_scan_shows_a_spinner_before_the_checklist(tmp_path):
    run, _ = _configure(tmp_path, [("enter confirm", ENTER)])
    assert run.returncode == 0, run.output
    scan = run.output.find("Scanning for GPUs")
    assert scan >= 0, run.output
    assert scan < run.output.find("Which GPUs do you want to rent out?")
    assert "Found 2 GPUs" in run.output


def test_every_gpu_starts_ticked_so_enter_rents_out_all_of_them(tmp_path):
    run, env = _configure(tmp_path, [("enter confirm", ENTER)])
    assert run.returncode == 0, run.output
    assert "GPU 0  RTX 3060 · 12 GB" in run.output
    assert "GPU 1  RTX 4090 · 24 GB" in run.output
    # The same form the wizard writes on a machine with more than one GPU.
    assert f"XCELSIOR_GPU_UUIDS={GPU_A},{GPU_B}\n" in env


def test_a_host_unticks_a_gpu_with_the_arrow_keys_and_space(tmp_path):
    run, env = _configure(tmp_path, [("enter confirm", DOWN + SPACE + ENTER)])
    assert run.returncode == 0, run.output
    assert f"XCELSIOR_GPU_UUIDS={GPU_A}\n" in env
    assert "Renting out: GPU 0 RTX 3060 · 12 GB" in run.output
    assert "Kept for your own work: GPU 1 RTX 4090 · 24 GB" in run.output


def test_enter_with_nothing_ticked_asks_again(tmp_path):
    picks = [
        ("enter confirm", SPACE + DOWN + SPACE + ENTER),
        ("Pick at least one GPU", SPACE + ENTER),
    ]
    run, env = _configure(tmp_path, picks)
    assert run.returncode == 0, run.output
    assert f"XCELSIOR_GPU_UUIDS={GPU_B}\n" in env


def test_ctrl_c_in_the_checklist_gives_the_cursor_back(tmp_path):
    run, env = _configure(tmp_path, [("enter confirm", b"\x03")])
    assert run.returncode == 130, run.output
    hidden = run.output.find("\x1b[?25l")
    assert hidden >= 0
    assert run.output.find("\x1b[?25h", hidden) > hidden
    assert env == ""


def test_a_terminal_that_cannot_draw_gets_a_typed_answer(tmp_path):
    picks = [
        ("[all]:", b"7\r"),
        ("for example: 0 1", b""),
        ("[all]:", b"1\r"),
    ]
    run, env = _configure(tmp_path, picks, TERM="dumb")
    assert run.returncode == 0, run.output
    assert "GPU 0  RTX 3060 · 12 GB" in run.output
    assert f"XCELSIOR_GPU_UUIDS={GPU_B}\n" in env


def test_a_typed_empty_answer_rents_out_every_gpu(tmp_path):
    run, env = _configure(tmp_path, [("[all]:", b"\r")], TERM="dumb")
    assert run.returncode == 0, run.output
    assert f"XCELSIOR_GPU_UUIDS={GPU_A},{GPU_B}\n" in env
