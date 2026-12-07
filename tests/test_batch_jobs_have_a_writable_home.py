"""A batch job can write to its home, without losing anything the image keeps there.

Batch containers run as 1000:1000 on a read-only root. The console's Jupyter
images exited at start as a batch job ("Read-only file system:
'/home/jovyan/.local'", 2026-12-07), and any job that caches to ~ (pip, Hugging
Face, matplotlib) failed the same way. A tmpfs on /home did not help: Docker
recreates the working directory /home/jovyan under it as root, so the job still
could not write. The home itself now gets a bounded tmpfs owned by the batch
user, checked on this host under runc and gVisor.

That tmpfs replaces what the image keeps in its home, so the worker puts it
only over a home that holds dotfiles and empty directories, and never over a
home the job names itself or one that holds the working directory.
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile

import pytest

import worker_agent
from security import BATCH_GID, BATCH_UID, batch_home_tmpfs, build_secure_docker_args

HOME = "/home/jovyan"


def _tmpfs_values(args: list[str]) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == "--tmpfs"]


def test_the_home_tmpfs_is_bounded_private_and_owned_by_the_batch_user():
    spec = batch_home_tmpfs(HOME)
    path, opts = spec.split(":", 1)
    options = opts.split(",")
    assert path == HOME
    assert {"rw", "nosuid", "nodev", "size=1g", "mode=0700"} <= set(options)
    assert f"uid={BATCH_UID}" in options and f"gid={BATCH_GID}" in options
    # Python's user site loads compiled modules from ~/.local.
    assert "noexec" not in options


@pytest.mark.parametrize(
    "bad", ["", "/", "home/jovyan", "/home/a,b", "/home/a:b", "/home/../etc", "/home/a b"]
)
def test_a_path_docker_would_misread_is_refused(bad):
    with pytest.raises(ValueError):
        batch_home_tmpfs(bad)


def test_a_batch_container_gets_the_home_and_keeps_its_read_only_root():
    args = build_secure_docker_args(
        image="img", container_name="c", gpu=False, runtime="runc", writable_home=HOME
    )
    assert "--read-only" in args
    assert args[args.index("--user") + 1] == f"{BATCH_UID}:{BATCH_GID}"
    assert batch_home_tmpfs(HOME) in _tmpfs_values(args)


def test_without_a_home_a_batch_container_is_as_before():
    args = build_secure_docker_args(image="img", container_name="c", gpu=False, runtime="runc")
    assert not [v for v in _tmpfs_values(args) if v.startswith("/home")]


def test_an_interactive_container_is_not_given_the_batch_home():
    args = build_secure_docker_args(
        image="img",
        container_name="c",
        gpu=False,
        runtime="runc",
        interactive=True,
        writable_home=HOME,
    )
    assert batch_home_tmpfs(HOME) not in _tmpfs_values(args)


# ── which home the worker covers ────────────────────────────────────────


def _tar(files: dict[str, bytes | None], root: str = "jovyan") -> bytes:
    """A `docker cp` stream of a home: name -> bytes for a file, None for a directory."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        top = tarfile.TarInfo(root)
        top.type = tarfile.DIRTYPE
        tar.addfile(top)
        for name, data in files.items():
            info = tarfile.TarInfo(f"{root}/{name}")
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeCp:
    def __init__(self, stream: bytes, err: bytes, code: int):
        self.stdout = io.BytesIO(stream)
        self.stderr = io.BytesIO(err)
        self._code = code

    def poll(self):
        return self._code

    def wait(self, timeout=None):
        return self._code

    def kill(self):
        pass


@pytest.fixture
def docker(monkeypatch):
    """A fake docker CLI: an image config, and what `docker cp` of its home streams."""
    state = {
        "config": {"Env": ["PATH=/usr/bin", f"HOME={HOME}"], "WorkingDir": HOME},
        "home": _tar({".bashrc": b"x" * 3800, ".jupyter/": None, "work": None}),
        "cp_err": b"",
        "cp_code": 0,
        "calls": [],
    }

    def run(cmd, **kwargs):
        state["calls"].append(cmd)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(state["config"]), "")
        if cmd[:2] == ["docker", "create"]:
            return subprocess.CompletedProcess(cmd, 0, "cid123\n", "")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command {cmd}")

    def popen(cmd, **kwargs):
        state["calls"].append(cmd)
        assert cmd == ["docker", "cp", f"cid123:{HOME}", "-"]
        return _FakeCp(state["home"], state["cp_err"], state["cp_code"])

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    monkeypatch.setattr(worker_agent.subprocess, "Popen", popen)
    return state


def test_a_jupyter_style_home_is_covered_and_the_inspection_is_removed(docker):
    assert worker_agent.batch_home_to_cover("img", {}) == HOME
    assert ["docker", "rm", "-f", "cid123"] in docker["calls"]
    create = next(c for c in docker["calls"] if c[:2] == ["docker", "create"])
    assert "start" not in create and "run" not in create, "the image's code never runs"


def test_a_home_the_job_names_is_the_jobs_own(docker):
    assert worker_agent.batch_home_to_cover("img", {"HOME": "/cache/home"}) is None
    assert docker["calls"] == []


def test_an_image_that_declares_no_home_is_left_alone(docker):
    docker["config"] = {"Env": ["PATH=/usr/bin"], "WorkingDir": "/app"}
    assert worker_agent.batch_home_to_cover("img", None) is None


@pytest.mark.parametrize("home", ["/", "relative/home"])
def test_a_home_that_is_not_a_home_is_left_alone(docker, home):
    docker["config"] = {"Env": [f"HOME={home}"], "WorkingDir": "/"}
    assert worker_agent.batch_home_to_cover("img", None) is None


def test_a_working_directory_below_the_home_is_never_hidden(docker):
    docker["config"]["WorkingDir"] = f"{HOME}/app"
    assert worker_agent.batch_home_to_cover("img", None) is None


@pytest.mark.parametrize(
    "files",
    [
        {"app.py": b"print(1)"},  # the job's code
        {"work": None, "work/notebook.ipynb": b"{}"},  # something inside a directory
        {".local/lib/site.py": b"x" * (2 << 20)},  # a user-site install
        {f".f{i}": b"" for i in range(500)},  # too much to be a skeleton
    ],
    ids=["a file", "a filled directory", "over 1 MiB", "too many entries"],
)
def test_a_home_with_content_is_left_as_the_image_has_it(docker, files):
    docker["home"] = _tar(files)
    assert worker_agent.batch_home_to_cover("img", None) is None
    assert ["docker", "rm", "-f", "cid123"] in docker["calls"]


def test_a_home_the_image_does_not_have_is_covered(docker):
    docker["home"] = b""
    docker["cp_err"] = b"Error response from daemon: Could not find the file /home/jovyan"
    docker["cp_code"] = 1
    assert worker_agent.batch_home_to_cover("img", None) == HOME


def test_a_home_that_cannot_be_read_is_left_alone(docker):
    docker["home"] = b""
    docker["cp_err"] = b"Error response from daemon: permission denied"
    docker["cp_code"] = 1
    assert worker_agent.batch_home_to_cover("img", None) is None


def test_the_worker_passes_the_home_only_for_batch_jobs():
    source = worker_agent.__file__
    text = open(source, encoding="utf-8").read()
    assert "if not is_interactive:\n            writable_home = batch_home_to_cover(" in text
    assert "writable_home=writable_home," in text
