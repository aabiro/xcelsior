"""A job container's process limit counts its own processes, not the host user's.

Batch containers run as 1000:1000. RLIMIT_NPROC (``--ulimit nproc``) is checked
against every process that UID owns on the host, so on a host whose desktop
user is UID 1000 a vLLM worker failed every exec with EAGAIN before it started
(2026-12-02). ``--pids-limit`` is the container's own cgroup, so it is the one
limit a job container gets.
"""

from security import build_secure_docker_args


def _args(**kwargs):
    return build_secure_docker_args(
        "vllm/vllm-openai:v0.8.5",
        "test-container",
        gpu=True,
        num_gpus=1,
        gpu_device_uuids=["GPU-one"],
        **kwargs,
    )


def _ulimits(args):
    return [args[i + 1] for i, arg in enumerate(args) if arg == "--ulimit"]


def test_a_batch_container_gets_no_nproc_ulimit():
    args = _args()
    assert args[args.index("--user") + 1] == "1000:1000"
    assert not [u for u in _ulimits(args) if u.startswith("nproc")]


def test_an_interactive_container_gets_no_nproc_ulimit():
    assert not [u for u in _ulimits(_args(interactive=True)) if u.startswith("nproc")]


def test_the_container_cgroup_still_bounds_its_processes():
    args = _args()
    assert args[args.index("--pids-limit") + 1] == "4096"
