"""A managed vLLM worker runs as 1000:1000 on a read-only root with a noexec /tmp.
It must still have a user name (torch names its compile cache after it) and
caches it may write and execute from, or vLLM reports a supported model's
architecture as "failed to be inspected" and never starts."""

from serverless.service import CACHE_MOUNT, managed_runtime_env
from tests.test_serverless_native_lifecycle import native  # noqa: F401


def test_the_runtime_env_names_a_user_and_puts_every_cache_on_the_volume():
    env = managed_runtime_env(has_cache_volume=True)
    assert env["USER"] == env["LOGNAME"] == "xcelsior"
    for key in (
        "HOME",
        "XDG_CACHE_HOME",
        "VLLM_CACHE_ROOT",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
    ):
        assert env[key].startswith(f"{CACHE_MOUNT}/"), key
    assert env["HF_HUB_CACHE"] == f"{CACHE_MOUNT}/huggingface/hub"


def test_without_a_cache_volume_the_user_name_is_still_set():
    env = managed_runtime_env(has_cache_volume=False)
    assert env["USER"] == "xcelsior"
    assert "HF_HOME" not in env
    assert all(not value.startswith(CACHE_MOUNT) for value in env.values())


def test_provisioning_a_managed_vllm_worker_delivers_the_runtime_env(native):
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET mode='preset', managed_engine='vllm', "
            "cache_volume_id='vol-runtimeenvtest' WHERE endpoint_id=%s",
            (native.ep["endpoint_id"],),
        )
    worker = native.svc.provision_worker(native.ep["endpoint_id"], billable=False)
    assert worker
    jid = worker["scheduler_job_id"]
    try:
        with native.pool.connection() as conn:
            spec = conn.execute("SELECT spec FROM jobs WHERE job_id=%s", (jid,)).fetchone()[0]
        env = spec["environment"]
        assert env["USER"] == "xcelsior"
        assert env["TORCHINDUCTOR_CACHE_DIR"].startswith(f"{CACHE_MOUNT}/")
        assert spec["volume_mounts"] == {"vol-runtimeenvtest": CACHE_MOUNT}
    finally:
        with native.pool.connection() as conn:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (jid,))
            conn.execute("DELETE FROM serverless_workers WHERE scheduler_job_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))
