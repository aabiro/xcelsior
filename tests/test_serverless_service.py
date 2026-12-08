"""Serverless service layer unit tests (no GPU required)."""

import os
import time
import uuid
from unittest.mock import patch

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_API_TOKEN", "")

from serverless.autoscaler import (
    AutoscalerInput,
    compute_desired_workers,
    free_concurrency_slots,
    should_scale_up,
    workers_to_mark_draining,
    workers_to_reap,
)
from serverless.keys import create_endpoint_key, key_has_scope, validate_key
from serverless.metering import compute_gpu_seconds, estimate_cost_cad, token_cost_metadata
from serverless.openai_proxy import (
    OpenAIProxyError,
    capability_gate,
    model_task,
    normalize_route,
    worker_base_url,
)
from serverless.repo import (
    EndpointCreate,
    ServerlessRepo,
    WORKER_STATE_BOOTING,
    WORKER_STATE_DRAINING,
    WORKER_STATE_IDLE,
    WORKER_STATE_READY,
    WORKER_STATE_TERMINATED,
)
from serverless.service import (
    ALLOWED_MANAGED_ENGINES,
    ServerlessService,
    WalletPreflightError,
    _preset_image_for_engine,
    _preset_startup_command,
)
from serverless.streams import format_done_chunk, format_sse_event


class TestManagedEngines:
    def test_allowed_managed_engines(self):
        assert ALLOWED_MANAGED_ENGINES == frozenset({"vllm", "tgi", "sglang"})

    def test_preset_image_for_engine(self):
        assert _preset_image_for_engine("vllm") == "vllm/vllm-openai:v0.8.5"
        assert "text-generation-inference" in _preset_image_for_engine("tgi")
        assert "sglang" in _preset_image_for_engine("sglang")

    def test_preset_startup_command_for_engine(self):
        model = "meta-llama/Llama-3.1-8B-Instruct"
        assert "--model" in _preset_startup_command("vllm", model)
        assert _preset_startup_command("tgi", model) == f"--model-id {model}"
        assert model in _preset_startup_command("sglang", model)

    def test_preset_startup_command_task_aware(self):
        # Chat models get the chat-tuned flags; embed/rerank get --task.
        chat = _preset_startup_command("vllm", "meta-llama/Llama-3.3-70B-Instruct")
        # The engine reads the content format from the model's template: forcing
        # "openai" blanked every user message on Qwen3 (2026-12-02).
        assert "--chat-template-content-format" not in chat
        assert "--enable-prefix-caching" in chat
        assert "--task" not in chat
        embed = _preset_startup_command("vllm", "BAAI/bge-m3")
        assert "--task embed" in embed
        assert "--chat-template" not in embed
        rerank = _preset_startup_command("vllm", "BAAI/bge-reranker-v2-m3")
        assert "--task score" in rerank

    @pytest.mark.parametrize("model", ["Qwen/Qwen3-8B", "BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"])
    def test_vllm_listens_on_the_configured_health_check_port(self, model):
        import shlex

        for port in (8080, 9123):
            args = shlex.split(_preset_startup_command("vllm", model, http_port=port))
            assert args[args.index("--port") + 1] == str(port)
            assert args[args.index("--host") + 1] == "0.0.0.0"

    def test_qwen3_startup_includes_eagle3_when_force_enabled(self, monkeypatch):
        monkeypatch.setenv("XCELSIOR_VLLM_EAGLE3_FORCE", "1")
        cmd = _preset_startup_command("vllm", "Qwen/Qwen3-8B")
        assert "--speculative-config" in cmd and "eagle3" in cmd


class TestModelTask:
    def test_classification(self):
        assert model_task("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B") == "chat"
        assert model_task("meta-llama/Llama-3.3-70B-Instruct") == "chat"
        assert model_task("Qwen/Qwen2.5-Coder-32B-Instruct") == "chat"
        assert model_task("BAAI/bge-m3") == "embed"
        assert model_task("nomic-ai/nomic-embed-text-v1.5") == "embed"
        assert model_task("BAAI/bge-reranker-v2-m3") == "rerank"
        assert model_task("VoyageAI/voyage-3") == "embed"
        assert model_task("VoyageAI/voyage-3-code") == "embed"
        assert model_task("Cohere/cohere-rerank-v3.5") == "rerank"
        assert model_task(None) == "chat"

    def test_embeddings_gate_matches_task(self):
        # /v1/embeddings allowed on an embedding endpoint, rejected on a chat one.
        embed_ep = {"mode": "preset", "model_ref": "BAAI/bge-m3"}
        capability_gate("embeddings", embed_ep)  # no raise

        chat_ep = {"mode": "preset", "model_ref": "meta-llama/Llama-3.3-70B-Instruct"}
        with pytest.raises(OpenAIProxyError) as exc:
            capability_gate("embeddings", chat_ep)
        assert exc.value.status_code == 400
        assert exc.value.code == "wrong_model_task"

    def test_chat_gate_rejected_on_embed_endpoint(self):
        embed_ep = {"mode": "preset", "model_ref": "BAAI/bge-m3"}
        with pytest.raises(OpenAIProxyError) as exc:
            capability_gate("chat/completions", embed_ep)
        assert exc.value.code == "wrong_model_task"

    def test_rerank_gate(self):
        rr_ep = {"mode": "preset", "model_ref": "BAAI/bge-reranker-v2-m3"}
        capability_gate("rerank", rr_ep)  # no raise
        chat_ep = {"mode": "preset", "model_ref": "meta-llama/Llama-3.1-8B-Instruct"}
        with pytest.raises(OpenAIProxyError):
            capability_gate("rerank", chat_ep)

    def test_rejects_unknown_managed_engine(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="preset",
            managed_engine="tensorrt",
            model_ref="meta-llama/Llama-3.1-8B-Instruct",
        )
        with pytest.raises(ValueError, match="managed_engine"):
            ServerlessService.validate_endpoint_spec(spec)

    def test_github_custom_without_image_is_valid(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="custom",
            source_type="github",
            source_ref="https://github.com/acme/infer",
        )
        ServerlessService.validate_endpoint_spec(spec)


class TestMultiLora:
    def test_startup_command_adds_lora_flags(self):
        model = "meta-llama/Llama-3.1-8B-Instruct"
        adapters = [
            {"name": "sql-helper", "source": "acme/llama3-sql-lora"},
            {"name": "chat-tune", "source": "acme/llama3-chat-lora"},
        ]
        cmd = _preset_startup_command("vllm", model, adapters)
        assert "--enable-lora" in cmd
        assert "--max-loras 2" in cmd
        assert "sql-helper=acme/llama3-sql-lora" in cmd
        assert "chat-tune=acme/llama3-chat-lora" in cmd

    def test_startup_command_no_lora_flags_without_adapters(self):
        cmd = _preset_startup_command("vllm", "meta-llama/Llama-3.1-8B-Instruct")
        assert "--enable-lora" not in cmd

    def test_valid_spec_with_lora_adapters(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="preset",
            managed_engine="vllm",
            model_ref="meta-llama/Llama-3.1-8B-Instruct",
            lora_adapters=[{"name": "sql-helper", "source": "acme/llama3-sql-lora"}],
        )
        ServerlessService.validate_endpoint_spec(spec)  # no raise

    def test_rejects_lora_on_non_vllm_engine(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="preset",
            managed_engine="tgi",
            model_ref="meta-llama/Llama-3.1-8B-Instruct",
            lora_adapters=[{"name": "sql-helper", "source": "acme/llama3-sql-lora"}],
        )
        with pytest.raises(ValueError, match="preset vLLM"):
            ServerlessService.validate_endpoint_spec(spec)

    def test_rejects_lora_missing_source(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="preset",
            managed_engine="vllm",
            model_ref="meta-llama/Llama-3.1-8B-Instruct",
            lora_adapters=[{"name": "sql-helper"}],
        )
        with pytest.raises(ValueError, match="name.*and.*source"):
            ServerlessService.validate_endpoint_spec(spec)

    def test_rejects_duplicate_lora_names(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="preset",
            managed_engine="vllm",
            model_ref="meta-llama/Llama-3.1-8B-Instruct",
            lora_adapters=[
                {"name": "sql-helper", "source": "acme/a"},
                {"name": "sql-helper", "source": "acme/b"},
            ],
        )
        with pytest.raises(ValueError, match="duplicate"):
            ServerlessService.validate_endpoint_spec(spec)

    def test_rejects_invalid_lora_name(self):
        spec = EndpointCreate(
            owner_id="cust-test",
            mode="preset",
            managed_engine="vllm",
            model_ref="meta-llama/Llama-3.1-8B-Instruct",
            lora_adapters=[{"name": "bad name!", "source": "acme/a"}],
        )
        with pytest.raises(ValueError, match="invalid lora adapter name"):
            ServerlessService.validate_endpoint_spec(spec)

    def test_capability_gate_allows_base_and_adapter_models(self):
        ep = {
            "mode": "preset",
            "model_ref": "meta-llama/Llama-3.1-8B-Instruct",
            "lora_adapters": [{"name": "sql-helper", "source": "acme/llama3-sql-lora"}],
        }
        capability_gate("chat/completions", ep, {"model": "meta-llama/Llama-3.1-8B-Instruct"})
        capability_gate("chat/completions", ep, {"model": "sql-helper"})

    def test_capability_gate_rejects_unknown_model(self):
        ep = {
            "mode": "preset",
            "model_ref": "meta-llama/Llama-3.1-8B-Instruct",
            "lora_adapters": [{"name": "sql-helper", "source": "acme/llama3-sql-lora"}],
        }
        with pytest.raises(OpenAIProxyError) as exc:
            capability_gate("chat/completions", ep, {"model": "not-a-real-model"})
        assert exc.value.code == "model_not_found"


class TestAutoscalerMath:
    def test_no_scale_when_queue_empty(self):
        inp = AutoscalerInput(
            min_workers=0,
            max_workers=4,
            max_concurrency=4,
            scaling_policy_type="queue_request_count",
            scaling_policy_value=2,
            queue_depth=0,
            max_queue_wait_sec=0,
            workers=[{"state": "ready", "current_concurrency": 0}],
        )
        assert compute_desired_workers(inp) == 1

    def test_scale_up_on_queue_depth(self):
        inp = AutoscalerInput(
            min_workers=0,
            max_workers=4,
            max_concurrency=2,
            scaling_policy_type="queue_request_count",
            scaling_policy_value=1,
            queue_depth=5,
            max_queue_wait_sec=0,
            workers=[{"state": "ready", "current_concurrency": 2}],
        )
        assert should_scale_up(inp) is True
        assert compute_desired_workers(inp) >= 2

    def test_scale_up_on_queue_delay(self):
        inp = AutoscalerInput(
            min_workers=0,
            max_workers=4,
            max_concurrency=4,
            scaling_policy_type="queue_delay",
            scaling_policy_value=10,
            queue_depth=3,
            max_queue_wait_sec=15.0,
            workers=[{"state": "ready", "current_concurrency": 4}],
        )
        assert should_scale_up(inp) is True

    def test_free_concurrency_slots(self):
        workers = [
            {"state": "ready", "current_concurrency": 2},
            {"state": "ready", "current_concurrency": 0},
        ]
        assert free_concurrency_slots(workers, 4) == 6

    def test_workers_drain_then_reap_idle(self):
        now = time.time()
        workers = [
            {
                "worker_id": "w1",
                "state": WORKER_STATE_IDLE,
                "current_concurrency": 0,
                "last_heartbeat_at": now - 400,
            },
            {
                "worker_id": "w2",
                "state": WORKER_STATE_READY,
                "current_concurrency": 1,
                "last_heartbeat_at": now - 400,
            },
        ]
        mark = workers_to_mark_draining(workers, desired=0, idle_timeout_sec=300, now=now)
        assert mark == ["w1"]
        draining = [
            {
                "worker_id": "w1",
                "state": WORKER_STATE_DRAINING,
                "current_concurrency": 0,
                "updated_at": now - 60,
            },
            workers[1],
        ]
        reap = workers_to_reap(draining, desired=0, drain_grace_sec=30, now=now)
        assert reap == ["w1"]


class TestMetering:
    def test_compute_gpu_seconds_ceiling(self):
        assert compute_gpu_seconds(100.0, 100.5) == 1
        assert compute_gpu_seconds(100.0, 102.0) == 2
        assert compute_gpu_seconds(None, 200.0) == 0

    def test_estimate_cost(self):
        # 3600s @ $1/hr = $1
        assert estimate_cost_cad(3600, 1.0, 1) == 1.0
        assert estimate_cost_cad(0, 1.0) == 0.0

    def test_token_metadata_observability_only(self):
        meta = token_cost_metadata(1_000_000, 1_000_000)
        assert meta["input_tokens"] == 1_000_000
        assert meta["total_token_cost_cad"] > 0


class TestOpenAIProxy:
    def test_normalize_route(self):
        assert normalize_route("/openai/v1/chat/completions") == "chat/completions"
        assert normalize_route("v1/models") == "models"

    def test_capability_gate_rejects_embeddings_on_chat_model(self):
        # Embeddings are now supported on embedding endpoints, but rejected on a
        # chat endpoint with a clear wrong-model-task error.
        ep = {"mode": "preset", "model_ref": "llama"}
        with pytest.raises(OpenAIProxyError) as exc:
            capability_gate("embeddings", ep, {})
        assert exc.value.status_code == 400
        assert exc.value.code == "wrong_model_task"

    def test_capability_gate_rejects_vision(self):
        ep = {"mode": "preset"}
        body = {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
            ]
        }
        with pytest.raises(OpenAIProxyError) as exc:
            capability_gate("chat/completions", ep, body)
        assert exc.value.code == "vision_not_supported"

    def test_worker_base_url(self):
        assert worker_base_url({"host_ip": "10.0.0.5"}, 8080) == "http://10.0.0.5:8080"

    def test_worker_base_url_uses_mapped_host_port(self):
        row = {
            "host_ip": "10.0.0.5",
            "job_payload": {"http_ports": {"8080": 55123}},
        }
        assert worker_base_url(row, 8080) == "http://10.0.0.5:55123"


class TestStreams:
    def test_sse_format(self):
        out = format_sse_event({"token": "hi"}, event="token", seq_no=1)
        assert "event: token" in out
        assert "data:" in out
        assert format_done_chunk().strip().endswith("[DONE]")


class TestServiceValidation:
    def test_vllm_preset_persists_the_runnable_image_port_and_cache(
        self, monkeypatch, repo, owner_id
    ):
        from serverless.registry_models import ResolvedPresetModel

        monkeypatch.setattr(ServerlessService, "wallet_preflight", lambda *_: None)
        monkeypatch.setattr("serverless.service.replicate_cache_volumes", lambda *a, **kw: {})
        monkeypatch.setattr("serverless.service._preset_lmcache_env", lambda: {})
        monkeypatch.setattr(
            "serverless.registry_models.ensure_preset_model_local",
            lambda ref: ResolvedPresetModel(ref, ref),
        )
        service = ServerlessService(repo)
        endpoint = service.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="runnable-vllm-preset",
                mode="preset",
                model_ref="Qwen/Qwen3-8B",
                min_workers=0,
                http_port=9123,
            ),
            emit_sse=False,
        )
        try:
            stored = repo.get_endpoint(endpoint["endpoint_id"], owner_id=owner_id)
            assert stored["image_ref"] == "vllm/vllm-openai:v0.8.5"
            assert "--port 9123" in stored["startup_command"]
            assert stored["env"]["HF_HOME"] == "/xcelsior-cache/huggingface"
            assert stored["env"]["HF_HUB_CACHE"] == "/xcelsior-cache/huggingface/hub"
        finally:
            repo.soft_delete_endpoint(endpoint["endpoint_id"], owner_id)

    def test_validate_preset_requires_model(self):
        svc = ServerlessService()
        with pytest.raises(ValueError, match="model_ref"):
            svc.validate_endpoint_spec(EndpointCreate(owner_id="c1", mode="preset"))

    def test_wallet_preflight_suspended(self):
        mock_wallet = {"status": "suspended", "balance_cad": 10.0, "grace_until": 0}
        with patch("billing.get_billing_engine") as mock_be:
            mock_be.return_value.get_wallet.return_value = mock_wallet
            with pytest.raises(WalletPreflightError) as exc:
                ServerlessService.wallet_preflight("cust-1")
            assert exc.value.status_code == 402

    def test_execution_mode_and_queue_timeout_persist(self, repo: ServerlessRepo, owner_id: str):
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="mode-fields",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                execution_mode="async",
                queue_timeout_sec=77,
            )
        )
        try:
            stored = repo.get_endpoint(str(ep["endpoint_id"]), owner_id=owner_id)
            assert stored is not None
            assert stored["execution_mode"] == "async"
            assert stored["queue_timeout_sec"] == 77
        finally:
            repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)

    def test_patch_worker_affecting_fields_triggers_reconcile(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="patch-reconcile",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                min_workers=0,
            )
        )
        svc = ServerlessService(repo)
        calls: list[str] = []

        def fake_reconcile(endpoint_id: str) -> dict:
            calls.append(endpoint_id)
            return {"endpoint_id": endpoint_id}

        monkeypatch.setattr(svc, "reconcile_endpoint", fake_reconcile)
        try:
            updated = svc.patch_endpoint(
                str(ep["endpoint_id"]),
                owner_id,
                {"min_workers": 1, "queue_timeout_sec": 180},
            )
            assert updated is not None
            assert updated["min_workers"] == 1
            assert updated["queue_timeout_sec"] == 180
            assert calls == [str(ep["endpoint_id"])]
        finally:
            repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)

    def test_warm_endpoint_provisions_temp_worker_without_mutating_min_workers(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="warm-temp",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                min_workers=0,
                max_workers=1,
            )
        )
        svc = ServerlessService(repo)

        def fake_provision(endpoint_id: str, *args, **kwargs) -> dict:
            return repo.create_worker(
                endpoint_id,
                scheduler_job_id=f"job-{uuid.uuid4().hex[:8]}",
            )

        monkeypatch.setattr(svc, "provision_worker", fake_provision)
        try:
            warm = svc.warm_endpoint(str(ep["endpoint_id"]))
            stored = repo.get_endpoint(str(ep["endpoint_id"]), owner_id=owner_id)
            assert stored is not None
            assert stored["min_workers"] == 0
            assert warm["state"] in {"starting", "booting"}
            assert warm["booting_count"] == 1
            assert len(repo.list_workers(str(ep["endpoint_id"]))) == 1
        finally:
            repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)

    def test_reconcile_reaps_expired_free_worker(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="expired-free-warm",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                min_workers=0,
                max_workers=1,
            )
        )
        worker = repo.create_worker(
            str(ep["endpoint_id"]),
            scheduler_job_id=f"job-{uuid.uuid4().hex[:8]}",
            billing_exempt=True,
            warm_expires_at=time.time() - 1,
        )
        repo.update_worker(str(worker["worker_id"]), state=WORKER_STATE_READY)
        svc = ServerlessService(repo)

        def fake_deprovision(worker_id: str, *, charge: bool = True) -> None:
            assert charge is False
            repo.update_worker(worker_id, state=WORKER_STATE_TERMINATED, released_at=time.time())

        monkeypatch.setattr(svc, "deprovision_worker", fake_deprovision)
        monkeypatch.setattr(svc.dispatcher, "dispatch_for_endpoint", lambda _ep: None)
        result = svc.reconcile_endpoint(str(ep["endpoint_id"]))
        assert result["expired_test_workers"] == 1
        assert repo.get_worker(str(worker["worker_id"]))["state"] == WORKER_STATE_TERMINATED
        repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)

    def test_reconcile_lets_a_slow_cold_start_finish_booting(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        """An endpoint scaled to zero comes back even when its model takes
        longer to start than the endpoint's idle timeout (bge-m3 on an RTX 2060
        took about two minutes; the 60 s idle timeout drained it mid-boot every
        cycle, and the next request started another worker, forever)."""
        from db import _get_pg_pool

        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="slow-cold-start",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                min_workers=0,
                max_workers=1,
                idle_timeout_sec=60,
            )
        )
        worker = repo.create_worker(
            str(ep["endpoint_id"]), scheduler_job_id=f"job-{uuid.uuid4().hex[:8]}"
        )
        long_ago = time.time() - 300
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE serverless_workers SET allocated_at=%s, created_at=%s, updated_at=%s,"
                " last_heartbeat_at=0 WHERE worker_id=%s",
                (long_ago, long_ago, long_ago, str(worker["worker_id"])),
            )
        svc = ServerlessService(repo)
        stopped: list[str] = []
        monkeypatch.setattr(svc, "deprovision_worker", lambda wid, **_kw: stopped.append(wid))
        monkeypatch.setattr(svc.dispatcher, "dispatch_for_endpoint", lambda _ep: None)
        try:
            svc.reconcile_endpoint(str(ep["endpoint_id"]))
            assert repo.get_worker(str(worker["worker_id"]))["state"] == WORKER_STATE_BOOTING
            assert stopped == []
        finally:
            repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)

    def test_a_booting_worker_asks_its_host_to_pull_the_image_once(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        """Reconcile runs every half second while a client waits; one cold
        start sent the RTX 2060 346 prepull commands in an hour."""
        import scheduler
        from db import _get_pg_pool

        host_id = f"host-prepull-{uuid.uuid4().hex[:8]}"
        image = f"example/prepull-{uuid.uuid4().hex[:8]}:1"
        monkeypatch.setattr(scheduler, "get_job", lambda _job_id: {"host_id": host_id})
        svc = ServerlessService(repo)
        worker = {"worker_id": "swk-prepull", "scheduler_job_id": "job-prepull"}
        ep = {"endpoint_id": "sep-prepull", "image_ref": image}

        def asked() -> int:
            with _get_pg_pool().connection() as conn:
                row = conn.execute(
                    "SELECT count(*) AS n FROM agent_commands"
                    " WHERE host_id=%s AND command='prepull_image'",
                    (host_id,),
                ).fetchone()
            return int(row["n"] if isinstance(row, dict) else row[0])

        try:
            for _ in range(5):
                svc._maybe_prepull_worker(worker, ep)
            assert asked() == 1
            # Another image on the same host is its own request.
            svc._maybe_prepull_worker(worker, {**ep, "image_ref": image + "-b"})
            assert asked() == 2
        finally:
            with _get_pg_pool().connection() as conn:
                conn.execute("DELETE FROM agent_commands WHERE host_id=%s", (host_id,))

    def test_reconcile_provisions_exact_desired_worker_count(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="scale-to-three",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                min_workers=3,
                max_workers=3,
            )
        )
        svc = ServerlessService(repo)

        def fake_provision(endpoint_id: str, *args, **kwargs) -> dict:
            return repo.create_worker(
                endpoint_id,
                scheduler_job_id=f"job-{uuid.uuid4().hex[:8]}",
            )

        monkeypatch.setattr(svc, "provision_worker", fake_provision)
        monkeypatch.setattr(svc.dispatcher, "dispatch_for_endpoint", lambda _ep: None)
        result = svc.reconcile_endpoint(str(ep["endpoint_id"]))
        assert result["scaled_up"] == 3
        assert repo.count_active_workers(str(ep["endpoint_id"])) == 3
        for worker in repo.list_workers(str(ep["endpoint_id"])):
            repo.update_worker(str(worker["worker_id"]), state=WORKER_STATE_TERMINATED)
        repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)

    def test_billing_exempt_job_does_not_accrue_token_cost(
        self, monkeypatch, repo: ServerlessRepo, owner_id: str
    ):
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="free-test-job",
                mode="preset",
                model_ref="meta-llama/Llama-3.1-8B-Instruct",
                min_workers=0,
            )
        )
        worker = repo.create_worker(str(ep["endpoint_id"]), billing_exempt=True)
        repo.update_worker(str(worker["worker_id"]), state=WORKER_STATE_READY)
        job = repo.enqueue_job(
            str(ep["endpoint_id"]),
            owner_id,
            {"prompt": "hello"},
            billing_exempt=True,
        )
        claimed = repo.claim_next_job(str(ep["endpoint_id"]), str(worker["worker_id"]))
        assert claimed is not None
        svc = ServerlessService(repo)
        monkeypatch.setattr(svc, "_broadcast", lambda *args, **kwargs: None)
        monkeypatch.setattr(svc, "on_job_terminal", lambda _job: None)
        accrue = monkeypatch.setattr(
            repo,
            "accrue_endpoint_token_cost",
            lambda *args, **kwargs: pytest.fail("free test job accrued billable token cost"),
        )
        assert accrue is None
        done = svc.worker_complete_job(
            str(worker["worker_id"]),
            str(job["job_id"]),
            output={"text": "ok"},
            input_tokens=100,
            output_tokens=20,
        )
        assert done is not None
        assert done["status"] == "COMPLETED"
        assert done["billing_exempt"] is True
        repo.update_worker(str(worker["worker_id"]), state=WORKER_STATE_TERMINATED)
        repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)


def _pg_tables() -> set[str]:
    from db import _get_pg_pool

    pool = _get_pg_pool()
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = 'public'"
        ).fetchall()
        return {r["tablename"] if isinstance(r, dict) else r[0] for r in rows}


@pytest.fixture(scope="module")
def repo():
    required = {"serverless_endpoints", "serverless_workers", "serverless_jobs"}
    if required - _pg_tables():
        pytest.skip("Run alembic upgrade head on test DB")
    return ServerlessRepo()


@pytest.fixture
def owner_id():
    return f"cust-{uuid.uuid4().hex[:12]}"


class TestDispatcherIntegration:
    def test_dispatch_assigns_job_to_worker(self, repo: ServerlessRepo, owner_id: str):
        from serverless.dispatcher import ServerlessDispatcher

        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner_id,
                name="dispatch-test",
                mode="custom",
                image_ref="vllm/vllm-openai:latest",
                max_concurrency=2,
            )
        )
        worker = repo.create_worker(
            str(ep["endpoint_id"]),
            scheduler_job_id=f"job-{uuid.uuid4().hex[:8]}",
        )
        repo.update_worker(str(worker["worker_id"]), state=WORKER_STATE_READY)

        job = repo.enqueue_job(str(ep["endpoint_id"]), owner_id, {"prompt": "x"})
        disp = ServerlessDispatcher(repo)
        claimed = disp.dispatch_for_endpoint(ep)
        assert claimed is not None
        assert claimed["job_id"] == job["job_id"]
        assert claimed["status"] == "IN_PROGRESS"

        w2 = repo.get_worker(str(worker["worker_id"]))
        assert int(w2["current_concurrency"]) == 1

        repo.soft_delete_endpoint(str(ep["endpoint_id"]), owner_id)


class TestKeysIntegration:
    def test_create_and_validate_key(self, repo: ServerlessRepo, owner_id: str):
        raw, row = create_endpoint_key(repo, owner_id, name="ci-key")
        assert raw.startswith("xcel_")
        assert row.get("key_id")
        validated = validate_key(repo, raw)
        assert validated is not None
        assert validated["key_id"] == row["key_id"]
        assert key_has_scope(validated, "inference:write")
        repo.revoke_api_key(str(row["key_id"]), owner_id)
        assert validate_key(repo, raw) is None
