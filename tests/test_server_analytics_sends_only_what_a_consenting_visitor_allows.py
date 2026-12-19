"""Server analytics send only what a consenting visitor allows (api/analytics).

The API reports a few product events to PostHog: a slow or failed request, a
verified email, a checkout created and a deposit completed, an AI generation's
timing and token counts, a GPU job submitted or stopped. Every event needs the
banner's consent on the request (or, for a webhook, on the account); the
monitor's accounts and an account id that is an email address send nothing;
the browser's PostHog headers can join the visitor's session but never choose
the account; and no event carries a request body, a prompt, a URL with its
query, or a raw job id.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import analytics

USER = {"user_id": "usr_7f3a9c21", "email": "renter@example.org", "preferences": {}}
GRANTED = {"X-Marketing-Consent": "granted"}


class _Recorder:
    """The PostHog client's ``capture``, recording instead of sending."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict]] = []

    def capture(self, event: str, distinct_id: str, properties: dict) -> None:
        self.events.append((event, distinct_id, dict(properties)))


@pytest.fixture
def sent(monkeypatch) -> list[tuple[str, str, dict]]:
    recorder = _Recorder()
    monkeypatch.setattr(analytics, "_client", recorder)
    monkeypatch.setattr(analytics, "_logs", None)
    return recorder.events


def _client(user: dict, *, status: int = 200, fail: bool = False) -> TestClient:
    """An app whose authenticated middleware reports through analytics.observe."""

    async def thing(request):
        if fail:
            raise RuntimeError("handler failed")
        analytics.capture("thing_viewed", kind="example")
        return PlainTextResponse("ok", status_code=status)

    class Authenticated(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            return await analytics.observe(request, user, call_next)

    app = Starlette(
        routes=[Route("/api/things/{thing_id}", thing)], middleware=[Middleware(Authenticated)]
    )
    return TestClient(app, raise_server_exceptions=False)


# ── Consent, and whose events they are ──────────────────────────────


def test_without_the_banners_consent_nothing_is_sent(sent):
    client = _client(USER)
    assert client.get("/api/things/41").status_code == 200
    assert client.get("/api/things/41", headers={"X-Marketing-Consent": "denied"}).text == "ok"
    assert sent == []


def test_with_consent_an_event_is_the_accounts_own(sent):
    assert _client(USER).get("/api/things/41", headers=GRANTED).status_code == 200
    assert sent == [("thing_viewed", USER["user_id"], {"kind": "example"})]


@pytest.mark.parametrize(
    "user",
    [
        {**USER, "email": "synthetic-canary+abc123@example.com"},
        {**USER, "preferences": {"synthetic": True}},
        {**USER, "user_id": "renter@example.org"},
        {**USER, "user_id": ""},
    ],
    ids=["canary-address", "marked-synthetic", "email-as-id", "no-id"],
)
def test_the_monitors_accounts_and_an_email_id_send_nothing(sent, user):
    _client(user).get("/api/things/41", headers=GRANTED)
    assert sent == []


def test_the_browser_joins_its_session_only_for_the_account_signed_in(sent):
    session = str(uuid.uuid4())
    client = _client(USER)
    same = {**GRANTED, "X-POSTHOG-DISTINCT-ID": USER["user_id"], "X-POSTHOG-SESSION-ID": session}
    client.get("/api/things/41", headers=same)
    other = {**same, "X-POSTHOG-DISTINCT-ID": "usr_someone_else"}
    client.get("/api/things/41", headers=other)
    malformed = {**same, "X-POSTHOG-SESSION-ID": "not-a-session-" + "x" * 22}
    client.get("/api/things/41", headers=malformed)

    assert [(event, who) for event, who, _ in sent] == [("thing_viewed", USER["user_id"])] * 3
    assert sent[0][2]["$session_id"] == session
    # Another account's header never takes the event, and never joins the session.
    assert "$session_id" not in sent[1][2]
    assert "$session_id" not in sent[2][2]


# ── Slow and failed requests ─────────────────────────────────────────


def test_a_slow_request_is_reported_by_its_route_not_its_path(sent, monkeypatch):
    monkeypatch.setattr(analytics, "SLOW_API_MS", 0)
    _client(USER).get("/api/things/41?token=secret", headers=GRANTED)
    (slow,) = [props for event, _, props in sent if event == "api_request_slow"]
    assert slow["route"] == "/api/things/{thing_id}"
    assert slow["method"] == "GET" and slow["status"] == 200
    assert isinstance(slow["duration_ms"], int)
    assert "41" not in str(slow) and "secret" not in str(slow)


@pytest.mark.parametrize("fail", [False, True], ids=["5xx-response", "handler-raised"])
def test_a_failed_request_is_reported_with_its_status(sent, monkeypatch, fail):
    monkeypatch.setattr(analytics, "SLOW_API_MS", 10**9)
    response = _client(USER, status=503, fail=fail).get("/api/things/41", headers=GRANTED)
    assert response.status_code == (500 if fail else 503)
    failed = [props for event, _, props in sent if event == "api_request_failed"]
    assert [props["status"] for props in failed] == [500 if fail else 503]
    assert not [event for event, _, _ in sent if event == "api_request_slow"]


def test_a_fast_successful_request_reports_nothing_but_its_own_events(sent, monkeypatch):
    monkeypatch.setattr(analytics, "SLOW_API_MS", 10**9)
    _client(USER).get("/api/things/41", headers=GRANTED)
    assert [event for event, _, _ in sent] == ["thing_viewed"]


def test_a_client_that_fails_never_fails_the_request(monkeypatch, caplog):
    class Broken:
        def capture(self, *args, **kwargs):
            raise ConnectionError("posthog unreachable")

    monkeypatch.setattr(analytics, "_client", Broken())
    monkeypatch.setattr(analytics, "SLOW_API_MS", 0)
    with caplog.at_level(logging.WARNING, logger="xcelsior.analytics"):
        assert _client(USER).get("/api/things/41", headers=GRANTED).text == "ok"
    assert "PostHog capture failed (ConnectionError)" in caplog.text


# ── Deposits ─────────────────────────────────────────────────────────


def test_a_deposit_is_counted_once_and_only_with_consent(sent):
    analytics.deposit_completed(USER, {"dedup": False}, "stripe", True)
    analytics.deposit_completed(USER, {"dedup": True}, "stripe", True)  # a retried webhook
    analytics.deposit_completed(USER, {"dedup": False}, "paypal", False)
    analytics.deposit_completed(None, {"dedup": False}, "paypal", True)
    assert sent == [("credits_deposit_completed", USER["user_id"], {"payment_method": "stripe"})]


# ── AI generations ───────────────────────────────────────────────────


@pytest.fixture
def visitor():
    token = analytics._visitor.set(analytics._Visitor(USER["user_id"], "sess-1", "trace-1"))
    yield
    analytics._visitor.reset(token)


def test_a_generation_reports_its_timing_and_tokens_and_nothing_it_said(sent, visitor):
    with analytics.generation("anthropic", "claude-test") as usage:
        usage.update(prompt_tokens=120, completion_tokens=48, prompt="never sent")
    ((event, who, props),) = sent
    assert (event, who) == ("$ai_generation", USER["user_id"])
    assert props["$ai_provider"] == "anthropic" and props["$ai_model"] == "claude-test"
    assert props["$ai_input_tokens"] == 120 and props["$ai_output_tokens"] == 48
    assert props["$ai_trace_id"] == "trace-1" and props["$ai_session_id"] == "sess-1"
    assert props["$ai_latency"] >= 0
    assert "never sent" not in str(props)
    assert "$ai_is_error" not in props


def test_a_provider_failure_is_an_error(sent, visitor):
    with pytest.raises(RuntimeError):
        with analytics.generation("openai", "gpt-test"):
            raise RuntimeError("provider returned 529: overloaded")
    ((_, _, props),) = sent
    assert props["$ai_is_error"] is True and props["$ai_error"] == "RuntimeError"
    assert "overloaded" not in str(props)


def test_a_stream_the_visitor_closed_is_not_a_provider_error(sent, visitor):
    async def stream():
        with analytics.generation("anthropic", "claude-test") as usage:
            usage["prompt_tokens"] = 30
            yield "one"
            yield "two"

    async def read_one_and_leave():
        chunks = stream()
        assert await chunks.__anext__() == "one"
        await chunks.aclose()

    asyncio.run(read_one_and_leave())
    ((_, _, props),) = sent
    assert props["cancelled"] is True and "$ai_is_error" not in props
    assert props["$ai_input_tokens"] == 30


_TEXT = [{"choices": [{"delta": {"content": "Hel"}}]}, {"choices": [{"delta": {"content": "lo"}}]}]


@pytest.mark.parametrize(
    ("provider", "asks", "chunks"),
    [
        # OpenAI and Gemini send the counts once, in a last chunk with no
        # choices, and only when the request asks for them.
        (
            "openai",
            True,
            [*_TEXT, {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 48}}],
        ),
        (
            "gemini",
            True,
            [*_TEXT, {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 48}}],
        ),
        # xAI sends the running totals on every chunk, unasked.
        (
            "xai",
            False,
            [
                {**_TEXT[0], "usage": {"prompt_tokens": 120, "completion_tokens": 1}},
                {**_TEXT[1], "usage": {"prompt_tokens": 120, "completion_tokens": 48}},
            ],
        ),
    ],
)
def test_an_openai_compatible_stream_reports_its_token_counts(
    sent, visitor, monkeypatch, provider, asks, chunks
):
    import ai_assistant

    requests = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        ai_assistant.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(reply), **kwargs),
    )
    question = [{"role": "user", "content": "what is my balance"}]

    async def read() -> list[str]:
        stream = ai_assistant._stream_text_completion(provider, "key", "model-x", question, 64)
        return [piece async for piece in stream]

    assert asyncio.run(read()) == ["Hel", "lo"]
    (payload,) = requests
    assert payload.get("stream_options") == ({"include_usage": True} if asks else None)
    ((event, who, props),) = sent
    assert (event, who) == ("$ai_generation", USER["user_id"])
    assert props["$ai_provider"] == provider and props["$ai_model"] == "model-x"
    assert props["$ai_input_tokens"] == 120 and props["$ai_output_tokens"] == 48
    assert "balance" not in str(props) and "Hel" not in str(props)


def test_a_generation_outside_a_consenting_request_sends_nothing(sent):
    with analytics.generation("anthropic", "claude-test") as usage:
        usage["prompt_tokens"] = 1
    assert sent == []


# ── GPU jobs ─────────────────────────────────────────────────────────


def test_a_job_is_named_by_a_keyed_reference_never_its_id(sent, visitor, monkeypatch):
    monkeypatch.setenv("XCELSIOR_PRIVACY_REFERENCE_SECRET", "reference-key")
    job = {
        "job_id": "j-9f2c",
        "gpu_model": "NVIDIA GeForce RTX 4090",
        "status": "running",
        "submitted_at": time.time() - 90,
        "started_at": time.time() - 60,
    }
    analytics.job_submitted(job)
    analytics.job_exit(job, "terminated")
    submitted, ended = [props for _, _, props in sent]
    expected = hmac.digest(b"reference-key", b"posthog:gpu-job:v1:j-9f2c", "sha256").hex()
    assert submitted == {"gpu_model": "RTX 4090", "job_ref": expected, "$session_id": "sess-1"}
    assert ended["job_ref"] == expected and ended["outcome"] == "terminated"
    assert ended["previous_status"] == "running" and ended["started"] is True
    assert 80 <= ended["age_seconds"] <= 100
    assert "j-9f2c" not in str(sent)


def test_without_the_reference_secret_a_job_has_no_reference(sent, visitor, monkeypatch):
    monkeypatch.delenv("XCELSIOR_PRIVACY_REFERENCE_SECRET", raising=False)
    analytics.job_submitted({"job_id": "j-9f2c", "gpu_model": "Quantum Card 9"})
    assert [props for _, _, props in sent] == [{"gpu_model": None, "$session_id": "sess-1"}]


# ── The client itself ────────────────────────────────────────────────


def test_tests_never_start_a_client():
    analytics.start()
    assert analytics._client is None


def test_the_sdk_accepts_the_settings_and_stops_cleanly(monkeypatch):
    """A rejected setting would leave production silently without analytics."""
    import env_config
    from posthog import Posthog

    monkeypatch.setattr(env_config, "resolve_env", lambda: "production")
    monkeypatch.setenv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "phc_settings_check")
    monkeypatch.setenv("NEXT_PUBLIC_POSTHOG_HOST", "https://us.i.posthog.com/")
    try:
        analytics.start()
        assert isinstance(analytics._client, Posthog)
        assert analytics._logs is not None
    finally:
        analytics.stop()
    assert analytics._client is None and analytics._logs is None


def test_only_posthogs_own_ingestion_hosts_are_used(monkeypatch, caplog):
    import env_config

    monkeypatch.setattr(env_config, "resolve_env", lambda: "dev")
    monkeypatch.setattr(env_config, "is_production", lambda: False)
    monkeypatch.setenv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "phc_settings_check")
    monkeypatch.setenv("NEXT_PUBLIC_POSTHOG_HOST", "https://collector.example.org")
    with caplog.at_level(logging.WARNING, logger="xcelsior.analytics"):
        analytics.start()
    assert analytics._client is None
    assert "NEXT_PUBLIC_POSTHOG_HOST" in caplog.text
