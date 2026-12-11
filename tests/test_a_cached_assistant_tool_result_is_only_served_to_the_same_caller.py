"""A cached Xcel AI tool result stays with the caller it was computed for.

The 30-second tool cache used to key only on the tool name and arguments.
The wizard prefetches billing with empty arguments, so the next person on the
same worker received the first person's wallet, keys, and notifications.
"""

import pytest

import ai_assistant


def _isolate_cache():
    ai_assistant._tool_cache.clear()


@pytest.fixture(autouse=True)
def _clear_tool_cache():
    _isolate_cache()
    yield
    _isolate_cache()


def _pin_scope(monkeypatch):
    """Scope comes from the request, not a database lookup."""
    monkeypatch.setattr(
        "routes._deps._effective_billing_customer_id",
        lambda user: str(user.get("customer_id") or user.get("user_id") or ""),
    )
    monkeypatch.setattr(
        "routes._deps._user_team_id",
        lambda user: str(user.get("team_id") or "").strip() or None,
    )


def _user(email, user_id, customer_id, team_id="", **extra):
    return {
        "email": email,
        "user_id": user_id,
        "customer_id": customer_id,
        "team_id": team_id,
        **extra,
    }


async def _cached(name, user):
    return await ai_assistant._exec_tool_cached(name, {}, user)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_name",
    ["get_billing_summary", "get_wallet_transactions", "get_invoices"],
)
async def test_a_cached_billing_tool_is_not_served_to_another_user(monkeypatch, tool_name):
    _pin_scope(monkeypatch)
    seen = []

    def handler(_args, user):
        seen.append(user["email"])
        return {"owner": user["email"]}

    monkeypatch.setitem(ai_assistant._TOOL_HANDLERS, tool_name, handler)
    first = await _cached(tool_name, _user("ada@example.com", "user-ada", "cust-ada"))
    second = await _cached(tool_name, _user("bea@example.com", "user-bea", "cust-bea"))
    assert first["owner"] == "ada@example.com"
    assert second["owner"] == "bea@example.com"
    assert seen == ["ada@example.com", "bea@example.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["list_api_keys", "get_ssh_keys"])
async def test_cached_keys_are_not_served_to_another_user(monkeypatch, tool_name):
    _pin_scope(monkeypatch)

    def handler(_args, user):
        return {"owner": user["email"], "keys": [user["email"]]}

    monkeypatch.setitem(ai_assistant._TOOL_HANDLERS, tool_name, handler)
    await _cached(tool_name, _user("ada@example.com", "user-ada", "cust-ada"))
    second = await _cached(tool_name, _user("bea@example.com", "user-bea", "cust-bea"))
    assert second["owner"] == "bea@example.com"
    assert second["keys"] == ["bea@example.com"]


@pytest.mark.asyncio
async def test_cached_notifications_are_not_served_to_another_user(monkeypatch):
    _pin_scope(monkeypatch)

    def handler(_args, user):
        return {"owner": user["email"], "notifications": [{"title": user["email"]}]}

    monkeypatch.setitem(ai_assistant._TOOL_HANDLERS, "get_notifications", handler)
    await _cached("get_notifications", _user("ada@example.com", "user-ada", "cust-ada"))
    second = await _cached("get_notifications", _user("bea@example.com", "user-bea", "cust-bea"))
    assert second["owner"] == "bea@example.com"
    assert second["notifications"] == [{"title": "bea@example.com"}]


@pytest.mark.asyncio
async def test_the_same_user_switching_team_gets_the_new_teams_billing_summary(monkeypatch):
    """The billing customer stays the same; only the active team changes."""
    _pin_scope(monkeypatch)

    def handler(_args, user):
        return {"team": user.get("team_id") or ""}

    monkeypatch.setitem(ai_assistant._TOOL_HANDLERS, "get_billing_summary", handler)
    personal = _user("ada@example.com", "user-ada", "cust-shared", team_id="team-east")
    switched = _user("ada@example.com", "user-ada", "cust-shared", team_id="team-west")
    first = await _cached("get_billing_summary", personal)
    second = await _cached("get_billing_summary", switched)
    assert first["team"] == "team-east"
    assert second["team"] == "team-west"


@pytest.mark.asyncio
async def test_a_tool_that_depends_on_the_caller_role_is_not_cached(monkeypatch):
    _pin_scope(monkeypatch)

    def handler(_args, user):
        return {"role": user.get("role", "user")}

    monkeypatch.setitem(ai_assistant._TOOL_HANDLERS, "get_account_info", handler)
    member = _user("ada@example.com", "user-ada", "cust-ada", role="user")
    admin = _user("ada@example.com", "user-ada", "cust-ada", role="admin")
    await _cached("get_account_info", member)
    second = await _cached("get_account_info", admin)
    assert second["role"] == "admin"


@pytest.mark.asyncio
async def test_the_same_caller_is_served_the_cached_billing_summary(monkeypatch):
    _pin_scope(monkeypatch)
    calls = {"n": 0}

    def handler(_args, user):
        calls["n"] += 1
        return {"owner": user["email"], "n": calls["n"]}

    monkeypatch.setitem(ai_assistant._TOOL_HANDLERS, "get_billing_summary", handler)
    user = _user("ada@example.com", "user-ada", "cust-ada")
    first = await _cached("get_billing_summary", user)
    second = await _cached("get_billing_summary", user)
    assert first["owner"] == "ada@example.com"
    assert second["n"] == 1
    assert calls["n"] == 1
