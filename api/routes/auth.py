"""Routes: auth."""

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re

import analytics
import env_config
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, model_validator

from routes._deps import (
    AUTH_REQUIRED,
    MAX_SESSION_LIFETIME,
    SESSION_EXPIRY,
    VALID_ACCOUNT_ROLES,
    XCELSIOR_ENV,
    _AUTH_COOKIE_NAME,
    _admin_flag,
    _check_auth_rate_limit as _deps_check_auth_rate_limit,
    _clear_auth_cookie as _deps_clear_auth_cookie,
    _create_session as _deps_create_session,
    _get_current_user as _deps_get_current_user,
    _get_real_client_ip as _deps_get_real_client_ip,
    _hash_password as _deps_hash_password,
    _is_platform_admin as _deps_is_platform_admin,
    _merge_auth_user as _deps_merge_auth_user,
    _team_context_for_user as _deps_team_context_for_user,
    _require_admin as _deps_require_admin,
    _require_auth as _deps_require_auth,
    _require_person_present as _deps_require_person_present,
    _require_user_grant as _deps_require_user_grant,
    _require_write_access as _deps_require_write_access,
    _canonical_owner_id,
    _oauth_workspace_customer_id,
    _oauth_workspace_team_id,
    _require_oauth_client_access,
    _require_oauth_client_write,
    _user_can_access_oauth_client,
    _require_team_instance_write,
    _set_auth_cookie as _deps_set_auth_cookie,
    _set_mfa_challenge_cookie,
    _set_session_cookies,
    _apply_browser_trust,
    _presented_trusted_browser,
    _trusted_browser_cookie_kwargs,
    _forget_login_attempts,
    _take_login_attempt,
    _take_shared_rate_slot,
    broadcast_sse,
    log,
)
import gpu_free_emails
import trusted_browsers
import usernames
from scheduler import (
    API_TOKEN,
    alert,
    list_jobs,
    log,
)
from db import MfaStore, NotificationStore, UserStore
from billing import get_billing_engine
from reputation import get_reputation_engine
import hashlib as _hashlib
import httpx as _httpx
import urllib.parse as _urllib_parse
import account_emails
from routes.teams import _send_team_email, greeting_name
from oauth_service import (
    revoke_access_token,
    revoke_client_credentials_jwt,
    revoke_user_sessions,
    ACCESS_TOKEN_TTL_SEC,
    DEVICE_CODE_INTERVAL_SEC,
    MCP_RESOURCE_AUDIENCE,
    OAUTH_AUDIENCE,
    REFRESH_COOKIE_NAME,
    REFRESH_TOKEN_TTL_SEC,
    OAuthGrantError,
    approve_device_code,
    device_verification_url,
    authenticate_client,
    build_deprecation_headers,
    canonical_mcp_resource,
    create_oauth_client,
    normalize_resource_indicator,
    exchange_authorization_code,
    exchange_device_code,
    get_client,
    hash_secret,
    issue_authorization_code,
    issue_client_credentials_jwt,
    issue_device_authorization,
    issue_user_tokens,
    redirect_uri_matches,
    revoke_refresh_session,
    revoke_sessions_or_raise,
    rotate_refresh_token,
    consume_social_oauth_state,
    store_social_oauth_state,
)
from okta_signin import (
    OktaSignInError,
    authorization_params as _okta_authorization_params,
    empty_profile_updates as _okta_empty_profile_updates,
    grants_admin as _okta_grants_admin,
    jwks_url as _okta_jwks_url,
    mapped_account as _okta_mapped_account,
    merge_profile as _okta_merge_profile,
    new_nonce as _okta_new_nonce,
    pkce_pair as _okta_pkce_pair,
    preference_patch as _okta_preference_patch,
    token_request as _okta_token_request,
    validate_id_token as _okta_validate_id_token,
)

router = APIRouter()


def _validated_resource_indicator(body: dict) -> str:
    return normalize_resource_indicator(body.get("resource"))


# OAuth configuration
VALID_KEY_SCOPES = {"full-access", "read-only"}
_OAUTH_BASE_URL = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
# Okta is one org's own sign-in server, so its addresses come from that org's
# issuer (for example https://example.okta.com/oauth2/default) instead of being
# fixed like Google's. Without an https issuer the provider stays unconfigured.
_OKTA_ISSUER = os.environ.get("OKTA_ISSUER", "").strip().rstrip("/")
if not _OKTA_ISSUER.startswith("https://"):
    _OKTA_ISSUER = ""
_OAUTH_PROVIDERS = {
    "google": {
        "client_id": os.environ.get("GOOGLE_CLIENT_ID", ""),
        "client_secret": os.environ.get("GOOGLE_CLIENT_SECRET", ""),
        "authorize_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "userinfo_url": "https://www.googleapis.com/oauth2/v2/userinfo",
        "scopes": "openid email profile",
    },
    "github": {
        "client_id": os.environ.get("GITHUB_CLIENT_ID", ""),
        "client_secret": os.environ.get("GITHUB_CLIENT_SECRET", ""),
        "authorize_url": "https://github.com/login/oauth/authorize",
        "token_url": "https://github.com/login/oauth/access_token",
        "userinfo_url": "https://api.github.com/user",
        "scopes": "read:user user:email",
    },
    "huggingface": {
        "client_id": os.environ.get("HUGGINGFACE_CLIENT_ID", ""),
        "client_secret": os.environ.get("HUGGINGFACE_CLIENT_SECRET", ""),
        "authorize_url": "https://huggingface.co/oauth/authorize",
        "token_url": "https://huggingface.co/oauth/token",
        "userinfo_url": "https://huggingface.co/oauth/userinfo",
        "scopes": "openid profile email",
    },
    "okta": {
        "client_id": os.environ.get("OKTA_CLIENT_ID", "") if _OKTA_ISSUER else "",
        "client_secret": os.environ.get("OKTA_CLIENT_SECRET", ""),
        "authorize_url": f"{_OKTA_ISSUER}/v1/authorize",
        "token_url": f"{_OKTA_ISSUER}/v1/token",
        "userinfo_url": f"{_OKTA_ISSUER}/v1/userinfo",
        "scopes": "openid email profile address",
    },
    "facebook": {
        "client_id": os.environ.get("FACEBOOK_CLIENT_ID", ""),
        "client_secret": os.environ.get("FACEBOOK_CLIENT_SECRET", ""),
        "authorize_url": "https://www.facebook.com/v25.0/dialog/oauth",
        "token_url": "https://graph.facebook.com/v25.0/oauth/access_token",
        "userinfo_url": "https://graph.facebook.com/v25.0/me?fields=id,name,email",
        "scopes": "public_profile email",
    },
}
_OAUTH_STATE_TTL = 600


def _sanitize_oauth_redirect(path: str | None) -> str:
    value = str(path or "").strip()
    if not value or not value.startswith("/") or value.startswith("//"):
        return "/dashboard"
    return value


# ── Helper: _set_auth_cookie ──


def _set_auth_cookie(response, token: str):
    """Add httpOnly session cookie to response."""
    return _deps_set_auth_cookie(response, token)


# ── Helper: _clear_auth_cookie ──


def _clear_auth_cookie(response):
    """Remove session cookie."""
    return _deps_clear_auth_cookie(response)


# ── Helper: _hash_password ──


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256."""
    return _deps_hash_password(password, salt)


# ── Helper: _is_platform_admin ──


def _is_platform_admin(user: dict | None) -> bool:
    """Platform admin privilege is independent from the account role."""
    return _deps_is_platform_admin(user)


# ── Helper: _merge_auth_user ──


def _merge_auth_user(base: dict, full_user: dict | None = None) -> dict:
    """Overlay live user/account data onto a session or API-key auth payload."""
    return _deps_merge_auth_user(base, full_user)


# ── Helper: _create_session ──


def _create_session(email: str, user: dict, request: Request | None = None) -> dict:
    """Create a session token for a user."""
    return _deps_create_session(email, user, request)


def _demo_account_refused(user, request: Request) -> bool:
    """True when ``user`` is the demo account and this caller's address may not use it."""
    from routes._deps import _demo_refused_here

    return _demo_refused_here(dict(user), request)


# ── Helper: _get_current_user ──


def _get_current_user(request: Request) -> dict | None:
    """Extract user from Authorization header or session cookie."""
    return _deps_get_current_user(request)


# ── Helper: _require_auth ──


def _require_auth(request: Request) -> dict:
    """Return the current user or raise 401."""
    return _deps_require_auth(request)


# ── Helper: _require_admin ──


def _require_admin(request: Request) -> dict:
    """Return the current user or raise 403 if they lack platform admin access."""
    return _deps_require_admin(request)


# ── Helper: _require_write_access ──


def _require_write_access(request: Request):
    """Raise 403 if the current user is using a read-only API key on a mutating request."""
    return _deps_require_write_access(request)


def _check_auth_rate_limit(request: Request) -> None:
    _deps_check_auth_rate_limit(request)


def _require_user_grant(request: Request, *, allow_api_key: bool = False) -> dict:
    return _deps_require_user_grant(request, allow_api_key=allow_api_key)


def _require_person_present(request: Request) -> dict:
    return _deps_require_person_present(request)


def _build_auth_response(
    token_bundle: dict,
    *,
    user: dict | None = None,
    status_code: int = 200,
    extra: dict | None = None,
    deprecated_surface: str | None = None,
) -> JSONResponse:
    body = {
        "ok": True,
        "access_token": token_bundle["access_token"],
        "token_type": token_bundle.get("token_type", "Bearer"),
        "expires_in": token_bundle.get("expires_in", ACCESS_TOKEN_TTL_SEC),
    }
    if user is not None:
        auth_user = {
            "user_id": user.get("user_id", ""),
            "email": user.get("email", ""),
            "name": user.get("name", ""),
            "role": user.get("role", "submitter"),
            "is_admin": True if _is_platform_admin(user) else False,
            "customer_id": user.get("customer_id"),
            "provider_id": user.get("provider_id"),
            "team_id": user.get("team_id"),
            "username": user.get("username") or None,
        }
        auth_user.update(_deps_team_context_for_user(auth_user))
        body["user"] = auth_user
    if extra:
        body.update(extra)
    resp = JSONResponse(content=body, status_code=status_code)
    _set_session_cookies(resp, token_bundle)
    if deprecated_surface:
        for key, value in build_deprecation_headers(deprecated_surface).items():
            resp.headers[key] = value
    return resp


def _oauth_error_response(
    exc: OAuthGrantError, *, deprecated_surface: str | None = None
) -> JSONResponse:
    resp = JSONResponse(status_code=exc.status_code, content=exc.payload())
    for key, value in exc.headers.items():
        resp.headers[key] = value
    if deprecated_surface:
        for key, value in build_deprecation_headers(deprecated_surface).items():
            resp.headers[key] = value
    return resp


async def _parse_request_body(request: Request) -> dict:
    content_type = request.headers.get("content-type", "").lower()
    if "application/x-www-form-urlencoded" in content_type:
        raw = (await request.body()).decode()
        return {key: value for key, value in _urllib_parse.parse_qsl(raw, keep_blank_values=True)}
    try:
        body = await request.json()
    except Exception:
        body = {}
    return body if isinstance(body, dict) else {}


def _extract_client_credentials(request: Request, body: dict) -> tuple[str, str | None]:
    auth = request.headers.get("authorization", "")
    if auth.startswith("Basic "):
        try:
            raw = base64.b64decode(auth[6:]).decode()
            client_id, client_secret = raw.split(":", 1)
            return client_id, client_secret
        except Exception:
            raise OAuthGrantError("invalid_client", "Invalid client authorization", status_code=401)
    client_id = str(body.get("client_id", "")).strip()
    client_secret = str(body.get("client_secret", "")).strip() or None
    return client_id, client_secret


def _current_refresh_token(request: Request, user: dict | None = None) -> str:
    refresh_token = request.cookies.get(REFRESH_COOKIE_NAME, "").strip()
    if refresh_token:
        return refresh_token
    if user and str(user.get("session_token", "")).strip():
        return str(user.get("session_token", "")).strip()
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:].strip()
    return ""


def _validate_oauth_client_redirect(client: dict, redirect_uri: str) -> None:
    allowed = list(client.get("redirect_uris") or [])
    if allowed and not any(redirect_uri_matches(entry, redirect_uri) for entry in allowed):
        raise OAuthGrantError("invalid_request", "redirect_uri is not registered for this client")


async def _oauth_token_grant_response(
    request: Request,
    body: dict,
    *,
    deprecated_surface: str | None = None,
) -> JSONResponse:
    try:
        grant_type = str(body.get("grant_type", "")).strip()
        client_id, client_secret = _extract_client_credentials(request, body)
        client = authenticate_client(client_id, client_secret)

        if grant_type == "authorization_code":
            if "authorization_code" not in list(client.get("grant_types") or []):
                raise OAuthGrantError(
                    "unauthorized_client", "Client is not allowed to use authorization_code"
                )
            redirect_uri = str(body.get("redirect_uri", "")).strip()
            code = str(body.get("code", "")).strip()
            code_verifier = str(body.get("code_verifier", "")).strip()
            resource = normalize_resource_indicator(body.get("resource"), default="") or None
            if not redirect_uri or not code or not code_verifier:
                raise OAuthGrantError(
                    "invalid_request", "code, redirect_uri, and code_verifier are required"
                )
            token_bundle = exchange_authorization_code(
                client=client,
                code=code,
                redirect_uri=redirect_uri,
                code_verifier=code_verifier,
                request=request,
                resource=resource,
            )
        elif grant_type == "refresh_token":
            refresh_token = str(body.get("refresh_token", "")).strip()
            if not refresh_token:
                raise OAuthGrantError("invalid_request", "refresh_token is required")
            token_bundle = rotate_refresh_token(refresh_token, request)
        elif grant_type == "urn:ietf:params:oauth:grant-type:device_code":
            if grant_type not in list(client.get("grant_types") or []):
                raise OAuthGrantError(
                    "unauthorized_client", "Client is not allowed to use device_code"
                )
            device_code = str(body.get("device_code", "")).strip()
            resource = normalize_resource_indicator(body.get("resource"), default="") or None
            if not device_code:
                raise OAuthGrantError("invalid_request", "device_code is required")
            token_bundle = exchange_device_code(
                client=client, device_code=device_code, request=request, resource=resource
            )
        elif grant_type == "client_credentials":
            if client.get("client_type") != "confidential":
                raise OAuthGrantError(
                    "unauthorized_client", "Public clients cannot use client_credentials"
                )
            if grant_type not in list(client.get("grant_types") or []):
                raise OAuthGrantError(
                    "unauthorized_client", "Client is not allowed to use client_credentials"
                )
            scopes = str(body.get("scope", "")).strip()
            resource = normalize_resource_indicator(body.get("resource"), default="") or None
            token_bundle = issue_client_credentials_jwt(
                client,
                [scope for scope in scopes.split() if scope] or list(client.get("scopes") or []),
                audience=resource,
            )
        else:
            raise OAuthGrantError("unsupported_grant_type", "Unsupported grant_type")
    except OAuthGrantError as exc:
        return _oauth_error_response(exc, deprecated_surface=deprecated_surface)

    resp = JSONResponse(content=token_bundle)
    if (
        grant_type in {"authorization_code", "refresh_token"}
        and client.get("client_id") == "xcelsior-web"
    ):
        _set_session_cookies(resp, token_bundle)
    if deprecated_surface:
        for key, value in build_deprecation_headers(deprecated_surface).items():
            resp.headers[key] = value
    return resp


# ── Model: RegisterRequest ──


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=128)
    password: str = Field(..., min_length=8, max_length=128)
    name: str = Field("", max_length=64)
    role: str = Field("submitter", max_length=32)  # submitter | provider
    # The public handle (core/usernames.py). The web form always sends one;
    # API clients that predate handles may leave it out and claim one later.
    username: str | None = Field(None, max_length=64)


# ── Model: LoginRequest ──


class LoginRequest(BaseModel):
    """An email address or a username, and the password.

    ``email`` is the field's old name and is still accepted for clients that
    send it; ``identifier`` wins when both are present.
    """

    identifier: str = Field("", max_length=128)
    email: str = Field("", max_length=128)
    password: str = Field(..., min_length=8, max_length=128)
    #: "Trust this browser" on the sign-in page. Absent means not ticked, so a
    #: client that never sends it never leaves a long-lived cookie behind.
    trust_browser: bool = False

    @model_validator(mode="after")
    def _one_identifier(self) -> "LoginRequest":
        if not (self.identifier or self.email).strip():
            raise ValueError("Enter your email or username")
        return self

    @property
    def account(self) -> str:
        return (self.identifier or self.email).strip()


#: Every way a password sign-in can fail answers with this, so the answer says
#: nothing about whether the email or username belongs to an account.
_LOGIN_REFUSED = "Invalid email, username or password"

#: A fixed salt for the hash run when no account matches, so an unknown
#: identifier costs the same PBKDF2 work as a wrong password.
_NO_ACCOUNT_SALT = "0" * 32


def _is_email_identifier(identifier: str) -> bool:
    """An ``@`` after the first character makes an email address; ``@kestrel`` is a handle."""
    return "@" in str(identifier or "").strip()[1:]


def _account_for_identifier(identifier: str) -> dict | None:
    """The account an email address or a username names, or None.

    An identifier with an ``@`` inside it is an email address; anything else
    is a username, looked up in its canonical form. A held old handle does not
    sign anyone in: it only redirects profile links.
    """
    value = str(identifier or "").strip()
    if _is_email_identifier(value):
        return UserStore.get_user(value.lower())
    handle = usernames.canonical(value)
    if usernames.problem(handle) is not None:
        return None
    return UserStore.get_user_by_username(handle)


def _username_refusal(reason: str, *, can_rename_at: Any = None) -> HTTPException:
    """The HTTP answer for a handle that cannot be used, carrying its reason key."""
    messages = {
        "length": (
            f"A username is {usernames.MIN_LENGTH} to {usernames.MAX_LENGTH} characters long."
        ),
        "characters": "A username uses lower-case letters and digits, with single - or _ between.",
        "reserved": "That username is reserved.",
        "taken": "That username is taken.",
        "cooldown": (
            f"A username can be changed once every {usernames.RENAME_COOLDOWN_DAYS} days."
        ),
    }
    status = 422 if reason in ("length", "characters", "reserved") else 409
    error: dict[str, Any] = {
        "code": f"username_{reason}",
        "reason": reason,
        "message": messages.get(reason, "That username cannot be used."),
    }
    if can_rename_at is not None:
        error["can_rename_at"] = _iso(can_rename_at)
    return HTTPException(status, {"error": error})


#: The live availability check is typed into, so it gets a budget of its own
#: rather than the ten-per-five-minutes sign-in budget.
_USERNAME_CHECK_LIMIT = int(os.environ.get("XCELSIOR_USERNAME_CHECK_RATE_LIMIT", "60"))
_USERNAME_CHECK_WINDOW_SEC = 60
_USERNAME_CHECK_NAMESPACE = "runtime.username_check_rate_limit"
#: Per-process fallback only, for when shared state is down.
_USERNAME_CHECK_BUCKETS: dict[str, deque] = defaultdict(deque)
_USERNAME_CHECK_LOCK = threading.Lock()

#: Where an OAuth sign-up's provider login (GitHub ``login``, Hugging Face
#: username) is kept in ``users.preferences`` until the account claims a handle.
_USERNAME_SEED_KEY = "username_seed"


def _username_suggestion(full_user: dict) -> str | None:
    """A handle to prefill for an account without one: the provider login, else the name."""
    if full_user.get("username"):
        return None
    seed = str(_parse_user_preferences(full_user).get(_USERNAME_SEED_KEY) or "")
    return usernames.suggestion_base(seed, str(full_user.get("name") or "")) or None


# ── Model: ProfileUpdateRequest ──


class ProfileUpdateRequest(BaseModel):
    name: str | None = Field(None, max_length=64)
    role: str | None = Field(None, max_length=32)
    country: str | None = Field(None, max_length=32)
    province: str | None = Field(None, max_length=32)
    business_name: str | None = Field(None, max_length=200)
    gst_hst_number: str | None = Field(None, max_length=20)
    # The business's public face (business_profile.py). Blank clears a field.
    business_display_name: str | None = Field(None, max_length=200)
    business_website: str | None = Field(None, max_length=400)
    business_tagline: str | None = Field(None, max_length=400)
    address_line1: str | None = Field(None, max_length=200)
    address_line2: str | None = Field(None, max_length=200)
    city: str | None = Field(None, max_length=80)
    postal_code: str | None = Field(None, max_length=32)
    account_type: str | None = Field(None, max_length=16)
    onboarding_intent: str | None = Field(None, max_length=16)


def _validate_profile_values(body: ProfileUpdateRequest, user: dict) -> None:
    from host_metadata import profile_address_values, require_address_location

    if body.name is not None:
        body.name = body.name.strip()
        if not body.name:
            raise HTTPException(422, "Name is required")
    current = UserStore.get_user(user["email"]) or {}
    if body.account_type is not None and body.account_type not in {"individual", "business"}:
        raise HTTPException(422, "Choose a personal or business account")
    if body.onboarding_intent is not None and body.onboarding_intent not in {
        "rent",
        "provide",
        "both",
    }:
        raise HTTPException(422, "Choose whether to rent GPUs, provide GPUs, or both")
    candidate = {**current, **body.model_dump(exclude_none=True)}
    if (
        candidate.get("account_type") == "business"
        and not str(candidate.get("business_name") or "").strip()
    ):
        raise HTTPException(422, "Business name is required for a business account")
    if candidate.get("account_type") != "business" and any(
        (getattr(body, key) or "").strip() for key in _BUSINESS_FACE_FIELDS
    ):
        raise HTTPException(
            422,
            "A business profile needs a business account. Switch the account type to Business first.",
        )
    if body.country is not None or body.province is not None:
        try:
            location = require_address_location(
                str(candidate.get("country") or ""), str(candidate.get("province") or "")
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        body.country, body.province = location["country"], location["province"]
        candidate.update(location)
    address_fields = {"address_line1", "address_line2", "city", "postal_code"}
    if address_fields & body.model_fields_set or (
        current.get("address_line1") and {"country", "province"} & body.model_fields_set
    ):
        try:
            cleaned, errors = profile_address_values(candidate)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if errors:
            raise HTTPException(422, "Complete valid required address fields: " + ", ".join(errors))
        for key in address_fields:
            setattr(body, key, cleaned[key])


def _account_profile_updates(body: ProfileUpdateRequest) -> dict:
    return {
        key: getattr(body, key)
        for key in (
            "address_line1",
            "address_line2",
            "city",
            "postal_code",
            "account_type",
            "onboarding_intent",
        )
        if getattr(body, key) is not None
    }


_BUSINESS_FACE_FIELDS = ("business_display_name", "business_website", "business_tagline")


def _business_profile_updates(body: ProfileUpdateRequest) -> dict:
    """Business name, GST/HST number and the public profile. Blank clears a field."""
    from business_profile import normalize_display_name, normalize_tagline, normalize_website
    from seller_identity import normalize_business_name, normalize_gst_hst

    updates: dict = {}
    try:
        if body.business_name is not None:
            updates["business_name"] = normalize_business_name(body.business_name)
        if body.gst_hst_number is not None:
            updates["gst_hst_number"] = normalize_gst_hst(body.gst_hst_number)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        if body.business_display_name is not None:
            updates["business_display_name"] = normalize_display_name(body.business_display_name)
        if body.business_website is not None:
            updates["business_website"] = normalize_website(body.business_website)
        if body.business_tagline is not None:
            updates["business_tagline"] = normalize_tagline(body.business_tagline)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return updates


def _business_face(full_user: dict, user_id: str) -> dict:
    """What `/api/auth/me` says about the business profile.

    The logo is reported only for a business account, so switching back to a
    personal account hides it without deleting it.
    """
    face: dict = {key: full_user.get(key) or "" for key in _BUSINESS_FACE_FIELDS}
    face["business_logo_url"] = None
    face["business_logo_tile"] = "none"
    if full_user.get("account_type") != "business":
        return face
    try:
        from business_profile import logo_url
        from db import BusinessLogoStore

        meta = BusinessLogoStore.meta(user_id)
    except Exception:
        meta = None
    if meta:
        face["business_logo_url"] = logo_url(meta["updated_at"])
        face["business_logo_tile"] = meta["tile"]
    return face


def _parse_user_preferences(full_user: dict) -> dict:
    raw = full_user.get("preferences", {})
    if isinstance(raw, str):
        try:
            import json as _json

            raw = _json.loads(raw)
        except Exception:
            raw = {}
    return raw if isinstance(raw, dict) else {}


def _merge_user_preferences(email: str, patch: dict) -> None:
    if not patch:
        return
    existing_user = UserStore.get_user(email) or {}
    merged = {**_parse_user_preferences(existing_user), **patch}
    UserStore.update_user(email, {"preferences": merged})


class OAuthClientCreateRequest(BaseModel):
    client_name: str = Field(min_length=1, max_length=128)
    redirect_uris: list[str] = Field(default_factory=list, max_length=20)
    grant_types: list[str] = Field(default_factory=lambda: ["client_credentials"], max_length=10)
    # No default grant. A client that registers without naming scopes gets
    # none, and is refused by every scope-checked route until it asks for
    # what it needs. The old default was ["api"], a wildcard.
    scopes: list[str] = Field(default_factory=list, max_length=20)
    client_type: str = Field(default="confidential", pattern="^(confidential|public)$")
    is_first_party: bool = False


class DeviceVerificationRequest(BaseModel):
    user_code: str = Field(min_length=8, max_length=32)


@router.get("/.well-known/oauth-authorization-server", tags=["Auth"])
def oauth_authorization_server_metadata(request: Request):
    from oauth_registration import CIMD_ENABLED, DCR_ENABLED

    base_url = str(request.base_url).rstrip("/")
    metadata = {
        "issuer": _OAUTH_BASE_URL.rstrip("/"),
        "authorization_endpoint": f"{base_url}/oauth/authorize",
        "token_endpoint": f"{base_url}/oauth/token",
        "device_authorization_endpoint": f"{base_url}/oauth/device/authorize",
        "grant_types_supported": [
            "authorization_code",
            "refresh_token",
            "client_credentials",
            "urn:ietf:params:oauth:grant-type:device_code",
        ],
        "response_types_supported": ["code"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": [
            "client_secret_post",
            "client_secret_basic",
            "none",
        ],
        # Deliberately NOT every scope this server enforces.
        #
        # Per the MCP authorization spec, `scopes_supported` "is intended to
        # represent the minimal set of scopes necessary for basic
        # functionality", and a client that receives no `scope` in a
        # `WWW-Authenticate` challenge falls back to requesting *everything*
        # listed here. Publishing the operator scopes therefore meant an
        # ordinary MCP client's first connection asked the user to grant
        # `hosts:evict` and `control_plane:operate` — platform-operator
        # authority, for a chat client. The spec names this as a common mistake
        # under Scope Minimization.
        #
        # Operator scopes are still real, still enforced, and still described in
        # `SCOPE_DESCRIPTIONS` so a consent screen can render them when an admin
        # deliberately grants one. They are simply not advertised as a baseline.
        # `tests/test_advertised_scopes_are_minimal.py` asserts the disjointness.
        "scopes_supported": [
            "profile",
            "email",
            "offline_access",
            "instances:read",
            "instances:write",
            "instances:operate",
            "billing:read",
            "billing:write",
            "hosts:read",
            "hosts:write",
            "mcp_actions:approve",
            "gpu:read",
            "marketplace:read",
            "events:read",
            "inference:read",
            "inference:write",
            # What the MCP tools need beyond the above (the quick-connect token
            # set). Clients that pick scopes from this list rather than from
            # the resource metadata otherwise sign in without SSH, volume and
            # terminal access and every one of those tools refuses them.
            "instances:connect",
            "ssh:write",
            "volumes:read",
            "volumes:write",
            "artifacts:read",
            "providers:read",
            "reputation:read",
            # In the connector ceiling since plan §8.3. Clients that read this
            # list instead of the resource metadata (VS Code) would otherwise
            # never ask for it.
            "ssh:read",
            # In the connector ceiling for the same reason: the top-up tools
            # need it, and VS Code only learns about it here.
            "billing:topup",
            # register_provider. Same reason as the two above.
            "providers:onboard",
        ],
        "service_documentation": f"{_OAUTH_BASE_URL.rstrip('/')}/docs",
        "jwks_uri": f"{base_url}/.well-known/jwks.json",
        "resource_indicators_supported": True,
    }
    # Client identification, advertised in the order clients should prefer it.
    # CIMD first: it is what Anthropic and OpenAI recommend for a directory
    # connector, and it keeps a high-traffic listing from turning into an
    # unbounded client-registration table.
    if CIMD_ENABLED:
        metadata["client_id_metadata_document_supported"] = True
    if DCR_ENABLED:
        metadata["registration_endpoint"] = f"{base_url}/oauth/register"
        # RFC 7591 §1.5: an open registration endpoint says so, so a client
        # does not go hunting for an initial access token it will never get.
        metadata["registration_endpoint_auth_methods_supported"] = ["none"]
    return metadata


@router.get("/.well-known/jwks.json", tags=["Auth"])
def oauth_jwks_document():
    from oauth_service import oauth_jwks

    return oauth_jwks()


_BRAND_DIR = Path(__file__).resolve().parent.parent / "templates" / "brand"


@lru_cache(maxsize=None)
def _brand_mark(name: str) -> str:
    """Return a brand SVG as a data URI so OAuth pages carry their own logo.

    The API renders these pages wherever it runs, including hosts with no
    frontend to serve /site-assets. tests/test_mcp_connector_flow.py keeps the
    copies in api/templates/brand identical to the frontend's public assets.
    """
    svg = (_BRAND_DIR / name).read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii")


#: How long the "Authentication complete" page stays up before it hands the
#: browser back to the app. At 1.2 s the page flashed past and read as a jolt;
#: the user asked for at least two seconds more. The handoff bar fills over the
#: same time, so the wait reads as intentional rather than stalled.
_OAUTH_RETURN_DELAY_MS = 3200


def _oauth_page(*, title: str, content: str, wide: bool = False, script: str = "") -> str:
    """Use the site's canonical brand and auth theme without its application bundle."""
    import html as _html

    styles = """
  @font-face { font-family: Geist; font-style: normal; font-weight: 400 500;
    font-display: swap; src: url('/brand-system/Geist-Medium.ttf') format('truetype'); }
  @font-face { font-family: Geist; font-style: normal; font-weight: 600 800;
    font-display: swap; src: url('/brand-system/Geist-SemiBold.ttf') format('truetype'); }
  :root { color-scheme: dark; --bg: #05070e; --panel: #0d1320; --text: #f0f4fa;
    --muted: #9aa7bd; --edge: rgba(255,255,255,.12); --line: rgba(255,255,255,.07);
    --surface: rgba(255,255,255,.025); --cyan: #38dbff; --violet: #9b6dff;
    --mesh-a: rgba(56,219,255,.1); --mesh-b: rgba(155,109,255,.13);
    --button-bg: #f0f4fa; --button-text: #0b0f19; --shadow: rgba(0,0,0,.45); }
  :root[data-theme=light] { color-scheme: light; --bg: #e7ebf5; --panel: #fff;
    --text: #0f1830; --muted: #4d5975; --edge: rgba(16,26,48,.15);
    --line: rgba(16,26,48,.1); --surface: rgba(16,26,48,.025);
    --cyan: #0e7d95; --violet: #6d28d9; --mesh-a: rgba(34,197,235,.15);
    --mesh-b: rgba(139,80,245,.15); --button-bg: #0f1830; --button-text: #fff;
    --shadow: rgba(23,37,84,.14); }
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; min-height: 100dvh; padding: 44px 20px;
    display: grid; place-items: center; color: var(--text);
    font-family: Geist, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: radial-gradient(ellipse at 12% 0%, var(--mesh-a), transparent 52%),
      radial-gradient(ellipse at 95% 85%, var(--mesh-b), transparent 55%), var(--bg); }
  body::before { content: ''; position: fixed; inset: 0; pointer-events: none;
    background-image: linear-gradient(var(--line) 1px, transparent 1px),
      linear-gradient(90deg, var(--line) 1px, transparent 1px);
    background-size: 72px 72px; opacity: .25;
    mask-image: radial-gradient(ellipse at center, #000, transparent 72%); }
  main { position: relative; width: min(100%, 520px); padding: 38px;
    border: 1px solid var(--edge); border-radius: 24px;
    background: linear-gradient(145deg, var(--surface), transparent 60%), var(--panel);
    box-shadow: 0 28px 80px -28px var(--shadow), inset 0 1px 0 var(--line); }
  main.wide { width: min(100%, 640px); }
  main::before { content: ''; position: absolute; top: -1px; left: 40px; right: 40px;
    height: 1px; background: linear-gradient(90deg, transparent, var(--cyan), var(--violet), transparent);
    opacity: .7; }
  .brand { display: flex; align-items: center; justify-content: center; gap: 14px;
    margin: 0 0 34px; }
  .brand-mark { width: 44px; height: 44px; filter: drop-shadow(0 7px 18px var(--mesh-a)); }
  .brand-wordmark { display: block; width: auto; height: 24px; }
  .brand-dark { display: none; }
  :root[data-theme=light] .brand-light { display: none; }
  :root[data-theme=light] .brand-dark { display: block; }
  .eyebrow { display: flex; align-items: center; gap: 8px; margin-bottom: 14px;
    color: var(--cyan); font-size: 11px; font-weight: 600; letter-spacing: .13em;
    line-height: 1.4; text-transform: uppercase; }
  .eyebrow::before { content: ''; display: block; width: 5px; height: 5px;
    border-radius: 50%; background: currentColor; }
  h1 { margin: 0; font-size: clamp(27px, 4vw, 34px); line-height: 1.12;
    font-weight: 600; letter-spacing: -.035em; overflow-wrap: anywhere; }
  p { color: var(--muted); font-size: 14px; line-height: 1.65; }
  .intro { margin: 14px 0 24px; }
  .account { display: flex; align-items: center; gap: 11px; padding: 12px 14px;
    border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
  .account-icon { display: grid; place-items: center; width: 32px; height: 32px;
    border: 1px solid var(--edge); border-radius: 50%; color: var(--cyan); flex: none; }
  .account-icon svg { width: 17px; height: 17px; }
  .account-label { display: block; color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .account-email { font-size: 13px; overflow-wrap: anywhere; }
  .clienturi { color: var(--cyan); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .permission-heading { display: flex; justify-content: space-between; align-items: baseline;
    gap: 12px; margin: 25px 0 8px; }
  .permission-heading h2 { margin: 0; font-size: 14px; font-weight: 600; }
  .permission-heading span { color: var(--muted); font-size: 11px; }
  .permissions { max-height: 360px; overflow-y: auto; scrollbar-width: thin;
    scrollbar-color: var(--edge) transparent; border: 1px solid var(--line);
    border-radius: 14px; background: var(--surface); padding: 0 16px; }
  fieldset { min-width: 0; margin: 0; padding: 15px 0; border: 0; }
  fieldset + fieldset { border-top: 1px solid var(--line); }
  legend { float: left; width: 100%; padding: 0; margin-bottom: 9px;
    color: var(--muted); font-size: 10px; font-weight: 600; letter-spacing: .1em;
    text-transform: uppercase; }
  .permission { clear: both; display: flex; gap: 11px; align-items: flex-start;
    padding: 8px 0; cursor: pointer; }
  .permission input { width: 17px; height: 17px; flex: none; margin: 2px 0 0;
    accent-color: var(--cyan); cursor: pointer; }
  .permission-required, .permission-required input { cursor: default; }
  .permission input:disabled { opacity: .6; }
  .permission-copy { display: block; font-size: 13px; line-height: 1.5; }
  .permission code { display: block; margin-top: 3px; color: var(--muted);
    font-size: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .resource { font-size: 11px; margin: 13px 0 0; overflow-wrap: anywhere; }
  .resource code { color: var(--muted); font: inherit; }
  .permission-details { margin-top: 14px; font-size: 13px; color: var(--muted); overflow-wrap: anywhere; }
  .permission-details summary { cursor: pointer; }
  label[for="launch-secret"] { display: block; margin: 22px 0 8px; font-size: 14px; font-weight: 600; }
  #launch-secret { display: block; width: 100%; padding: 12px; border: 1px solid var(--edge);
    border-radius: 10px; font: inherit; font-size: 16px; background: var(--surface); color: var(--text); }
  #launch-secret-note { margin: 8px 0 0; font-size: 13px; overflow-wrap: anywhere; }
  .intro[data-testid="launch-summary"], .foot code { overflow-wrap: anywhere; }
  .actions { display: flex; gap: 10px; margin-top: 25px; }
  button, .button { display: inline-flex; align-items: center; justify-content: center;
    min-height: 46px; padding: 11px 20px; border: 1px solid var(--edge);
    border-radius: 11px; font: inherit; font-size: 13px; font-weight: 600;
    text-decoration: none; cursor: pointer; transition: background .15s, opacity .15s; }
  .actions button { flex: 1; }
  .approve { background: var(--button-bg); color: var(--button-text); border-color: transparent; }
  .approve:hover { opacity: .86; text-decoration: none; }
  .deny { background: transparent; color: var(--muted); }
  .deny:hover { background: var(--surface); color: var(--text); }
  :focus-visible { outline: 2px solid var(--cyan); outline-offset: 4px; }
  .foot { margin: 23px 0 0; color: var(--muted); font-size: 11px; line-height: 1.7; }
  .foot a { color: var(--muted); text-underline-offset: 3px; }
  .result { text-align: center; }
  .result .eyebrow { justify-content: center; }
  .result .intro { margin-bottom: 0; }
  .result > h1 + .returning { border: 0; padding: 0; margin: 14px 0 0;
    color: var(--muted); font-size: 14px; }
  .returning { padding-top: 24px; margin: 25px 0 0; border-top: 1px solid var(--line);
    color: var(--text); font-size: 13px; }
  .returning span { color: var(--muted); }
  .handoff { position: relative; overflow: hidden; height: 2px; width: 96px;
    margin: 28px auto 0; border-radius: 3px; background: var(--line); }
  .handoff::after { content: ""; position: absolute; inset: 0; border-radius: inherit;
    background: linear-gradient(90deg, var(--cyan), var(--violet));
    transform-origin: left center; animation: handoff-fill __HANDOFF_MS__ms linear forwards; }
  @keyframes handoff-fill { from { transform: scaleX(0); } to { transform: scaleX(1); } }
  .safe-close { margin: 22px 0 0; color: var(--muted); font-size: 13px; }
  .close-link { color: var(--cyan); text-decoration: underline; text-underline-offset: 3px; cursor: pointer; }
  .close-link:hover { opacity: .85; }
  .result .foot { margin-top: 19px; }
  @media (max-width: 540px) { body { padding: 20px 14px; }
    main { padding: 28px 22px; border-radius: 20px; }
    .brand { margin-bottom: 27px; } .brand-mark { width: 38px; height: 38px; }
    .brand-wordmark { height: 21px; } .permissions { max-height: 42vh; }
    .permission-heading { align-items: flex-start; flex-direction: column; gap: 4px; } }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; }
    .handoff::after { animation: none; } }
""".replace("__HANDOFF_MS__", str(_OAUTH_RETURN_DELAY_MS))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<meta name="referrer" content="no-referrer">
<title>{_html.escape(title)} — Xcelsior</title>
<link rel="icon" href="{_brand_mark('favicon.svg')}" type="image/svg+xml">
<script>(function(){{try{{var t=localStorage.getItem('xcelsior-theme');
document.documentElement.dataset.theme=t==='light'?'light':'dark';}}catch(e){{}}}})();</script>
<style>{styles}</style></head>
<body><main class="{'wide' if wide else ''}">
  <div class="brand" aria-label="Xcelsior">
    <img class="brand-mark" src="{_brand_mark('icon-gradient.svg')}" alt="" width="44" height="44">
    <img class="brand-wordmark brand-light" src="{_brand_mark('wordmark-light.svg')}" alt="Xcelsior" width="114" height="24">
    <img class="brand-wordmark brand-dark" src="{_brand_mark('wordmark-dark.svg')}" alt="Xcelsior" width="114" height="24">
  </div>
  {content}
</main>{script}</body></html>"""


_OAUTH_CLOSE_NOTICE = (
    '<p class="safe-close">It’s safe to '
    '<a class="close-link" href="#close" role="button" data-close-window>close</a> '
    "this window.</p>"
)


def _oauth_close_script(callback_json: str | None = None) -> str:
    """Wire the inline 'close' hyperlink without dropping a pending OAuth callback."""
    handoff_prelude = ""
    before_close = ""
    if callback_json is not None:
        handoff_prelude = (
            f"var handedOff=false;var callbackUrl={callback_json};"
            f"window.setTimeout(function(){{window.location.replace({callback_json});}},{_OAUTH_RETURN_DELAY_MS});"
            f"window.setTimeout(function(){{handedOff=true;}},{_OAUTH_RETURN_DELAY_MS});"
        )
        before_close = (
            "if(!handedOff){handedOff=true;window.location.replace(callbackUrl);"
            "window.setTimeout(attemptClose,350);return;}"
        )
    return (
        "<script>(function(){"
        f"{handoff_prelude}"
        "var link=document.querySelector('[data-close-window]');"
        "if(!link)return;"
        "function attemptClose(){window.close();"
        "window.setTimeout(function(){if(!window.closed&&link.parentElement){"
        "link.parentElement.setAttribute('role','status');"
        "link.parentElement.textContent='Your browser kept this tab open \\u2014 press \\u2318W or Ctrl+W to close it.';"
        "}},150);}"
        "function onActivate(e){if(e.type==='keydown'&&e.key!==' '&&e.key!=='Spacebar')return;"
        f"e.preventDefault();{before_close}attemptClose();}}"
        "link.addEventListener('click',onActivate);"
        "link.addEventListener('keydown',onActivate);"
        "})();</script>"
    )


def _oauth_error_page(title: str, detail: str, status: int) -> str:
    """Keep a failed authorization in the same branded flow as consent."""
    import html as _html

    return _oauth_page(
        title=title,
        content=f"""<section class="result">
  <div class="eyebrow">Authorization interrupted · {_html.escape(str(status))}</div>
  <h1>{_html.escape(title)}</h1>
  <p class="intro">{_html.escape(detail)}</p>
  {_OAUTH_CLOSE_NOTICE}
</section>""",
        script=_oauth_close_script(),
    )


def _oauth_browser_error(request: Request, status: int, title: str, detail: str):
    """Render a branded HTML page for browser callers; raise JSON HTTPException for API clients."""
    from fastapi.responses import HTMLResponse

    wants_html = "text/html" in request.headers.get("accept", "").lower()
    if not wants_html:
        raise HTTPException(status, detail)
    return HTMLResponse(content=_oauth_error_page(title, detail, status), status_code=status)


def _required_consent_scopes(scopes: list[str], resource: str) -> set[str]:
    """Keep the requested MCP tool baseline selected without widening a request."""
    from oauth_service import MCP_QUICK_CONNECT_SCOPES

    if canonical_mcp_resource(resource) != MCP_RESOURCE_AUDIENCE:
        return set()
    return set(scopes) & set(MCP_QUICK_CONNECT_SCOPES)


def _oauth_consent_page(
    *,
    client: dict,
    user: dict,
    scopes: list[str],
    resource: str,
    consent_key: str,
    launch_plan: dict | None = None,
) -> str:
    """Present every requested capability as an explicit, selectable permission.

    With `launch_plan`, the app reopened its sign-in to have a launch approved
    (see `remember_launch_approval`): the launch is the question, and the
    connection's permissions, unchanged, fold away beneath it.
    """
    import html as _html

    from oauth_service import describe_scope

    def esc(value: object) -> str:
        return _html.escape(str(value or ""))

    client_name = esc(client.get("client_name") or client.get("client_id"))
    client_uri = str(client.get("client_uri") or "").strip()
    try:
        parsed_client_uri = _urllib_parse.urlsplit(client_uri)
        client_hostname = parsed_client_uri.hostname
    except ValueError:
        client_hostname = None
    client_link = (
        f' <a class="clienturi" href="{esc(client_uri)}" rel="noopener noreferrer nofollow" '
        f'target="_blank">{esc(client_hostname)}</a>'
        if client_hostname and parsed_client_uri.scheme.lower() == "https"
        else ""
    )
    required_scopes = _required_consent_scopes(scopes, resource)
    grouped: dict[tuple[bool, str], list[str]] = {}
    for scope in dict.fromkeys(scopes):
        if scope in {"instances:connect", "ssh:write"}:
            group = "Terminal and SSH access"
        elif scope in {"billing:topup", "billing:write"}:
            # Its own group, so a permission that spends money is never filed
            # under "Account and connection" (where `billing:topup` would land
            # by suffix) or among resource writes.
            group = "Payments"
        elif scope.endswith(":read"):
            group = "Read access"
        elif scope.endswith((":write", ":operate", ":approve")) or scope in {"api", "admin"}:
            group = "Manage resources"
        else:
            group = "Account and connection"
        grouped.setdefault((scope in required_scopes, group), []).append(scope)

    permission_groups = []
    for required in (True, False):
        for group in (
            "Account and connection",
            "Read access",
            "Manage resources",
            "Payments",
            "Terminal and SSH access",
        ):
            if (required, group) not in grouped:
                continue
            rows = []
            for scope in grouped[required, group]:
                required_input = (
                    f'<input type="hidden" name="scope:{esc(scope)}" value="1">' if required else ""
                )
                rows.append(
                    f'{required_input}<label class="permission{" permission-required" if required else ""}">'
                    f'<input type="checkbox" name="scope:{esc(scope)}" value="1" checked'
                    f'{" disabled" if required else ""}><span class="permission-copy">'
                    f"{esc(describe_scope(scope))}<code>{esc(scope)}</code></span></label>"
                )
            group_title = f'{group} · {"Required for MCP tools" if required else "Optional"}'
            permission_groups.append(
                f'<fieldset><legend>{esc(group_title)}</legend>{"".join(rows)}</fieldset>'
            )
    permission_html = "".join(permission_groups)
    if not permission_html:
        permission_html = '<p class="intro">This application only needs to sign you in.</p>'
    resource_line = f'<p class="resource">For <code>{esc(resource)}</code></p>' if resource else ""
    permission_hint = (
        "Required permissions keep MCP tools working. You can choose optional access below."
        if required_scopes
        else "Uncheck any permissions you do not want to allow."
    )
    if launch_plan:
        return _launch_approval_page(
            client=client,
            client_name=client_name,
            user=user,
            consent_key=consent_key,
            launch_plan=launch_plan,
            permission_html=permission_html,
            permission_hint=permission_hint,
            resource_line=resource_line,
        )
    return _oauth_page(
        title=f"Authorize {client.get('client_name') or client.get('client_id')}",
        wide=True,
        content=f"""<div class="eyebrow">Connect an application</div>
  <h1>Allow {client_name}<br>to access your account?</h1>
  <p class="intro">Choose the permissions you want to share with {client_name}.{client_link}</p>
  <div class="account">
    <span class="account-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="12" cy="8" r="3.5"/><path d="M5 20v-2a7 7 0 0 1 14 0v2"/></svg></span>
    <span><span class="account-label">Signed in as</span><span class="account-email">{esc(user.get('email'))}</span></span>
  </div>
  <form method="post" action="/oauth/authorize">
    <input type="hidden" name="consent_key" value="{esc(consent_key)}">
    <input type="hidden" name="ui" value="1">
    <input type="hidden" name="scope_selection" value="1">
    <div class="permission-heading"><h2>Requested permissions</h2></div>
    <p class="resource" style="margin:0 0 12px">{permission_hint}</p>
    <div class="permissions" tabindex="0" role="region" aria-label="Requested permissions">{permission_html}</div>
    {resource_line}
    <div class="actions">
      <button class="deny" type="submit" name="decision" value="deny">Cancel</button>
      <button class="approve" type="submit" name="decision" value="approve">Allow access</button>
    </div>
  </form>
  <p class="foot">You can revoke access in <a href="/dashboard/settings">Settings → AI Agents</a>.
  Actions that need your approval will still ask before they run.</p>""",
    )


def _launch_approval_page(
    *,
    client: dict,
    client_name: str,
    user: dict,
    consent_key: str,
    launch_plan: dict,
    permission_html: str,
    permission_hint: str,
    resource_line: str,
) -> str:
    """The sign-in window, reopened by a chat app to have one launch approved."""
    import html as _html

    def esc(value: object) -> str:
        return _html.escape(str(value or ""))

    expires = str(launch_plan.get("expires_at") or "")
    try:
        from datetime import datetime as _dt, timezone as _tz

        until = _dt.fromisoformat(expires).astimezone(_tz.utc).strftime("%H:%M UTC")
    except ValueError:
        until = ""
    until_line = f" This approval works until {esc(until)}." if until else ""
    stops = (
        " It stops itself at that limit."
        if (launch_plan.get("spend_cap") or {}).get("max_spend_micros")
        else ""
    )
    secret_field = ""
    start_label = "Approve and start"
    if launch_plan.get("passphrase_required"):
        from control_plane.launch.service import MAX_LAUNCH_PASSPHRASE

        start_label = "Unlock and start"
        secret_field = f"""<label for="launch-secret">Launch passphrase</label>
    <input id="launch-secret" type="password" name="launch_passphrase" autocomplete="off"
           required maxlength="{MAX_LAUNCH_PASSPHRASE}" aria-describedby="launch-secret-note"
           data-ph-no-capture>
    <p id="launch-secret-note">Enter your saved passphrase only here. Never send it in chat.</p>"""
    heading = "Unlock this launch" if secret_field else "Start this GPU"
    title = "Protected launch" if secret_field else "Approve a launch"
    guidance = (
        f"Unlocking submits this plan immediately, even if you close {client_name}."
        if secret_field
        else f"Nothing runs and nothing is charged unless you approve. You go back to {client_name} either way, and it carries on from what you choose."
    )
    return _oauth_page(
        title=title,
        wide=True,
        content=f"""<div class="eyebrow">{title}</div>
  <h1>{heading}<br>for {client_name}{"" if secret_field else "?"}</h1>
  <p class="intro" data-testid="launch-summary"><strong>{esc(launch_plan.get("summary"))}</strong>.{stops}</p>
  <p class="intro">{guidance}{until_line}</p>
  <div class="account">
    <span class="account-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="12" cy="8" r="3.5"/><path d="M5 20v-2a7 7 0 0 1 14 0v2"/></svg></span>
    <span><span class="account-label">Signed in as</span><span class="account-email">{esc(user.get('email'))}</span></span>
  </div>
  <form method="post" action="/oauth/authorize">
    <input type="hidden" name="consent_key" value="{esc(consent_key)}">
    <input type="hidden" name="ui" value="1">
    <input type="hidden" name="scope_selection" value="1">
    <details class="permission-details">
      <summary>{client_name}'s permissions, unchanged</summary>
      <p class="resource" style="margin:8px 0 12px">{permission_hint}</p>
      <div class="permissions" role="region" aria-label="Permissions">{permission_html}</div>
      {resource_line}
    </details>
    {secret_field}
    <div class="actions">
      <button class="approve" type="submit" name="decision" value="approve_plan">{start_label}</button>
      <button class="deny" type="submit" name="decision" value="decline_plan" formnovalidate>Don't start</button>
    </div>
  </form>
  <p class="foot">Plan <code>{esc(launch_plan.get("plan_id"))}</code></p>""",
    )


def _build_callback_url(redirect_uri: str, state: str, **params: str) -> str:
    """Append parameters to a client's callback URL, preserving any it already has."""
    sep = "&" if "?" in redirect_uri else "?"
    query = _urllib_parse.urlencode({**params, **({"state": state} if state else {})})
    return f"{redirect_uri}{sep}{query}"


def _redirect_with(redirect_uri: str, state: str, **params: str):
    """Append parameters to a client's callback, preserving any it already has."""
    return RedirectResponse(_build_callback_url(redirect_uri, state, **params), status_code=302)


_LAUNCH_OUTCOMES = {
    "submitted": ("Launch submitted", "Xcelsior received your launch. Returning you to {name}…"),
    "approved": ("Approved", "Returning you to {name}, which starts it now…"),
    "declined": ("Not started", "Nothing was started or charged. Returning you to {name}…"),
    "locked": (
        "Launch still locked",
        "Nothing started. Open the original plan on Xcelsior to try again. Never send the passphrase to {name}.",
    ),
    "unfunded": (
        "Insufficient funds",
        "Nothing started. Check your wallet and reopen this plan on Xcelsior.",
    ),
    "changed": (
        "Review a new plan",
        "The launch details changed. Nothing started. Returning you to {name}…",
    ),
    "failed": (
        "Check launch status",
        "Check this plan in Xcelsior before trying again. Returning you to {name}…",
    ),
}


def _oauth_decision_page(
    *,
    approved: bool,
    client: dict,
    callback_url: str,
    is_loopback: bool,
    launch_outcome: str | None = None,
) -> str:
    """Return to the registered callback in the top-level browser context."""
    import html as _html
    import json as _json

    raw_name = str(client.get("client_name") or "").strip()
    client_name = _html.escape(
        "your application"
        if not raw_name or raw_name.casefold() == "your application"
        else raw_name
    )
    heading = "Authentication complete" if approved else "Authorization cancelled"
    returning = f"Returning you to {client_name}…"
    if launch_outcome in _LAUNCH_OUTCOMES:
        heading, returning = _LAUNCH_OUTCOMES[launch_outcome]
        returning = returning.format(name=client_name)
    # The callback was validated against the client's registered redirect URIs.
    # Escape '<' as well as JSON syntax so an unexpected metadata value cannot
    # close the inline script element while preserving the exact callback URL.
    callback_json = _json.dumps(callback_url).replace("<", "\\u003c")
    # A desktop app or CLI receives the code on a port it opened for this
    # sign-in. If it gave up waiting (some close it after a minute), the
    # browser shows "can't be reached" and our page is gone, so say so first.
    loopback_hint = (
        f'<p class="foot">If your browser then says the page can’t be reached, {client_name} '
        "stopped waiting for this sign-in. Start the connection again from the app.</p>"
        if approved and is_loopback
        else ""
    )
    return _oauth_page(
        title=heading,
        content=f"""<section class="result">
  <h1>{heading}</h1>
  <p class="returning" role="status">{returning}</p>
  <div class="handoff" aria-hidden="true"></div>
  {_OAUTH_CLOSE_NOTICE}
  {loopback_hint}
  <noscript><p class="foot"><a href="{_html.escape(callback_url, quote=True)}">Continue to {client_name}</a></p></noscript>
</section>""",
        script=_oauth_close_script(callback_json),
    )


def _prepare_authorization(request: Request, params) -> tuple[dict, dict, list[str], str]:
    """Validate an authorization request. Returns (user, client, scopes, resource).

    Raises `_AuthorizeRejection` carrying a rendered response for anything the
    user needs to see, so GET and POST share one validation path — two copies of
    this would be two places for the redirect or resource rules to drift.
    """
    response_type = str(params.get("response_type", "")).strip()
    client_id = str(params.get("client_id", "")).strip()
    redirect_uri = str(params.get("redirect_uri", "")).strip()
    code_challenge = str(params.get("code_challenge", "")).strip()
    if response_type != "code":
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                400,
                "Unsupported request",
                "This authorization link is malformed (response_type=code is required). "
                "Please start the connection again from your app.",
            )
        )
    if not client_id or not redirect_uri or not code_challenge:
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                400,
                "Incomplete request",
                "This authorization link is missing required parameters. "
                "Please start the connection again from your app.",
            )
        )

    try:
        client = get_client(client_id)
    except OAuthGrantError as exc:
        # A CIMD client id that resolves to a missing, malformed, or
        # self-inconsistent document lands here. Say which, rather than
        # "unknown client" — the difference is what a connector author needs.
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                400,
                "Untrusted application",
                exc.description,
            )
        ) from exc
    if not client:
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                400,
                "Unknown application",
                "We couldn't find an Xcelsior app matching that client ID. It may have been "
                "deleted, or the link is out of date. Create a new client in Settings → AI Agents.",
            )
        )
    if "authorization_code" not in list(client.get("grant_types") or []):
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                403,
                "Not permitted",
                "This application isn't allowed to sign you in interactively. "
                "Check its grant types in Settings → AI Agents.",
            )
        )
    try:
        _validate_oauth_client_redirect(client, redirect_uri)
    except OAuthGrantError:
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                400,
                "Redirect not allowed",
                "The redirect URL in this request isn't registered for this application. "
                "Update the client's allowed redirect URIs in Settings → AI Agents.",
            )
        ) from None

    raw_resource = str(params.get("resource", "")).strip()
    resource = canonical_mcp_resource(raw_resource) if raw_resource else None
    if raw_resource and resource is None:
        raise _AuthorizeRejection(
            _oauth_browser_error(
                request,
                400,
                "Unsupported resource",
                "This authorization request targets an unsupported protected resource.",
            )
        )
    # A client pinned to one protected resource gets that resource by default,
    # so a connector that omits the indicator still receives an MCP-bound token
    # instead of a general API token.
    pinned = str(client.get("resource_audience") or "").strip()
    if pinned and not resource:
        resource = pinned

    from oauth_service import client_scope_ceiling, is_connector_client

    allowed_scopes = list(client.get("scopes") or [])
    ceiling = client_scope_ceiling(client)
    requested = str(params.get("scope", "")).strip().split()
    if requested:
        invalid = [scope for scope in requested if ceiling and scope not in ceiling]
        if invalid and is_connector_client(client):
            # RFC 6749 §3.3 lets the server grant less than was asked; the
            # token response's `scope` says what was granted. A connector asks
            # for what discovery advertised (VS Code requests the
            # whole `scopes_supported`), and failing the sign-in over a scope it
            # can never hold left it with no way to connect at all.
            requested = [scope for scope in requested if scope not in invalid]
            invalid = []
        if invalid:
            raise _AuthorizeRejection(
                _oauth_browser_error(
                    request,
                    400,
                    "Unsupported permissions",
                    "This application asked for permissions it is not registered for: "
                    + ", ".join(sorted(set(invalid))),
                )
            )
        scopes = requested or allowed_scopes
    else:
        scopes = allowed_scopes
    # Signed-in last: a request for an unknown client, a bad redirect or a
    # foreign resource is refused before anyone is sent through login for it
    # (GX0 "an unresolvable metadata-document client id is rejected").
    user = _get_current_user(request)
    if not user:
        wants_html = "text/html" in request.headers.get("accept", "").lower()
        if wants_html or not request.headers.get("authorization"):
            redirect_target = _urllib_parse.quote(
                str(request.url.path) + (f"?{request.url.query}" if request.url.query else "")
            )
            raise _AuthorizeRejection(
                RedirectResponse(f"/login?redirect={redirect_target}", status_code=302)
            )
        raise HTTPException(401, "Not authenticated")
    auth_type = str(user.get("auth_type", ""))
    if auth_type == "client_credentials":
        raise HTTPException(403, "Interactive user authentication required")
    if auth_type == "api_key":
        raise HTTPException(403, "Interactive session authentication required")

    return user, client, sorted(set(scopes)), resource or ""


class _AuthorizeRejection(Exception):
    """Carries an already-rendered response out of shared authorize validation."""

    def __init__(self, response):
        super().__init__("authorization rejected")
        self.response = response


def _issue_code_and_redirect(
    *,
    request: Request,
    user: dict,
    client: dict,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    code_challenge_method: str,
    scopes: list[str],
    resource: str,
    render_ui: bool = False,
    launch_outcome: str | None = None,
):
    from db import ConsentStore, OAuthStore
    from fastapi.responses import HTMLResponse
    from oauth_registration import registration_expiry
    from oauth_service import is_loopback_redirect

    try:
        code = issue_authorization_code(
            client=client,
            user=user,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            scopes=scopes,
            audience=resource or OAUTH_AUDIENCE,
        )
    except OAuthGrantError as exc:
        raise HTTPException(exc.status_code, exc.description) from exc

    if not client.get("is_first_party"):
        user_id = str(user.get("user_id") or user.get("email") or "")
        try:
            ConsentStore.touch(user_id, str(client["client_id"]), resource)
        except Exception as exc:  # pragma: no cover - bookkeeping, never fatal
            log.warning("consent touch failed (non-fatal): %s", exc)
    if str(client.get("registration_source") or "") == "dcr":
        # A registration in active use must not expire out from under a working
        # connector, so every completed authorization renews its window.
        try:
            OAuthStore.touch_registration(str(client["client_id"]), registration_expiry())
        except Exception as exc:  # pragma: no cover - bookkeeping, never fatal
            log.warning("registration renewal failed (non-fatal): %s", exc)
    # Show the branded result, then hand the real callback over as a top-level
    # navigation. Chrome's Local Network Access prompt gates fetches and iframes
    # aimed at localhost, not top-level navigations, so loopback listeners
    # (VS Code, Claude Code) still get their code without a permission prompt.
    # Never deliver it through an iframe: that prompt can strand the client.
    if render_ui:
        callback_url = _build_callback_url(redirect_uri, state, code=code)
        return HTMLResponse(
            content=_oauth_decision_page(
                approved=True,
                client=client,
                callback_url=callback_url,
                is_loopback=is_loopback_redirect(redirect_uri),
                launch_outcome=launch_outcome,
            )
        )
    return _redirect_with(redirect_uri, state, code=code)


@router.get("/oauth/authorize", tags=["Auth"])
def oauth_authorize(request: Request):
    from fastapi.responses import HTMLResponse
    from oauth_service import consent_covers, is_connector_client, stash_consent_request

    params = request.query_params
    try:
        user, client, scopes, resource = _prepare_authorization(request, params)
    except _AuthorizeRejection as rejection:
        return rejection.response

    redirect_uri = str(params.get("redirect_uri", "")).strip()
    state = str(params.get("state", "")).strip()
    code_challenge = str(params.get("code_challenge", "")).strip()
    code_challenge_method = str(params.get("code_challenge_method", "S256")).strip()
    user_id = str(user.get("user_id") or user.get("email") or "")
    prompt_tokens = set(str(params.get("prompt", "")).lower().split())
    from routes.action_plans import launch_plan_awaiting_person

    # A chat app that reopened its sign-in to have a launch approved.
    launch_plan = launch_plan_awaiting_person(request, str(client["client_id"]))

    # A new connector authorization is an explicit opportunity to review its
    # permissions, even when this account approved the same scopes before.
    # Browser sign-in and token refresh still reuse their existing sessions;
    # neither is a reason to skip this new browser consent decision.
    # First-party and manually provisioned clients keep their existing policy.
    already_consented = (
        launch_plan is None
        and "consent" not in prompt_tokens
        and (
            bool(client.get("is_first_party"))
            or (
                not is_connector_client(client)
                and consent_covers(user_id, str(client["client_id"]), resource, scopes)
            )
        )
    )
    if already_consented:
        return _issue_code_and_redirect(
            request=request,
            user=user,
            client=client,
            redirect_uri=redirect_uri,
            state=state,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            scopes=scopes,
            resource=resource,
        )

    consent_key = stash_consent_request(
        {
            "user_id": user_id,
            "email": str(user.get("email") or ""),
            "client_id": str(client["client_id"]),
            "redirect_uri": redirect_uri,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": code_challenge_method,
            "scopes": scopes,
            "resource": resource,
            "launch_plan_id": str(launch_plan["plan_id"]) if launch_plan else "",
            # Only the server's single-use consent record chooses the plan.
            "launch_revision": launch_plan.get("launch_revision") if launch_plan else None,
            "launch_version": launch_plan.get("version") if launch_plan else None,
        }
    )
    return HTMLResponse(
        content=_oauth_consent_page(
            client=client,
            user=user,
            scopes=scopes,
            resource=resource,
            consent_key=consent_key,
            launch_plan=launch_plan,
        )
    )


@router.post("/oauth/authorize", tags=["Auth"])
async def oauth_authorize_decision(request: Request):
    """Record the user's decision on a staged authorization request."""
    from fastapi.responses import HTMLResponse
    from oauth_service import is_loopback_redirect, take_consent_request
    from oauth_registration import classify_surface, new_grant_id
    from db import ConsentStore

    body = await _parse_request_body(request)
    staged = take_consent_request(str(body.get("consent_key", "")).strip())
    if not staged:
        return _oauth_browser_error(
            request,
            400,
            "Request expired",
            "This approval screen is no longer valid. Start the connection again from your app.",
        )

    user = _get_current_user(request)
    user_id = str((user or {}).get("user_id") or (user or {}).get("email") or "")
    # The staged request belongs to one signed-in identity. A different session
    # submitting it would be consenting on someone else's behalf.
    if not user or user_id != str(staged.get("user_id") or ""):
        return _oauth_browser_error(
            request,
            403,
            "Sign-in changed",
            "The signed-in account changed while this approval was open. "
            "Start the connection again from your app.",
        )

    redirect_uri = str(staged.get("redirect_uri") or "")
    state = str(staged.get("state") or "")
    if not redirect_uri:  # pragma: no cover - staged requests always carry one
        return _oauth_browser_error(
            request,
            400,
            "Incomplete request",
            "This approval is missing its callback URL. Start the connection again from your app.",
        )
    wants_ui = (
        str(body.get("ui", "")).strip() == "1"
        or request.headers.get("sec-fetch-mode", "").lower() == "navigate"
    )
    decision = str(body.get("decision", "")).strip().lower()
    launch_plan_id = str(staged.get("launch_plan_id") or "")
    # The launch is decided here; the connection itself stays as it was, so
    # the app gets back to the chat whichever way the person chose.
    launch_approved: bool | None = None
    if launch_plan_id and decision in ("approve_plan", "decline_plan"):
        launch_approved = decision == "approve_plan"
        decision = "approve"
    if decision != "approve":
        if wants_ui:
            denied_client = get_client(str(staged.get("client_id") or "")) or {
                "client_name": staged.get("client_id") or "Application"
            }
            callback_url = _build_callback_url(
                redirect_uri,
                state,
                error="access_denied",
                error_description="The user declined the authorization request.",
            )
            return HTMLResponse(
                content=_oauth_decision_page(
                    approved=False,
                    client=denied_client,
                    callback_url=callback_url,
                    is_loopback=is_loopback_redirect(redirect_uri),
                )
            )
        return _redirect_with(
            redirect_uri,
            state,
            error="access_denied",
            error_description="The user declined the authorization request.",
        )

    client = get_client(str(staged.get("client_id") or ""))
    if not client:
        return _oauth_browser_error(
            request,
            400,
            "Unknown application",
            "That application is no longer registered. Start the connection again from your app.",
        )
    scopes = [str(scope) for scope in (staged.get("scopes") or [])]
    if str(body.get("scope_selection", "")).strip() == "1":
        selected = {key[len("scope:") :] for key in body if key.startswith("scope:")}
        if not selected.issubset(set(scopes)):
            return _oauth_browser_error(
                request,
                400,
                "Invalid permissions",
                "The selected permissions were not requested by this application. "
                "Start the connection again from your app.",
            )
        missing_required = (
            _required_consent_scopes(scopes, str(staged.get("resource") or "")) - selected
        )
        if missing_required:
            return _oauth_browser_error(
                request,
                400,
                "Required permissions missing",
                "These permissions are needed for the requested MCP tools: "
                + ", ".join(sorted(missing_required))
                + ". Start the connection again from your app.",
            )
        if not selected:
            return _oauth_browser_error(
                request,
                400,
                "No permissions selected",
                "Choose at least one permission, or cancel the connection. "
                "Start the connection again from your app.",
            )
        scopes = [scope for scope in scopes if scope in selected]
    resource = str(staged.get("resource") or "")
    ConsentStore.record(
        grant_id=new_grant_id(),
        tenant_id=str(user.get("team_id") or user.get("customer_id") or user_id),
        user_id=user_id,
        client_id=str(client["client_id"]),
        scopes=scopes,
        resource=resource,
        # Attributable now, not later: the same connector client serves every
        # surface, so the callback host is the only thing that says which
        # directory produced this activation (X7.34).
        surface=classify_surface(redirect_uri, str(client["client_id"])),
    )
    from routes._deps import append_user_audit_event

    append_user_audit_event(
        "user.oauth.consent_granted",
        "oauth_client",
        str(client["client_id"]),
        user,
        data={
            "scopes": scopes,
            "resource": resource,
            "surface": classify_surface(redirect_uri, str(client["client_id"])),
        },
    )
    launch_outcome = None
    if launch_approved is not None:
        from routes.action_plans import decide_launch_plan_in_person

        # Verification and submission are synchronous. Keep the sign-in
        # event loop responsive while the server completes this launch.
        decided = await asyncio.to_thread(
            decide_launch_plan_in_person,
            request,
            launch_plan_id,
            str(client["client_id"]),
            approved=launch_approved,
            launch_revision=str(staged.get("launch_revision") or ""),
            launch_version=staged.get("launch_version"),
            launch_passphrase=str(body.pop("launch_passphrase", "")) if launch_approved else "",
        )
        launch_outcome = (
            ("approved" if launch_approved else "declined") if decided["ok"] else "failed"
        )
        if decided.get("status") in ("executing", "succeeded"):
            launch_outcome = "submitted"
        if str(decided.get("code") or "").startswith("launch_passphrase_"):
            launch_outcome = "locked"
        elif decided.get("code") == "insufficient_funds":
            launch_outcome = "unfunded"
        elif decided.get("code") in ("quote_changed", "image_changed", "launch_changed"):
            launch_outcome = "changed"
        append_user_audit_event(
            "user.launch_plan.decided_in_sign_in",
            "action_plan",
            launch_plan_id,
            user,
            data={"approved": launch_approved and decided["ok"], "outcome": decided},
        )
    return _issue_code_and_redirect(
        request=request,
        user=user,
        client=client,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=str(staged.get("code_challenge") or ""),
        code_challenge_method=str(staged.get("code_challenge_method") or "S256"),
        scopes=scopes,
        resource=resource,
        render_ui=wants_ui,
        launch_outcome=launch_outcome,
    )


@router.post("/oauth/revoke", tags=["Auth"], include_in_schema=False)
async def oauth_revoke(request: Request):
    """RFC 7009. Revokes one presented token and always answers success.

    A client-credentials JWT is recorded by its `jti` until its own expiry.
    An opaque access token is removed from the auth cache. Callers who do not
    hold the token cannot revoke it here.
    """
    body = await _parse_request_body(request)
    token = str((body or {}).get("token") or "").strip()
    if token.count(".") == 2:
        revoke_client_credentials_jwt(token)
    elif token:
        from oauth_service import resolve_opaque_access_token

        if resolve_opaque_access_token(token):
            revoke_access_token(token)
        else:
            # A refresh token is not an access-token cache entry. Revoking it
            # ends that session. An unknown token still answers success.
            revoke_refresh_session(token)
    return JSONResponse({"ok": True})


@router.post("/oauth/token", tags=["Auth"])
async def oauth_token(request: Request):
    # `_parse_request_body` accepts both `application/x-www-form-urlencoded`
    # (what RFC 6749 §4.1.3 mandates and what every connector client sends) and
    # JSON. A JSON-only token endpoint is a documented silent-failure cause for
    # connector onboarding; `test_token_endpoint_accepts_form_encoding` pins it.
    body = await _parse_request_body(request)
    return await _oauth_token_grant_response(request, body)


@router.post("/oauth/register", tags=["Auth"], status_code=201)
async def oauth_dynamic_client_registration(request: Request):
    """RFC 7591 dynamic client registration — the compatibility path.

    Open (no initial access token) because Microsoft Copilot Studio and several
    other clients discover this endpoint from authorization-server metadata and
    register unattended. Every gate that makes that safe lives in
    `oauth_registration.register_dynamic_client`: allowlisted redirect hosts,
    MCP-audience-only clients, read-biased default scopes, no operator scopes,
    per-IP and global rate limits, and expiry for registrations never used.
    """
    from oauth_registration import register_dynamic_client

    body = await _parse_request_body(request)
    try:
        registration = register_dynamic_client(
            body, client_ip=_deps_get_real_client_ip(request) or ""
        )
    except OAuthGrantError as exc:
        return _oauth_error_response(exc)
    log.info(
        "oauth dcr registration client_id=%s redirects=%s",
        registration["client_id"],
        len(registration["redirect_uris"]),
    )
    return JSONResponse(content=registration, status_code=201)


@router.post("/oauth/device/authorize", tags=["Auth"])
async def oauth_device_authorize(request: Request):
    body = await _parse_request_body(request)
    try:
        client_id, client_secret = _extract_client_credentials(request, body)
        client = authenticate_client(client_id, client_secret)
        grant_types = list(client.get("grant_types") or [])
        if "urn:ietf:params:oauth:grant-type:device_code" not in grant_types:
            raise OAuthGrantError("unauthorized_client", "Client is not allowed to use device_code")
        data = issue_device_authorization(
            client=client,
            scopes=str(body.get("scope", "")).strip().split(),
            base_url=str(request.base_url).rstrip("/"),
            audience=_validated_resource_indicator(body),
        )
    except OAuthGrantError as exc:
        return _oauth_error_response(exc)
    return JSONResponse(content=data)


@router.post("/api/auth/device", tags=["Auth"], deprecated=True)
async def oauth_device_authorize_compat(request: Request):
    body = await _parse_request_body(request)
    try:
        client_id, client_secret = _extract_client_credentials(request, body)
        client = authenticate_client(client_id, client_secret)
        data = issue_device_authorization(
            client=client,
            scopes=str(body.get("scope", "")).strip().split(),
            base_url=str(request.base_url).rstrip("/"),
            audience=_validated_resource_indicator(body),
        )
    except OAuthGrantError as exc:
        return _oauth_error_response(exc, deprecated_surface="/api/auth/device")
    resp = JSONResponse(content=data)
    for key, value in build_deprecation_headers("/api/auth/device").items():
        resp.headers[key] = value
    return resp


@router.post("/api/auth/token", tags=["Auth"], deprecated=True)
async def oauth_token_compat(request: Request):
    body = await _parse_request_body(request)
    return await _oauth_token_grant_response(request, body, deprecated_surface="/api/auth/token")


#: The shape issue_device_authorization gives user codes: XXXX-XXXX, hex.
_DEVICE_USER_CODE = re.compile(r"[0-9A-F]{4}-[0-9A-F]{4}")


@router.get("/api/auth/verify", tags=["Auth"], deprecated=True)
def oauth_verify_page(request: Request, user_code: str = ""):
    """Send browsers to the website's device sign-in page.

    This was the page itself: one line telling people to submit the code with
    `POST /api/auth/verify`. Wizards up to 0.1.5 still open this URL, so it
    redirects, carrying the code along when it looks like one.
    """
    code = user_code.strip().upper()
    target = device_verification_url(
        str(request.base_url), code if _DEVICE_USER_CODE.fullmatch(code) else None
    )
    return RedirectResponse(target, status_code=302)


@router.post("/api/auth/verify", tags=["Auth"], deprecated=True)
def oauth_verify_device(body: DeviceVerificationRequest, request: Request):
    user = _require_user_grant(request)
    try:
        result = approve_device_code(user=user, user_code=body.user_code.strip().upper())
    except OAuthGrantError as exc:
        return _oauth_error_response(exc, deprecated_surface="/api/auth/verify")
    resp = JSONResponse(content={"message": "Device authorized", **result})
    for key, value in build_deprecation_headers("/api/auth/verify").items():
        resp.headers[key] = value
    return resp


def _safe_oauth_client_payload(client: dict) -> dict:
    team_id = str(client.get("team_id") or "").strip() or None
    return {
        "client_id": client["client_id"],
        "client_name": client["client_name"],
        "client_type": client["client_type"],
        "redirect_uris": list(client.get("redirect_uris") or []),
        "grant_types": list(client.get("grant_types") or []),
        "scopes": list(client.get("scopes") or []),
        "is_first_party": bool(client.get("is_first_party")),
        "created_by_email": client.get("created_by_email"),
        "status": client.get("status", "active"),
        "workspace_customer_id": client.get("workspace_customer_id"),
        "team_id": team_id,
        "workspace_label": "team" if team_id else "personal",
        "created_at": client.get("created_at"),
        "updated_at": client.get("updated_at"),
        "last_used": client.get("last_used"),
        "client_secret_preview": client.get("client_secret_preview"),
    }


# ── Operator-scope refusal (stopgap) ──────────────────────────────────
#
# Scopes reached the `oauth_clients.scopes` column with no check that the
# caller was entitled to delegate them. A machine principal is authorized on
# its scope alone (`control_plane_v1._require_host_operator`), so any principal
# able to write this column could obtain platform-operator authority.
#
# This is deliberately blunt: a literal list and a refusal, applied at the two
# routes that write the column. It depends on nothing outside this module so it
# can ship on its own.
#
# The durable fix puts the check on the three `OAuthStore` methods that persist
# the column, so every caller inherits it instead of each route remembering —
# there are five paths to those three methods, and one of them bypasses the
# service-layer funnel entirely. See #16. **Delete this block when that lands;
# do not build on it.**
_OPERATOR_SCOPES_STOPGAP = frozenset(
    {
        "control_plane:operate",
        "control_plane:read",
        "hosts:evict",
        "hosts:fleet",
        "hosts:operate",
        "transparency:read",
        "transparency:write",
    }
)


def _refuse_undelegatable_scopes(scopes: list[str] | None, user: dict) -> None:
    """Refuse operator scopes to a principal that is not a platform admin.

    `scopes is None` means the request did not mention scopes — a PATCH that
    only renames a client, say — and leaves the stored value untouched.
    """
    if scopes is None or _is_platform_admin(user):
        return
    refused = sorted(set(scopes) & _OPERATOR_SCOPES_STOPGAP)
    if refused:
        raise HTTPException(
            403,
            "These scopes may only be granted by a platform administrator: " + ", ".join(refused),
        )


@router.post("/api/oauth/clients", tags=["Auth"])
def api_create_oauth_client(body: OAuthClientCreateRequest, request: Request):
    user = _require_person_present(request)
    _require_team_instance_write(user)
    if body.client_type not in {"public", "confidential"}:
        raise HTTPException(400, "client_type must be public or confidential")
    if body.is_first_party and not _is_platform_admin(user):
        raise HTTPException(403, "Only admins can create first-party OAuth clients")
    _refuse_undelegatable_scopes(list(body.scopes), user)
    workspace_customer_id = _oauth_workspace_customer_id(user)
    team_id = _oauth_workspace_team_id(user)
    client = create_oauth_client(
        actor=user,
        client_name=body.client_name.strip(),
        redirect_uris=list(body.redirect_uris),
        grant_types=list(body.grant_types),
        scopes=list(body.scopes),
        created_by_email=user["email"],
        client_type=body.client_type,
        is_first_party=body.is_first_party,
        workspace_customer_id=workspace_customer_id,
        team_id=team_id,
    )
    from routes._deps import append_user_audit_event

    append_user_audit_event(
        "user.oauth.client_created",
        "oauth_client",
        client["client_id"],
        user,
        data={"client_name": client.get("client_name")},
    )
    payload: dict = {"ok": True, "client": client}
    if client.get("client_secret"):
        payload["client_secret"] = client["client_secret"]
    return payload


@router.get("/api/oauth/clients", tags=["Auth"])
def api_list_oauth_clients(request: Request):
    user = _require_user_grant(request)
    from db import OAuthStore

    if _is_platform_admin(user):
        clients = OAuthStore.list_clients(None)
    else:
        clients = OAuthStore.list_clients(
            user["email"],
            workspace_customer_id=_oauth_workspace_customer_id(user),
            personal_customer_id=_canonical_owner_id(user),
        )
        clients = [c for c in clients if _user_can_access_oauth_client(user, c)]
    # System-managed clients (e.g. the /dashboard/mcp quick-connect client) are
    # provisioned automatically and shouldn't clutter the user's manual client list.
    clients = [c for c in clients if not c.get("is_system_managed")]
    safe_clients = [_safe_oauth_client_payload(client) for client in clients]
    return {
        "ok": True,
        "clients": safe_clients,
        "workspace_customer_id": _oauth_workspace_customer_id(user),
        "team_id": _oauth_workspace_team_id(user),
    }


@router.get("/api/mcp/quick-connect", tags=["Auth"])
def api_mcp_quick_connect(
    request: Request, regenerate: bool = False, surface: Literal["mcp", "cli"] = "mcp"
):
    """Return a dedicated MCP or CLI API key, in full on every visit.

    Each surface has its own client, audience and independently revocable key.
    These keys are kept encrypted so the page can show them again: showing a
    masked prefix after the first visit pushed people to regenerate, which
    revokes the key their agent is already using. Keys minted before that
    (no ciphertext) stay masked until regenerated once.
    """
    user = _require_person_present(request)
    from oauth_service import (
        MCP_QUICK_CONNECT_SCOPES,
        get_or_create_mcp_quick_connect_client,
        mcp_approved_extras,
        mcp_permission_preset_of,
        mcp_read_only_scopes,
    )

    from db import auth_transaction

    # Serialize creation/rotation for this identity and surface across workers.
    # Client replacement, old-key revocation and minting commit together.
    lock_key = (
        f"quick-connect:{user['email']}:{_oauth_workspace_team_id(user) or 'personal'}:{surface}"
    )
    with auth_transaction(lock_key):
        client = get_or_create_mcp_quick_connect_client(
            created_by_email=user["email"],
            workspace_customer_id=_oauth_workspace_customer_id(user),
            team_id=_oauth_workspace_team_id(user),
            regenerate=regenerate,
            surface=surface,
        )
        from db import AgentKeyStore
        from oauth_service import (
            MCP_RESOURCE_AUDIENCE,
            OAUTH_AUDIENCE,
            issue_agent_api_key,
            reveal_agent_api_key,
        )

        scopes = list(client.get("scopes") or MCP_QUICK_CONNECT_SCOPES)
        user_id = str(user.get("user_id") or user.get("email") or "")
        client_id = client["client_id"]

        replaced_client_id = client.get("replaced_client_id")
        if replaced_client_id:
            AgentKeyStore.revoke_all_for_client(user_id, replaced_client_id)

        live = [k for k in AgentKeyStore.list_for_user(user_id) if k["client_id"] == client_id]
        existing = live[0] if live else None

        # A copied key may not have been used yet. Reads never invalidate it;
        # only an explicit regeneration replaces an existing credential.
        mint = existing is None or regenerate
        bundle = None
        if mint:
            bundle = issue_agent_api_key(
                user=user,
                client_id=client_id,
                scopes=scopes,
                audience=MCP_RESOURCE_AUDIENCE if surface == "mcp" else OAUTH_AUDIENCE,
                name="MCP Quick Connect" if surface == "mcp" else "CLI Skill",
                replace_existing=True,
                retrievable=True,
            )

    # `XCELSIOR_BASE_URL` is the plumbed name for this. `XCELSIOR_PUBLIC_URL`
    # was read here and **mapped in no compose file**, so the container never
    # received it and the literal fallback always won. On production that is
    # invisible, because the fallback *is* production — which is exactly why it
    # would have surfaced on staging first, handing a staging user a Quick
    # Connect config pointing at prod. `.env.staging` already sets
    # `XCELSIOR_BASE_URL`, so reading it fixes staging with a value that is
    # already there.
    #
    # `XCELSIOR_PUBLIC_URL` still wins when explicitly set, so any deployment
    # that has been setting it keeps working; it is no longer the *only* name
    # that works.
    mcp_base = (
        os.environ.get("XCELSIOR_PUBLIC_URL")
        or os.environ.get("XCELSIOR_BASE_URL")
        or "https://xcelsior.ca"
    ).rstrip("/")
    return {
        "ok": True,
        "client_id": client_id,
        # The canonical connector URL, not `${api}/mcp`: an agent key is bound
        # to the MCP resource, so a config pointing anywhere else authenticates
        # against a resource the token was never issued for.
        # Absent only for a key minted before keys were kept encrypted: the
        # UI then shows the masked prefix instead of a token it cannot produce.
        "access_token": (
            bundle["access_token"]
            if bundle
            else (reveal_agent_api_key(existing) if existing else None)
        ),
        "key_id": bundle["key_id"] if bundle else (existing["key_id"] if existing else None),
        "key_prefix": (
            bundle["key_prefix"] if bundle else (existing["key_prefix"] if existing else None)
        ),
        # A freshly minted key has never authenticated anything, so it is never
        # "in use" — that only becomes true once the agent actually calls.
        # NULL last_used_at means never used (companion §4.4.5 timestamps), so
        # "in use" is simply whether it has ever authenticated a request.
        "in_use": bool(not bundle and existing and existing["last_used_at"] is not None),
        "last_used_at": (
            None
            if bundle or not existing or existing["last_used_at"] is None
            else existing["last_used_at"].isoformat()
        ),
        # These keys do not expire; they are revoked. Reporting an expiry would
        # make clients schedule a refresh that has nothing to refresh.
        "expires_in": None,
        "scopes": scopes,
        # What the permission picker needs: the choice in force, and what Read
        # and Write stand for, so the dashboard never keeps its own copy.
        "permission_preset": mcp_permission_preset_of(client),
        "permission_presets": {
            "read": mcp_read_only_scopes(),
            "write": list(MCP_QUICK_CONNECT_SCOPES),
        },
        # Held, but offered by no tab: each was granted on the approval page.
        "approved_extras": mcp_approved_extras(scopes),
        "mcp_url": MCP_RESOURCE_AUDIENCE,
        "api_url": mcp_base,
    }


class McpPermissionsUpdate(BaseModel):
    surface: Literal["mcp", "cli"] = "mcp"
    preset: Literal["read", "write", "custom"]
    #: Read only for `custom`; Read and Write are derived on the server.
    scopes: list[str] = Field(default_factory=list, max_length=64)


@router.put("/api/mcp/quick-connect/permissions", tags=["Auth"])
def api_mcp_quick_connect_permissions(body: McpPermissionsUpdate, request: Request):
    """Choose what a Quick Connect key may do: Read, Write, or a Custom subset.

    Applied to the existing key in place. The key does not change, so an agent
    already configured with it keeps working and simply holds the new
    permissions from its next call. Regenerating was the only alternative, and
    it would have made narrowing a key cost the user their working setup.

    Interactive sessions only: a key cannot widen itself.
    """
    user = _require_person_present(request)
    from db import AgentKeyStore, OAuthStore, auth_transaction
    from oauth_delegation import SYSTEM_PRINCIPAL
    from oauth_service import (
        MCP_QUICK_CONNECT_SCOPES,
        get_or_create_mcp_quick_connect_client,
        mcp_approved_extras,
        mcp_permission_scopes,
        mcp_read_only_scopes,
    )

    surface = body.surface
    lock_key = (
        f"quick-connect:{user['email']}:{_oauth_workspace_team_id(user) or 'personal'}:{surface}"
    )
    with auth_transaction(lock_key):
        client = get_or_create_mcp_quick_connect_client(
            created_by_email=user["email"],
            workspace_customer_id=_oauth_workspace_customer_id(user),
            team_id=_oauth_workspace_team_id(user),
            surface=surface,
        )
        client_id = client["client_id"]
        # An approved extra (top-up) may be kept or dropped by a Custom
        # selection. It can only be *added* on the approval page.
        try:
            scopes = mcp_permission_scopes(
                body.preset,
                body.scopes,
                held_extras=mcp_approved_extras(client.get("scopes") or []),
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        OAuthStore.update_client(
            client_id,
            {"scopes": scopes, "permission_preset": body.preset},
            actor=SYSTEM_PRINCIPAL,
        )
        user_id = str(user.get("user_id") or user.get("email") or "")
        updated = AgentKeyStore.set_scopes_for_client(user_id, client_id, " ".join(scopes))

    from routes._deps import append_user_audit_event

    append_user_audit_event(
        "mcp.permissions.changed",
        "oauth_client",
        client_id,
        user,
        data={"surface": surface, "preset": body.preset, "scopes": scopes},
    )
    return {
        "ok": True,
        "client_id": client_id,
        "permission_preset": body.preset,
        "scopes": scopes,
        "permission_presets": {
            "read": mcp_read_only_scopes(),
            "write": list(MCP_QUICK_CONNECT_SCOPES),
        },
        "approved_extras": mcp_approved_extras(scopes),
        "keys_updated": updated,
    }


# ── Permission requests: an agent asks, a person answers ──────────────────
#
# The agent's side is three calls with its key: read what it holds, ask for
# more, and read again. The person's side is two calls from a signed-in
# dashboard session: see the request, and answer it. Nothing on the agent's
# side changes a permission.


def _mcp_approve_url(code: str) -> str:
    # _public_base_url is defined further down, beside the deletion flow.
    return f"{_public_base_url()}/dashboard/mcp/approve?code={code}"


#: No 0/O or 1/I/L: the code is read off one screen and may be typed on another.
_PERMISSION_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


def _new_permission_code() -> str:
    raw = "".join(secrets.choice(_PERMISSION_CODE_ALPHABET) for _ in range(10))
    return f"{raw[:5]}-{raw[5:]}"


def _quick_connect_surface(client: dict | None) -> str | None:
    """`mcp` or `cli` for a Quick Connect client, None for anything else."""
    from oauth_service import CLI_SKILL_CONNECT_CLIENT_NAME, MCP_QUICK_CONNECT_CLIENT_NAME

    if not client or not client.get("is_system_managed"):
        return None
    name = str(client.get("client_name") or "").split(":", 1)[0]
    if name == MCP_QUICK_CONNECT_CLIENT_NAME:
        return "mcp"
    if name == CLI_SKILL_CONNECT_CLIENT_NAME:
        return "cli"
    return None


def _describe_scopes(scopes: list[str]) -> list[dict]:
    from oauth_service import MCP_APPROVAL_ONLY_SCOPES, describe_scope

    return [
        {
            "scope": scope,
            "description": describe_scope(scope),
            "spends_money": scope in MCP_APPROVAL_ONLY_SCOPES,
        }
        for scope in scopes
    ]


def _permission_request_status(row: dict) -> str:
    if row["status"] == "pending" and row.get("is_expired"):
        return "expired"
    return str(row["status"])


def _permission_request_payload(row: dict, *, key_prefix: str | None = None) -> dict:
    return {
        "code": row["code"],
        "status": _permission_request_status(row),
        "surface": row["surface"],
        "key_prefix": key_prefix,
        "reason": row["reason"],
        "requested": _describe_scopes(str(row["scopes"] or "").split()),
        "created_at": row["created_at"].isoformat(),
        "expires_at": row["expires_at"].isoformat(),
    }


def _require_quick_connect_key(request: Request) -> tuple[dict, dict, str]:
    """The calling Quick Connect key's principal, client and surface."""
    user = _require_auth(request)
    if str(user.get("auth_type") or "") != "agent_api_key":
        raise HTTPException(
            403,
            "Only a Quick Connect key can ask for permissions this way. A signed-in "
            "connector is granted its permissions when it connects.",
        )
    from db import OAuthStore

    client = OAuthStore.get_client(str(user.get("client_id") or ""))
    surface = _quick_connect_surface(client)
    if not client or not surface:
        raise HTTPException(
            403, "This key's permissions are managed where it was created, in Settings."
        )
    return user, client, surface


@router.get("/api/mcp/permissions", tags=["Auth"])
def api_mcp_permissions(request: Request):
    """What the calling credential may do, in plain words.

    For the agent to show its user. A Quick Connect key also learns what it
    could ask for and which of its requests are still waiting for an answer.
    """
    user = _require_auth(request)
    from db import McpPermissionRequestStore, OAuthStore
    from oauth_service import (
        MCP_APPROVAL_ONLY_SCOPES,
        MCP_QUICK_CONNECT_SCOPES,
        mcp_permission_preset_of,
    )

    held = [str(s) for s in (user.get("scopes") or [])]
    manage_url = f"{_public_base_url()}/dashboard/mcp"
    client = None
    if str(user.get("auth_type") or "") == "agent_api_key":
        client = OAuthStore.get_client(str(user.get("client_id") or ""))
    surface = _quick_connect_surface(client)
    if not client or not surface:
        return {
            "ok": True,
            "credential": "other",
            "granted": _describe_scopes(held),
            "can_request": False,
            "manage_url": f"{_public_base_url()}/dashboard/settings",
        }

    tenant_id = str(user.get("tenant_id") or "")
    key_id = str(user.get("key_id") or "")
    return {
        "ok": True,
        "credential": "quick_connect",
        "surface": surface,
        "permission_preset": mcp_permission_preset_of(client),
        "granted": _describe_scopes(held),
        # Not held. `how` says who can turn each one on: the owner in the
        # dashboard, or the owner answering a request this key makes.
        "not_granted": [
            {**item, "how": "dashboard_or_request"}
            for item in _describe_scopes([s for s in MCP_QUICK_CONNECT_SCOPES if s not in held])
        ]
        + [
            {**item, "how": "request_only"}
            for item in _describe_scopes([s for s in MCP_APPROVAL_ONLY_SCOPES if s not in held])
        ],
        "can_request": True,
        "manage_url": manage_url,
        "pending_requests": [
            {
                "code": row["code"],
                "approve_url": _mcp_approve_url(row["code"]),
                "scopes": (row["scopes"] or "").split(),
                "expires_at": row["expires_at"].isoformat(),
            }
            for row in McpPermissionRequestStore.list_open_for_key(tenant_id, key_id)
        ],
    }


class McpPermissionRequestCreate(BaseModel):
    scopes: list[str] = Field(..., min_length=1, max_length=16)
    #: The agent's own words, shown to the user as a quotation.
    reason: str = Field(default="", max_length=240)


def _permissions_for_a_connector(user: dict, body: McpPermissionRequestCreate) -> dict:
    """What a connector (a client registered by DCR or CIMD) can do to get a permission.

    Until 2026-11-24 this was a 403, so `request_permission` failed for every
    directory connector, and the directory requires every tool to work. There
    is no approval link to give: such a connection holds what its user approved
    on the consent screen, and it can only hold scopes within the connector
    ceiling. So the answer says which permissions reconnecting would grant and
    which no connector can hold.
    """
    from oauth_registration import CONNECTOR_ALLOWED_SCOPES

    asked = sorted({str(s).strip() for s in body.scopes if str(s).strip()})
    held = {str(s) for s in (user.get("scopes") or [])}
    missing = [scope for scope in asked if scope not in held]
    if not missing:
        return {"ok": True, "status": "already_granted", "scopes": asked}
    on_reconnect = [scope for scope in missing if scope in CONNECTOR_ALLOWED_SCOPES]
    never = [scope for scope in missing if scope not in CONNECTOR_ALLOWED_SCOPES]
    return {
        "ok": True,
        "status": "reconnect_required" if on_reconnect else "not_available_to_connectors",
        "grant_on_reconnect": _describe_scopes(on_reconnect),
        "not_available_to_connectors": _describe_scopes(never),
        "manage_url": f"{_public_base_url()}/dashboard",
    }


@router.post("/api/mcp/permission-requests", tags=["Auth"])
def api_mcp_request_permissions(body: McpPermissionRequestCreate, request: Request):
    """Ask the key's owner for permissions the key lacks. Grants nothing.

    Returns a link for the agent to show its user. The permissions arrive only
    if that user, signed in to the dashboard, approves on the page behind it.

    A connector (a Connectors Directory listing, for one) gets its permissions
    on the consent screen instead, so it is told how to get them rather than
    refused.
    """
    caller = _require_auth(request)
    if str(caller.get("auth_type") or "") == "oauth_access_token":
        from db import OAuthStore
        from oauth_service import is_connector_client

        connector = OAuthStore.get_client(str(caller.get("client_id") or ""))
        if connector and is_connector_client(connector):
            return _permissions_for_a_connector(caller, body)
    user, client, surface = _require_quick_connect_key(request)
    from db import McpPermissionRequestStore
    from oauth_service import (
        MCP_PERMISSION_REQUEST_MAX_OPEN,
        MCP_PERMISSION_REQUEST_TTL_SEC,
        mcp_requestable_scopes,
    )

    requestable = mcp_requestable_scopes()
    asked = {str(s).strip() for s in body.scopes if str(s).strip()}
    refused = sorted(asked - set(requestable))
    if refused:
        raise HTTPException(
            400,
            "A Quick Connect key cannot be given: "
            + ", ".join(refused)
            + ". These need a credential created for the purpose in Settings.",
        )
    held = {str(s) for s in (user.get("scopes") or [])}
    wanted = [scope for scope in requestable if scope in asked and scope not in held]
    if not wanted:
        return {"ok": True, "status": "already_granted", "scopes": sorted(asked)}

    tenant_id = str(user.get("tenant_id") or "")
    key_id = str(user.get("key_id") or "")
    scope_text = " ".join(wanted)
    open_requests = McpPermissionRequestStore.list_open_for_key(tenant_id, key_id)
    # Asking again for the same thing returns the same link: a retry must not
    # leave the user with several live links for one question.
    row = next((r for r in open_requests if r["scopes"] == scope_text), None)
    if row is None:
        if len(open_requests) >= MCP_PERMISSION_REQUEST_MAX_OPEN:
            raise HTTPException(
                429,
                "Too many permission requests are waiting for an answer. Ask the user "
                "to answer one, or wait for them to expire.",
            )
        # Control characters would let the text break out of its one line on
        # the approval page; the page also shows it as a quotation.
        reason = re.sub(r"[\x00-\x1f\x7f]+", " ", body.reason).strip()
        row = McpPermissionRequestStore.create(
            request_id=str(uuid.uuid4()),
            code=_new_permission_code(),
            tenant_id=tenant_id,
            user_id=str(user.get("user_id") or ""),
            client_id=str(client["client_id"]),
            key_id=key_id,
            surface=surface,
            scopes=scope_text,
            reason=reason,
            ttl_seconds=MCP_PERMISSION_REQUEST_TTL_SEC,
        )
    return {
        "ok": True,
        "status": "pending",
        "code": row["code"],
        "approve_url": _mcp_approve_url(row["code"]),
        "expires_at": row["expires_at"].isoformat(),
        "requested": _describe_scopes(wanted),
    }


def _owned_permission_request(code: str, user: dict) -> dict:
    """The caller's own request, or 404. A request that exists but belongs to
    someone else answers exactly as one that does not exist."""
    from db import McpPermissionRequestStore

    row = McpPermissionRequestStore.get_by_code(code.strip().upper())
    user_id = str(user.get("user_id") or user.get("email") or "")
    if not row or row["user_id"] != user_id:
        raise HTTPException(404, "Permission request not found")
    return row


def _request_key_prefix(row: dict) -> str | None:
    from db import AgentKeyStore

    for key in AgentKeyStore.list_for_user(row["user_id"]):
        if key["key_id"] == row["key_id"]:
            return key["key_prefix"]
    return None


@router.get("/api/mcp/permission-requests/{code}", tags=["Auth"])
def api_mcp_get_permission_request(code: str, request: Request):
    """The request behind an approval link, for its owner to read."""
    user = _require_user_grant(request)
    row = _owned_permission_request(code, user)
    return {
        "ok": True,
        "request": _permission_request_payload(row, key_prefix=_request_key_prefix(row)),
    }


class McpPermissionDecision(BaseModel):
    approve: bool


@router.post("/api/mcp/permission-requests/{code}/decision", tags=["Auth"])
def api_mcp_decide_permission_request(code: str, body: McpPermissionDecision, request: Request):
    """Approve or decline. Interactive sessions only, and only the key's owner.

    Approving adds the requested permissions to the key in place, so the agent
    that asked carries on with the same key.
    """
    user = _require_user_grant(request)
    row = _owned_permission_request(code, user)
    from db import AgentKeyStore, McpPermissionRequestStore, OAuthStore, auth_transaction
    from oauth_delegation import SYSTEM_PRINCIPAL
    from oauth_service import mcp_approved_extras, normalize_mcp_permission_scopes

    user_id = str(user.get("user_id") or user.get("email") or "")
    requested = (row["scopes"] or "").split()
    granted: list[str] = []
    lock_key = (
        f"quick-connect:{user['email']}:{_oauth_workspace_team_id(user) or 'personal'}"
        f":{row['surface']}"
    )
    with auth_transaction(lock_key):
        decided = McpPermissionRequestStore.decide(
            row["code"], user_id, "approved" if body.approve else "declined"
        )
        if decided is None:
            # Already answered, or it expired while the page was open.
            current = _owned_permission_request(code, user)
            return {
                "ok": True,
                "request": _permission_request_payload(
                    current, key_prefix=_request_key_prefix(current)
                ),
            }
        if body.approve:
            client = OAuthStore.get_client(row["client_id"])
            live = [
                key
                for key in AgentKeyStore.list_for_user(user_id)
                if key["key_id"] == row["key_id"]
            ]
            if not client or not live:
                # The key was regenerated or revoked after the agent asked.
                # Granting to its replacement would arm a key nobody asked about.
                raise HTTPException(
                    409,
                    "The key that made this request no longer exists. Ask your agent "
                    "to request the permission again.",
                )
            wanted = [*(client.get("scopes") or []), *requested]
            try:
                granted = normalize_mcp_permission_scopes(
                    wanted, held_extras=mcp_approved_extras(wanted)
                )
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            # Custom, not Read or Write: the key now holds a set a person chose
            # item by item, and regenerating must carry exactly that forward.
            OAuthStore.update_client(
                client["client_id"],
                {"scopes": granted, "permission_preset": "custom"},
                actor=SYSTEM_PRINCIPAL,
            )
            AgentKeyStore.set_scopes_for_client(user_id, client["client_id"], " ".join(granted))

    from routes._deps import append_user_audit_event

    append_user_audit_event(
        "mcp.permissions.request_approved" if body.approve else "mcp.permissions.request_declined",
        "oauth_client",
        row["client_id"],
        user,
        data={"code": row["code"], "requested": requested, "scopes": granted},
    )
    return {
        "ok": True,
        "request": _permission_request_payload(decided, key_prefix=_request_key_prefix(decided)),
    }


@router.get("/api/agent-keys", tags=["Auth"])
def api_list_agent_keys(request: Request):
    """List the caller's agent keys for the Settings management view."""
    user = _require_user_grant(request)
    from db import AgentKeyStore

    user_id = str(user.get("user_id") or user.get("email") or "")
    return {
        "ok": True,
        "keys": [
            {
                "key_id": k["key_id"],
                "name": k["name"],
                "key_prefix": k["key_prefix"],
                "client_id": k["client_id"],
                "scopes": (k["scopes"] or "").split(),
                # ISO 8601, matching /api/mcp/quick-connect. Serialised here
                # rather than left to FastAPI so both endpoints agree.
                "created_at": k["created_at"].isoformat(),
                "last_used_at": (
                    k["last_used_at"].isoformat() if k["last_used_at"] is not None else None
                ),
                # NULL means the key has never authenticated a request, so it
                # cannot be in anyone's config yet.
                "in_use": k["last_used_at"] is not None,
            }
            for k in AgentKeyStore.list_for_user(user_id)
        ],
    }


@router.delete("/api/agent-keys/{key_id}", tags=["Auth"])
def api_revoke_agent_key(key_id: str, request: Request):
    """Revoke a key immediately. Scoped to the owner."""
    user = _require_person_present(request)
    from db import AgentKeyStore

    user_id = str(user.get("user_id") or user.get("email") or "")
    if not AgentKeyStore.revoke(key_id, user_id):
        raise HTTPException(404, "Key not found")
    return {"ok": True, "revoked": key_id}


class AgentKeyRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)


@router.patch("/api/agent-keys/{key_id}", tags=["Auth"])
def api_rename_agent_key(key_id: str, body: AgentKeyRename, request: Request):
    """Rename a key so several are tellable apart in Settings."""
    user = _require_user_grant(request)
    from db import AgentKeyStore

    user_id = str(user.get("user_id") or user.get("email") or "")
    if not AgentKeyStore.rename(key_id, user_id, body.name.strip()):
        raise HTTPException(404, "Key not found")
    return {"ok": True, "key_id": key_id, "name": body.name.strip()}


@router.delete("/api/oauth/clients/{client_id}", tags=["Auth"])
def api_delete_oauth_client(client_id: str, request: Request):
    user = _require_person_present(request)
    from db import OAuthStore

    if _is_platform_admin(user):
        deleted = OAuthStore.delete_client(client_id, None)
    else:
        client = OAuthStore.get_client(client_id)
        if not client:
            raise HTTPException(404, "OAuth client not found")
        _require_oauth_client_write(user, client)
        deleted = OAuthStore.delete_client_in_workspace(
            client_id,
            workspace_customer_id=_oauth_workspace_customer_id(user),
            personal_customer_id=_canonical_owner_id(user),
            user_email=user["email"],
        )
    if not deleted:
        raise HTTPException(404, "OAuth client not found")
    from routes._deps import append_user_audit_event

    append_user_audit_event("user.oauth.client_deleted", "oauth_client", client_id, user)
    return {"ok": True}


@router.post("/api/auth/register", tags=["Auth"])
def api_auth_register(body: RegisterRequest, request: Request):
    """Register a new user with email and password.

    Creates an account and sends a verification email. The user must verify
    their email before they can log in.
    """
    _check_auth_rate_limit(request)
    email = body.email.strip().lower()
    requested_role = (body.role or "submitter").strip().lower()
    if not _EMAIL_RE.fullmatch(email):
        raise HTTPException(400, "Invalid email address")
    if len(body.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    if requested_role == "admin":
        raise HTTPException(403, "Platform admin access cannot be self-assigned")
    if requested_role not in VALID_ACCOUNT_ROLES:
        raise HTTPException(400, "Role must be submitter or provider")
    handle: str | None = None
    if body.username is not None and body.username.strip():
        handle = usernames.canonical(body.username)
        shape = usernames.problem(handle)
        if shape:
            raise _username_refusal(shape)

    # Check for existing accounts
    existing_user = None
    existing_user = UserStore.get_user(email)

    # If account exists with a password already set, reject
    if existing_user and existing_user.get("password_hash"):
        raise HTTPException(409, "Email already registered")

    # OAuth-only account — registering never claims it. Knowing the address
    # proves nothing; the emailed reset link is the path that adds a password.
    if existing_user:
        provider = existing_user.get("oauth_provider", "OAuth")
        return JSONResponse(
            status_code=409,
            content={
                "ok": False,
                "oauth_account": True,
                "oauth_provider": provider,
                "error": {
                    "code": "oauth_only",
                    "message": f"This account was created with {provider.title()}. Please sign in with {provider.title()}, or use 'Forgot password' to set a password.",
                },
            },
        )

    if handle and UserStore.username_taken(handle):
        raise _username_refusal("taken")

    password_hash, salt = _hash_password(body.password)

    user_id = f"user-{uuid.uuid4().hex[:12]}"
    customer_id = f"cust-{uuid.uuid4().hex[:8]}"

    # Generate email verification token
    verification_token = secrets.token_urlsafe(32)
    verification_expires = time.time() + 86400  # 24 hours

    user = {
        "user_id": user_id,
        "email": email,
        "name": (body.name or "").strip(),
        "password_hash": password_hash,
        "salt": salt,
        # Every new account starts with renting. Hosting is enabled explicitly
        # after signup; legacy clients may still send the old provider choice.
        "role": "submitter",
        "is_admin": False,
        "customer_id": customer_id,
        "provider_id": None,
        "country": "",
        "province": "",
        "created_at": time.time(),
        "username": handle,
    }

    from synthetic_accounts import signup_is_synthetic

    synthetic = signup_is_synthetic(request, email)

    import psycopg

    try:
        UserStore.create_user(user)
    except psycopg.errors.UniqueViolation as exc:
        # Two sign-ups racing for one handle: the unique index picked a winner.
        if handle and getattr(exc.diag, "constraint_name", "") == "uq_users_username":
            raise _username_refusal("taken") from exc
        raise
    # Set verification fields
    UserStore.update_user(
        email,
        {
            "email_verified": 0,
            "email_verification_token": verification_token,
            "email_verification_expires": verification_expires,
            # The synthetic monitor's account (synthetic_accounts.py): nobody is
            # alerted, mailed or counted for it.
            **({"preferences": {"synthetic": True}} if synthetic else {}),
        },
    )

    # Create the empty wallet
    try:
        get_billing_engine().get_wallet(customer_id)
    except Exception as e:
        log.debug("initial wallet creation failed: %s", e)

    if synthetic:
        # The monitor verifies through the real endpoint with this token; the
        # key it proved it holds is what lets it have the token without mail.
        log.info("synthetic sign-up %s: no alert, event or email", user_id)
        return JSONResponse(
            content={
                "ok": True,
                "synthetic": True,
                "email_verification_required": True,
                "verification_token": verification_token,
            }
        )

    broadcast_sse("user_registered", {"email": email, "user_id": user_id})

    try:
        from meta_capi import track_event

        track_event(
            "CompleteRegistration",
            f"reg_{user_id}",
            user=user,
            request=request,
            custom_data={"status": "registered"},
        )
    except Exception:
        log.debug("meta registration event skipped", exc_info=True)

    # Telegram alert for new signup
    try:
        alert("New Signup", f"{user['name']} ({email}) — role: {user.get('role', 'submitter')}")
    except Exception as e:
        log.debug("signup alert failed: %s", e)

    # Welcome notification for the new user. Providers get an expectations-first
    # message (weekly uptime goal + how earning works + the don't-drop-mid-job
    # rule) so the guidance is waiting in their inbox even before the email lands.
    try:
        if user["role"] == "provider":
            from provider_expectations import provider_welcome_notification

            _notif_title, _notif_body = provider_welcome_notification()
        else:
            _notif_title = "Welcome to Xcelsior!"
            _notif_body = (
                "Welcome to your Notifications Inbox! This is your new go-to destination "
                "for important account updates and personalized recommendations. Check back "
                "here to stay informed and maximize your Xcelsior experience!"
            )
        NotificationStore.create(
            email,
            "system",
            _notif_title,
            _notif_body,
            {"user_id": user_id},
        )
    except Exception as e:
        log.debug("welcome notification failed: %s", e)

    # Send verification email
    base_url = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
    verify_url = f"{base_url}/verify-email?token={verification_token}"
    try:
        verify = account_emails.verify_email(greeting_name(user), verify_url)
        _send_team_email(
            email,
            verify.subject,
            verify.text,
            cta_url=verify_url,
            cta_label="Confirm email",
            html=verify.html,
        )
    except Exception as e:
        # `log.warning`, not debug: production does not emit debug, so a user
        # got "check your email" while the failure left no trace anywhere. This
        # is a user-visible failure, not diagnostic detail.
        log.warning("verification email send failed for %s: %s", email, e)

    # In test mode, auto-verify and return session (no email service)
    if XCELSIOR_ENV == "test":
        UserStore.update_user(
            email,
            {
                "email_verified": 1,
                "email_verification_token": None,
                "email_verification_expires": None,
            },
        )
        token_bundle = issue_user_tokens(
            user, request, client_id="xcelsior-web", session_type="browser"
        )
        return _build_auth_response(token_bundle, user=user)

    return JSONResponse(
        content={
            "ok": True,
            "email_verification_required": True,
            "message": "Account created. Please check your email to verify your address.",
        }
    )


@router.get("/api/auth/demo-credentials", tags=["Auth"])
def api_auth_demo_credentials(request: Request):
    """Reveal the standing demo-account credentials, but ONLY to whitelisted IPs
    (the owner's public IP, Tailscale nodes, home LAN, localhost). The login page
    calls this on mount: credentials → show the one-click "Demo account" button
    and prefill the fields; ``{"available": false}`` → hide it. See
    demo_account.py for the whitelist and the security caveats. Kill switch:
    XCELSIOR_DEMO_ENABLED=0.

    A refusal is a 200, not a 403. Every visitor to /login outside the
    whitelist gets one, and browsers log any 4xx in the console, so a 403 put
    a red error in front of anyone who opened devtools on the sign-in page.
    Nothing is revealed either way: the refusal carries no credentials."""
    from demo_account import (
        DEMO_EMAIL,
        DEMO_PASSWORD,
        demo_enabled,
        is_ip_whitelisted,
    )

    if not demo_enabled() or not is_ip_whitelisted(_deps_get_real_client_ip(request)):
        return {"available": False}
    return {"available": True, "email": DEMO_EMAIL, "password": DEMO_PASSWORD}


@router.post("/api/auth/login", tags=["Auth"])
def api_auth_login(body: LoginRequest, request: Request):
    """Authenticate with an email address or a username, and a password.

    Returns a Bearer token valid for 30 days.
    If MFA is enabled, returns mfa_required=True with a challenge_id instead.

    An unknown identifier, a wrong password and an account that has had too
    many attempts all answer the same 401 after the same PBKDF2 work, so the
    answer does not say whether an account exists. Attempts are limited per
    address (`_check_auth_rate_limit`) and per account (`_take_login_attempt`).

    A browser the person trusts (`trusted_browsers`, OWASP "device cookies")
    is counted on its own instead: a failure carrying that account's
    trusted-browser cookie counts against that browser, with the same limit
    and window, and the account-wide count never refuses it. So a stranger
    who uses up the account's attempts does not lock its owner out, and the
    owner's success does not hand the stranger a fresh allowance. A cookie for
    another account, or one that matches nothing, is no cookie.

    A trusted browser that has passed the account's second factor, with the
    box still ticked, skips the second factor: the right password issues the
    session (`_trusted_browser_skips_second_factor`).
    """
    _check_auth_rate_limit(request)

    user = _account_for_identifier(body.account)

    if not user:
        # The same shared-state write and the same hash as an existing account,
        # so neither the answer nor its timing says that none matched.
        _take_login_attempt(
            "unknown:" + hashlib.sha256(body.account.lower().encode()).hexdigest()[:32]
        )
        _hash_password(body.password, _NO_ACCOUNT_SALT)
        raise HTTPException(401, _LOGIN_REFUSED)
    email = str(user["email"])

    # An account with no password does the same hash work and returns the same
    # refusal as a wrong password. Naming the provider told a caller the
    # address was registered.
    if not user.get("password_hash") or not user.get("salt"):
        user_id = str(user.get("user_id") or "")
        _take_login_attempt(user_id or email)
        _hash_password(body.password, user.get("salt") or _NO_ACCOUNT_SALT)
        raise HTTPException(401, _LOGIN_REFUSED)

    user_id = str(user.get("user_id") or "")
    if _demo_account_refused(user, request):
        # Off its whitelist the demo account answers exactly like a wrong
        # password: the same attempt counted, the same hash work, the same 401.
        _take_login_attempt(user_id or email)
        _hash_password(body.password, user["salt"])
        raise HTTPException(401, _LOGIN_REFUSED)
    trusted_id = trusted_browsers.recognise(_presented_trusted_browser(request), user_id)
    attempt_key = f"browser:{trusted_id}" if trusted_id else user_id
    if not _take_login_attempt(attempt_key):
        _hash_password(body.password, user["salt"])
        log.warning(
            "auth.login.%s_limited user_id=%s",
            "browser" if trusted_id else "account",
            user_id,
        )
        raise HTTPException(401, _LOGIN_REFUSED)

    password_hash, _ = _hash_password(body.password, user["salt"])
    if not hmac.compare_digest(password_hash, user["password_hash"]):
        raise HTTPException(401, _LOGIN_REFUSED)
    # Only the counter this attempt was charged to: a trusted browser's success
    # leaves the account's count, and so a stranger's lockout, where it was.
    _forget_login_attempts(attempt_key)

    # Check email verification
    if not user.get("email_verified"):
        return JSONResponse(
            status_code=403,
            content={
                "ok": False,
                "email_verification_required": True,
                "email": email,
                "error": {
                    "code": "email_not_verified",
                    "message": "Please verify your email address before logging in.",
                },
            },
        )

    # ── MFA check ──
    all_methods = MfaStore.list_methods(email)
    enabled_methods = [m for m in all_methods if m.get("enabled")]
    log.info(
        f"MFA check for {email}: {len(all_methods)} total methods, {len(enabled_methods)} enabled methods"
    )
    if enabled_methods:
        log.info(f"Enabled MFA methods for {email}: {[m['method_type'] for m in enabled_methods]}")
    live_mfa_enabled = bool(enabled_methods)
    if live_mfa_enabled != bool(user.get("mfa_enabled")):
        log.info(f"Syncing mfa_enabled flag for {email}: {live_mfa_enabled}")
        UserStore.update_user(email, {"mfa_enabled": 1 if live_mfa_enabled else 0})
        user["mfa_enabled"] = 1 if live_mfa_enabled else 0

    skipped_on = (
        _trusted_browser_skips_second_factor(trusted_id, user_id, body.trust_browser)
        if enabled_methods
        else None
    )
    if enabled_methods and not skipped_on:
        challenge_id = secrets.token_urlsafe(32)
        # Store a temporary partial session token
        partial_token = secrets.token_urlsafe(48)
        MfaStore.create_challenge(
            {
                "challenge_id": challenge_id,
                "email": email,
                "session_token": partial_token,
                # Read by _complete_mfa_login, which finishes this sign-in.
                "challenge_data": json.dumps({"trust_browser": body.trust_browser}),
                "created_at": time.time(),
                "expires_at": time.time() + 300,  # 5-minute window
            }
        )
        return JSONResponse(
            content={
                "ok": True,
                "mfa_required": True,
                "challenge_id": challenge_id,
                "methods": [m["method_type"] for m in enabled_methods],
            }
        )
    if skipped_on:
        log.info(
            "auth.login.second_factor_skipped user_id=%s browser_id=%s via=password",
            user_id,
            skipped_on,
        )

    token_bundle = issue_user_tokens(
        user, request, client_id="xcelsior-web", session_type="browser"
    )

    # Ensure a welcome notification exists (checks ALL notifications, not just unread,
    # so marking-all-read won't re-trigger on next login)
    try:
        if not NotificationStore.list_for_user(email, limit=1):
            NotificationStore.create(
                email,
                "system",
                "Welcome to Xcelsior!",
                "Welcome to your Notifications Inbox! This is your new go-to destination for important account updates and personalized recommendations. Check back here to stay informed and maximize your Xcelsior experience!",
                {"user_id": user["user_id"]},
            )
    except Exception as e:
        log.debug("welcome notification (OAuth) failed: %s", e)

    response = _build_auth_response(token_bundle, user=user)
    return _apply_browser_trust(response, request, user_id, body.trust_browser)


def _trusted_browser_skips_second_factor(
    browser_id: str | None, user_id: str, ticked: bool
) -> str | None:
    """The trusted browser that skips the second factor on this sign-in, else None.

    It skips only when all hold: the box is still ticked (unticked, the person
    said not to trust this browser, and the sign-in stops trusting it), the
    cookie names one of this account's trusted browsers, and a sign-in from
    that browser has passed the second factor since the account's second
    factor and password last changed. A failure to read that is no skip: the
    person is asked for the code.
    """
    if not ticked or not browser_id or not user_id:
        return None
    try:
        return browser_id if trusted_browsers.passed_second_factor(browser_id, user_id) else None
    except Exception:
        log.exception("auth.trusted_browser.second_factor_read_failed user_id=%s", user_id)
        return None


class SocialOAuthInitBody(BaseModel):
    redirect: str = "/dashboard"
    #: The sign-in page's "Trust this browser" box, applied by the callback.
    trust_browser: bool = False
    #: Optional email Okta can prefill on its own sign-in page.
    login_hint: str = ""


@router.get("/api/auth/oauth/providers", tags=["Auth"])
def oauth_providers():
    """Sign-in providers configured here, in display order.

    The login and register pages showed every provider they knew of, so the
    Facebook button (no app configured) answered every click with "OAuth
    provider facebook is not configured". They now show only these.
    """
    providers = [name for name, cfg in _OAUTH_PROVIDERS.items() if cfg["client_id"]]
    from okta_signin import sso_domains

    return {
        "ok": True,
        "providers": providers,
        "sso_domains": sso_domains() if "okta" in providers else [],
    }


def _social_email_is_verified(provider: str, profile: dict) -> bool | None:
    """Whether the provider asserted that the address belongs to this person.

    True and False are assertions. None means the provider sent no claim.
    Google's v2 userinfo (the endpoint this file calls) names the claim
    ``verified_email``; the OpenID userinfo names it ``email_verified``. Either
    is read, so reading only the OpenID name refused every Google sign-in.
    Hugging Face's OIDC userinfo includes ``email_verified``. Facebook's Graph
    user node (id, name, email) does not. GitHub is handled earlier: the
    address used is a verified primary, or the one the profile already
    returned.
    """
    if provider == "google":
        if "verified_email" in profile:
            return bool(profile.get("verified_email"))
        return bool(profile.get("email_verified"))
    if provider in ("huggingface", "okta"):
        if "email_verified" not in profile:
            return None
        return bool(profile.get("email_verified"))
    if provider == "facebook":
        return None
    return True


def _oauth_authorization_url(provider: str, init: SocialOAuthInitBody) -> str:
    """The provider's sign-in address for a new attempt, with its state stored."""
    if provider not in _OAUTH_PROVIDERS:
        raise HTTPException(400, f"Unsupported OAuth provider: {provider}")

    cfg = _OAUTH_PROVIDERS[provider]
    if not cfg["client_id"]:
        raise HTTPException(503, f"OAuth provider {provider} is not configured")

    # Generate CSRF state token — stored in shared auth cache (Redis in prod).
    state = secrets.token_urlsafe(32)
    redirect_path = _sanitize_oauth_redirect(init.redirect)
    code_verifier = ""
    nonce = ""
    if provider == "okta":
        code_verifier, code_challenge = _okta_pkce_pair()
        nonce = _okta_new_nonce()
    store_social_oauth_state(
        state,
        provider=provider,
        redirect_path=redirect_path,
        ttl=_OAUTH_STATE_TTL,
        trust_browser=init.trust_browser,
        code_verifier=code_verifier,
        nonce=nonce,
    )

    redirect_uri = f"{_OAUTH_BASE_URL}/api/auth/oauth/{provider}/callback"
    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri,
        "state": state,
        "response_type": "code",
        "scope": cfg["scopes"],
    }
    # A saved browser session otherwise skips the account picker. GitHub and
    # Google accept prompt=select_account. Hugging Face is OIDC and needs
    # prompt=login. Facebook uses auth_type=reauthenticate. Okta uses PKCE
    # and a nonce, and asks for a fresh login.
    if provider == "google":
        params["access_type"] = "offline"
        params["prompt"] = "select_account"
    elif provider == "github":
        params["prompt"] = "select_account"
    elif provider == "huggingface":
        params["prompt"] = "login"
    elif provider == "facebook":
        params["auth_type"] = "reauthenticate"
    elif provider == "okta":
        params.update(_okta_authorization_params(code_challenge, nonce))
        hint = (init.login_hint or "").strip()
        if hint:
            params["login_hint"] = hint

    return f"{cfg['authorize_url']}?{_urllib_parse.urlencode(params)}"


@router.post("/api/auth/oauth/{provider}", tags=["Auth"])
def api_auth_oauth_initiate(provider: str, body: SocialOAuthInitBody | None = None):
    """Initiate OAuth flow — returns the provider's authorization URL.

    The frontend should redirect the user to the returned URL.
    """
    auth_url = _oauth_authorization_url(provider, body or SocialOAuthInitBody())
    return {"ok": True, "auth_url": auth_url}


@router.get("/api/auth/oauth/okta/start", tags=["Auth"], include_in_schema=False)
def api_auth_oauth_okta_start():
    """Sign-in begun from Okta: the Xcelsior tile in a person's Okta dashboard.

    Okta opens the app's initiate-login address, and this sends the browser
    straight on to Okta's sign-in with a fresh state, so the person does not
    land on the login page and have to choose Okta a second time.
    """
    return RedirectResponse(_oauth_authorization_url("okta", SocialOAuthInitBody()))


@router.get("/api/auth/oauth/{provider}/callback", tags=["Auth"])
def api_auth_oauth_callback(provider: str, request: Request):
    """OAuth callback — exchanges authorization code for user profile, creates session,
    and redirects to dashboard.
    """
    if provider not in _OAUTH_PROVIDERS:
        raise HTTPException(400, f"Unsupported OAuth provider: {provider}")

    code = request.query_params.get("code")
    state = request.query_params.get("state")
    error = request.query_params.get("error")

    if error:
        return RedirectResponse(f"/login?error=oauth_{error}")

    if not code or not state:
        return RedirectResponse("/login?error=oauth_missing_params")

    # Validate CSRF state (shared cache — survives multi-worker deploys)
    state_data = consume_social_oauth_state(state, ttl=_OAUTH_STATE_TTL)
    if not state_data or state_data["provider"] != provider:
        return RedirectResponse("/login?error=oauth_invalid_state")
    redirect_path = _sanitize_oauth_redirect(state_data.get("redirect_path"))

    cfg = _OAUTH_PROVIDERS[provider]
    redirect_uri = f"{_OAUTH_BASE_URL}/api/auth/oauth/{provider}/callback"

    # Exchange authorization code for access token
    try:
        if provider == "okta":
            try:
                token_kwargs = _okta_token_request(
                    client_id=cfg["client_id"],
                    client_secret=cfg["client_secret"],
                    code=code,
                    redirect_uri=redirect_uri,
                    code_verifier=str(state_data.get("code_verifier") or ""),
                )
            except OktaSignInError as e:
                log.error("Okta token request refused: %s", e)
                return RedirectResponse("/login?error=oauth_token_failed")
            token_resp = _httpx.post(
                cfg["token_url"],
                data=token_kwargs["data"],
                headers=token_kwargs["headers"],
                timeout=15,
            )
        else:
            token_resp = _httpx.post(
                cfg["token_url"],
                data={
                    "client_id": cfg["client_id"],
                    "client_secret": cfg["client_secret"],
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
                headers={"Accept": "application/json"},
                timeout=15,
            )
        token_resp.raise_for_status()
        token_data = token_resp.json()
    except Exception as e:
        log.error("OAuth token exchange failed for %s: %s", provider, e)
        return RedirectResponse("/login?error=oauth_token_failed")

    access_token = token_data.get("access_token")
    if not access_token:
        # Do NOT log token_data — may contain refresh_token/id_token even when
        # access_token is missing. Only log the set of returned keys + any error field.
        returned_keys = sorted(token_data.keys()) if isinstance(token_data, dict) else []
        err_field = token_data.get("error") if isinstance(token_data, dict) else None
        log.error(
            "No access_token in OAuth response for %s (keys=%s, error=%s)",
            provider,
            returned_keys,
            err_field,
        )
        return RedirectResponse("/login?error=oauth_no_token")

    # Fetch user profile from provider
    try:
        userinfo_resp = _httpx.get(
            cfg["userinfo_url"],
            headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
            timeout=10,
        )
        userinfo_resp.raise_for_status()
        profile = userinfo_resp.json()
    except Exception as e:
        log.error("OAuth userinfo fetch failed for %s: %s", provider, e)
        return RedirectResponse("/login?error=oauth_profile_failed")

    okta_account: dict[str, Any] | None = None
    if provider == "okta":
        try:
            issuer = str(cfg.get("userinfo_url") or "").rsplit("/v1/userinfo", 1)[0]
            jwks_resp = _httpx.get(
                _okta_jwks_url(issuer),
                headers={"Accept": "application/json"},
                timeout=10,
            )
            jwks_resp.raise_for_status()
            id_claims = _okta_validate_id_token(
                str(token_data.get("id_token") or ""),
                issuer=issuer,
                client_id=cfg["client_id"],
                nonce=str(state_data.get("nonce") or ""),
                jwks=jwks_resp.json(),
            )
            profile = _okta_merge_profile(id_claims, profile if isinstance(profile, dict) else {})
            okta_account = _okta_mapped_account(profile)
        except (OktaSignInError, Exception) as e:
            log.error("Okta ID token or profile failed: %s", e)
            return RedirectResponse("/login?error=oauth_profile_failed")

    # Extract email and name by provider
    if provider == "google":
        email = profile.get("email", "")
        name = profile.get("name", "")
    elif provider == "github":
        email = profile.get("email") or ""
        name = profile.get("name") or profile.get("login", "")
        # GitHub may not return email in profile — fetch from emails API
        if not email:
            try:
                emails_resp = _httpx.get(
                    "https://api.github.com/user/emails",
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Accept": "application/json",
                    },
                    timeout=10,
                )
                if emails_resp.status_code == 200:
                    for e_entry in emails_resp.json():
                        if e_entry.get("primary") and e_entry.get("verified"):
                            email = e_entry["email"]
                            break
            except Exception as e:
                log.debug("GitHub email extraction failed: %s", e)
    elif provider == "huggingface":
        email = profile.get("email", "")
        name = profile.get("name") or profile.get("preferred_username", "")
    elif provider == "okta":
        email = (okta_account or {}).get("email", "")
        name = (okta_account or {}).get("name", "")
    elif provider == "facebook":
        email = profile.get("email", "")
        name = profile.get("name", "")
        facebook_subject = str(profile.get("id") or "").strip()
    else:
        facebook_subject = ""

    if provider != "facebook":
        facebook_subject = ""

    # The handle the person already uses at the provider, offered back to them
    # when they pick one here. Never applied: they choose in onboarding.
    provider_login = ""
    if provider == "github":
        provider_login = str(profile.get("login") or "")
    elif provider == "huggingface":
        provider_login = str(profile.get("preferred_username") or "")
    elif provider == "okta":
        provider_login = str((okta_account or {}).get("preferred_username") or "")
    provider_login = provider_login.strip()[:64]

    if not email:
        return RedirectResponse("/login?error=oauth_no_email")

    # Google sends email_verified. Hugging Face's userinfo sends it when the
    # address is confirmed. Facebook's user node does not send it at all, so a
    # missing flag is not a verification. An unverified address must not be
    # attached to an account that already exists.
    email_is_verified = _social_email_is_verified(provider, profile)

    # Find or create user. Okta is matched by its subject first, so a later
    # email change at Okta still returns the same Xcelsior account.
    user = None
    if provider == "okta" and okta_account:
        found = UserStore.find_by_oauth_subject(str(okta_account.get("subject") or ""))
        if found:
            user = UserStore.get_user(found["email"])
            if user:
                email = str(user.get("email") or email)
    if not user:
        user = UserStore.get_user(email)

    if not user:
        user_id = f"user-{uuid.uuid4().hex[:12]}"
        customer_id = f"cust-{uuid.uuid4().hex[:8]}"
        user = {
            "user_id": user_id,
            "email": email,
            "name": (name or "").strip(),
            "password_hash": "",
            "salt": "",
            "role": "submitter",
            "is_admin": False,
            "customer_id": customer_id,
            "provider_id": None,
            "country": "",
            "province": "",
            "oauth_provider": provider,
            "oauth_subject": (
                str((okta_account or {}).get("subject") or "")
                if provider == "okta"
                else facebook_subject
            ),
            "created_at": time.time(),
        }
        if email_is_verified is False:
            return RedirectResponse("/login?error=oauth_email_unverified")
        UserStore.create_user(user)
        # Record verification only when the provider asserted it. A missing
        # flag (Facebook) creates the account and does not mark the address
        # verified, so it cannot be used to take over a password account.
        verified: dict[str, Any] = {}
        if email_is_verified is True:
            verified["email_verified"] = 1
        if facebook_subject:
            verified["oauth_subject"] = facebook_subject
        prefs: dict[str, Any] = {}
        if provider_login:
            prefs[_USERNAME_SEED_KEY] = provider_login
        if provider == "okta" and okta_account:
            verified["oauth_subject"] = okta_account["subject"]
            verified.update(_okta_empty_profile_updates(user, okta_account))
            prefs = _okta_preference_patch(okta_account, prefs)
            if _okta_grants_admin(list(okta_account.get("groups") or [])):
                verified["is_admin"] = 1
        if prefs:
            verified["preferences"] = prefs
        UserStore.update_user(email, verified)
        user = UserStore.get_user(email) or user
    else:
        # Update name if it was empty
        if not user.get("name") and name:
            user["name"] = name
        # An address the provider did not verify must not sign in to, or be
        # linked onto, an account that already exists. A provider that sends
        # no flag (Facebook) may return a person to the account it created.
        same_provider = str(user.get("oauth_provider") or "") == provider
        if email_is_verified is not True and not (email_is_verified is None and same_provider):
            return RedirectResponse("/login?error=oauth_email_unverified")
        if provider == "okta" and okta_account:
            held = str(user.get("oauth_subject") or "")
            if held and held != okta_account["subject"]:
                return RedirectResponse("/login?error=oauth_subject_mismatch")
        # `email_verified` is set when the provider asserted it. Without that
        # assertion an account that registered by password stays unverified,
        # and this sign-in does not flip the flag.
        updates: dict[str, Any] = {"oauth_provider": provider}
        if email_is_verified is True:
            updates["email_verified"] = 1
        if facebook_subject:
            updates["oauth_subject"] = facebook_subject
        prefs = _parse_user_preferences(user)
        if provider_login and not user.get("username") and not prefs.get(_USERNAME_SEED_KEY):
            prefs = {**prefs, _USERNAME_SEED_KEY: provider_login}
            updates["preferences"] = prefs
        if provider == "okta" and okta_account:
            updates["oauth_subject"] = okta_account["subject"]
            updates.update(_okta_empty_profile_updates(user, okta_account))
            updates["preferences"] = _okta_preference_patch(okta_account, prefs)
            if _okta_grants_admin(list(okta_account.get("groups") or [])):
                updates["is_admin"] = 1
        UserStore.update_user(email, updates)
        user = UserStore.get_user(email) or user

    mfa_challenge_id = ""
    try:
        enabled_methods = [m for m in MfaStore.list_methods(email) if m.get("enabled")]
    except Exception:
        log.exception("OAuth MFA lookup failed for provider %s", provider)
        return RedirectResponse("/login?error=oauth_mfa_unavailable")
    oauth_user_id = str(user.get("user_id") or "")
    skipped_on = None
    if enabled_methods:
        try:
            presented_id = trusted_browsers.recognise(
                _presented_trusted_browser(request), oauth_user_id
            )
        except Exception:
            log.exception("auth.trusted_browser.read_failed user_id=%s", oauth_user_id)
            presented_id = None
        skipped_on = _trusted_browser_skips_second_factor(
            presented_id, oauth_user_id, bool(state_data.get("trust_browser"))
        )
    if skipped_on:
        log.info(
            "auth.login.second_factor_skipped user_id=%s browser_id=%s via=oauth:%s",
            oauth_user_id,
            skipped_on,
            provider,
        )
    elif enabled_methods:
        mfa_challenge_id = secrets.token_urlsafe(32)
        MfaStore.create_challenge(
            {
                "challenge_id": mfa_challenge_id,
                "email": email,
                "session_token": secrets.token_urlsafe(48),
                # Read by _complete_mfa_login, which finishes this sign-in.
                "challenge_data": json.dumps(
                    {"trust_browser": bool(state_data.get("trust_browser"))}
                ),
                "created_at": time.time(),
                "expires_at": time.time() + 300,
            }
        )

    if mfa_challenge_id:
        # Do not issue a browser session until the enrolled second factor passes.
        # Clear any leftover session so /login does not bounce past the prompt.
        dest = "/login?mfa=1&redirect=" + _urllib_parse.quote(redirect_path, safe="")
        resp = RedirectResponse(dest, status_code=302)
        _deps_clear_auth_cookie(resp)
        _set_mfa_challenge_cookie(resp, mfa_challenge_id)
    else:
        try:
            token_bundle = issue_user_tokens(
                user, request, client_id="xcelsior-web", session_type="browser"
            )
        except Exception as e:
            log.error("OAuth token issuance failed for %s (%s): %s", email, provider, e)
            return RedirectResponse("/login?error=oauth_token_failed")

        try:
            if not NotificationStore.list_for_user(email, limit=1):
                NotificationStore.create(
                    email,
                    "system",
                    "Welcome to Xcelsior!",
                    "Welcome to your Notifications Inbox! This is your new go-to destination for important account updates and personalized recommendations. Check back here to stay informed and maximize your Xcelsior experience!",
                    {"user_id": user["user_id"]},
                )
        except Exception as e:
            log.debug("welcome notification (OAuth) failed: %s", e)

        from host_metadata import profile_missing_fields

        if profile_missing_fields(user) and not redirect_path.startswith("/onboarding"):
            redirect_path = "/onboarding/account?redirect=" + _urllib_parse.quote(
                redirect_path, safe=""
            )
        resp = RedirectResponse(redirect_path, status_code=302)
        _set_session_cookies(resp, token_bundle)
        _apply_browser_trust(resp, request, oauth_user_id, bool(state_data.get("trust_browser")))
    # Non-httpOnly cookie so login page JS can show "Last used" badge
    _base = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
    _oauth_kw: dict = dict(
        key="xcelsior_last_oauth",
        value=provider,
        max_age=86400 * 365,
        httponly=False,
        secure=_base.startswith("https"),
        samesite="lax",
        path="/",
    )
    # Same rule as the session cookies in `routes/_deps.py`: the domain follows
    # the configured origin, not the scheme. Hardcoding `.xcelsior.ca` for any
    # https base meant a staging or preview deployment set a cookie for a domain
    # it is not on, which the browser discards — here that silently loses the
    # "which provider did you last use" hint rather than a session, so it would
    # have gone unnoticed indefinitely.
    from routes._deps import _auth_cookie_domain

    _oauth_domain = _auth_cookie_domain(_base)
    if _oauth_domain:
        _oauth_kw["domain"] = _oauth_domain
    resp.set_cookie(**_oauth_kw)
    return resp


# ── Facebook signed_request ───────────────────────────────────────────────
#
# Facebook signs the deauthorize and data-deletion callbacks with the app
# secret. Both callbacks had their own copy of the verification, and both
# copies had the same defect: the `HTTPException` raised on a signature
# mismatch was thrown *inside* a `try` whose `except Exception` sat two lines
# below it. `HTTPException` is an `Exception`, so the refusal was caught by the
# handler's own error path, logged as a parse failure, and the request went on
# to return `{"status": "success"}`. A forged signature was accepted exactly
# like a valid one, in production, with the secret correctly configured.
#
# Someone had already found and fixed the *other* bug in this block — the env
# check that only refused on a literal "production" — and that fix could never
# have taken effect. A test that forges a signature is the only thing that
# distinguishes the two states, and there was none.
#
# One copy now, because two copies is how one of them stays broken.


def _facebook_signed_request(signed_request: str, *, purpose: str) -> dict[str, Any]:
    """Verify Facebook's `signed_request` and return its payload.

    Raises `HTTPException(400)` on anything that does not verify. Callers must
    not wrap this in a bare `except Exception` — that is the original bug.

    Relaxed environments keep the permissive behaviour: local development has
    no app secret and needs to be able to exercise the route.
    """
    import base64
    import hashlib
    import hmac
    import json as _json

    relaxed = env_config.is_relaxed_env()

    def _refuse(reason: str) -> None:
        log.warning("Facebook %s signed_request rejected: %s", purpose, reason)
        if not relaxed:
            raise HTTPException(400, "Invalid signed request")

    if not signed_request or "." not in signed_request:
        _refuse("missing or malformed")
        return {}

    client_secret = _OAUTH_PROVIDERS.get("facebook", {}).get("client_secret")
    if not client_secret:
        # Fail closed. Without the secret there is nothing to verify against,
        # so accepting the payload means accepting anyone's — and this callback
        # names a user whose data is to be deleted.
        _refuse("FACEBOOK_CLIENT_SECRET is not configured, so nothing can be verified")
        return {}

    def _b64url(value: str) -> bytes:
        return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

    encoded_sig, payload = signed_request.split(".", 1)
    try:
        sig = _b64url(encoded_sig)
        data = _json.loads(_b64url(payload).decode("utf-8"))
    except (ValueError, TypeError) as exc:
        # Deliberately not `except Exception`: that is the construct that made
        # the refusal below unreachable. `binascii.Error`, `JSONDecodeError`
        # and `UnicodeDecodeError` are all `ValueError`, so this covers every
        # way the two decodes can fail without also covering `HTTPException`.
        _refuse(f"undecodable: {exc}")
        return {}

    expected = hmac.new(
        client_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(sig, expected):
        _refuse("signature mismatch")
        return {}

    if not isinstance(data, dict):
        _refuse("payload is not an object")
        return {}
    return data


async def _facebook_signed_request_from(request: Request, *, purpose: str) -> dict[str, Any]:
    """Pull `signed_request` from the form body, falling back to the query."""
    signed_request = ""
    try:
        form = await request.form()
        raw_signed = form.get("signed_request", "")
        # form.get() may hand back an UploadFile; a signed request is text.
        signed_request = raw_signed if isinstance(raw_signed, str) else ""
    except Exception:
        pass
    if not signed_request:
        signed_request = request.query_params.get("signed_request", "")
    return _facebook_signed_request(signed_request, purpose=purpose)


def _public_base_url() -> str:
    return os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca").rstrip("/")


def _deletion_code_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _iso(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _user_for_facebook(fb_user_id: str) -> dict | None:
    fb_user_id = str(fb_user_id or "").strip()
    if not fb_user_id:
        return None
    return UserStore.find_by_oauth_subject(fb_user_id)


def _unlink_facebook_user(fb_user_id: str) -> None:
    fb_user_id = str(fb_user_id or "").strip()
    if not fb_user_id:
        return
    UserStore.clear_oauth_subject(fb_user_id)


def _remember_confirmation(code: str, request_id: str | None, outcome: str) -> None:
    digest = _deletion_code_hash(code)
    UserStore.save_facebook_deletion_confirmation(digest, request_id, outcome)


def _confirmation_for_code(code: str) -> dict | None:
    digest = _deletion_code_hash(code)
    return UserStore.get_facebook_deletion_confirmation(digest)


def _remember_quietly(code: str, request_id: str | None, outcome: str) -> None:
    try:
        _remember_confirmation(code, request_id, outcome)
    except Exception:
        log.exception("Facebook deletion confirmation was not stored")


def _perform_facebook_deletion(fb_user_id: str) -> dict[str, str]:
    """Start durable deletion when this Facebook id matches an account.

    The confirmation code is the deletion status token when a request exists,
    so /delete-data can open that request without a session. A callback for an
    unknown id still gets a code. Nothing is deleted in that case.
    """
    code = secrets.token_urlsafe(32)
    try:
        user = _user_for_facebook(fb_user_id)
    except Exception:
        log.exception("Facebook deletion lookup failed")
        _remember_quietly(code, None, "unavailable")
        return {"code": code, "request_id": ""}

    if not user or not user.get("user_id") or not user.get("email"):
        _remember_quietly(code, None, "no_account")
        return {"code": code, "request_id": ""}

    try:
        from privacy_deletion import create_deletion_request

        customer_id = str(user.get("customer_id") or "").strip()
        receipt = create_deletion_request(
            user_id=str(user["user_id"]),
            email=str(user["email"]),
            customer_ids=[customer_id] if customer_id else [],
            idempotency_key=f"facebook-{fb_user_id}"[:128],
            requested_by="facebook-data-deletion",
            request_source="facebook_deletion",
        )
    except Exception:
        log.exception("Facebook deletion request failed")
        _remember_quietly(code, None, "unavailable")
        return {"code": code, "request_id": ""}

    code = receipt.status_token
    request_id = str(receipt.request_id)
    _remember_quietly(code, request_id, "started")
    return {"code": code, "request_id": request_id}


def _facebook_deletion_response(fb_user_id: str) -> dict[str, str]:
    from urllib.parse import quote

    base = _public_base_url()
    if not fb_user_id:
        code = secrets.token_urlsafe(32)
        _remember_quietly(code, None, "no_account")
        return {
            "url": f"{base}/delete-data?code={quote(code)}",
            "confirmation_code": code,
        }
    result = _perform_facebook_deletion(fb_user_id)
    code = result["code"]
    url = f"{base}/delete-data?code={quote(code)}"
    if result.get("request_id"):
        url += f"&request={quote(result['request_id'])}"
    return {"url": url, "confirmation_code": code}


def _public_deletion_body(request_id: str, code: str) -> dict[str, Any]:
    from privacy_deletion import (
        PrivacyDeletionAccessDenied,
        PrivacyDeletionNotFound,
        get_deletion_status,
    )

    try:
        status = get_deletion_status(request_id, status_token=code)
    except (PrivacyDeletionNotFound, PrivacyDeletionAccessDenied) as exc:
        raise HTTPException(404, "Deletion confirmation was not found") from exc
    return {
        "ok": True,
        "outcome": "started",
        "request_id": status["request_id"],
        "state": status["state"],
        "deadline_at": _iso(status.get("deadline_at")),
        "completed_at": _iso(status.get("completed_at")),
    }


@router.post("/api/auth/oauth/facebook/deauthorize", tags=["Auth"])
async def facebook_deauthorize(request: Request):
    """Facebook Deauthorize Callback.

    Called when a person removes Xcelsior from their Facebook account. This
    detaches the Facebook id. It does not delete the Xcelsior account. Data
    deletion is the separate callback.
    """
    log.info("Facebook deauthorize request received")
    data = await _facebook_signed_request_from(request, purpose="deauthorize")
    fb_user_id = str(data.get("user_id") or "").strip()
    if fb_user_id:
        try:
            _unlink_facebook_user(fb_user_id)
        except Exception:
            log.exception("Facebook deauthorize could not detach the account")
            raise HTTPException(500, "Facebook deauthorize could not be recorded") from None
    return {"status": "success", "action": "deauthorized"}


@router.post("/api/auth/oauth/facebook/delete-data", tags=["Auth"])
async def facebook_delete_data(request: Request):
    """Facebook Data Deletion Callback.

    Meta posts a signed_request here. The JSON response is the confirmation
    code and the public status page. https://xcelsior.ca/delete-data posts to
    this same handler.
    """
    log.info("Facebook data-deletion request received")
    data = await _facebook_signed_request_from(request, purpose="delete-data")
    fb_user_id = str(data.get("user_id") or "").strip()
    return _facebook_deletion_response(fb_user_id)


@router.get("/api/privacy/deletion-status", tags=["Auth"])
def api_privacy_deletion_status(
    request: Request,
    code: str = "",
    request_id: str = Query("", alias="request"),
):
    """Public status for a deletion confirmation code. No session required."""
    _check_auth_rate_limit(request)
    code = str(code or "").strip()
    request_id = str(request_id or "").strip()
    if not code or len(code) > 200 or len(request_id) > 80:
        raise HTTPException(400, "A confirmation code is required")
    if request_id:
        return _public_deletion_body(request_id, code)
    try:
        remembered = _confirmation_for_code(code)
    except Exception:
        log.exception("Deletion confirmation lookup failed")
        raise HTTPException(404, "Deletion confirmation was not found") from None
    if not remembered:
        raise HTTPException(404, "Deletion confirmation was not found")
    stored_request = str(remembered.get("request_id") or "").strip()
    if stored_request:
        return _public_deletion_body(stored_request, code)
    return {
        "ok": True,
        "outcome": remembered.get("outcome") or "no_account",
        "request_id": None,
        "state": None,
        "deadline_at": None,
        "completed_at": None,
    }


def _filter_auth_identity(user: dict, identity: dict) -> dict:
    """Filter public identity output without changing the authorization principal."""
    from routes._deps import _is_delegated_connector_token

    scopes = set(user.get("scopes") or [])
    if not _is_delegated_connector_token(user):
        return identity
    filtered = dict(identity)
    # The profile scope does not grant access to postal addresses or business identity.
    for key in (
        "address_line1",
        "address_line2",
        "city",
        "postal_code",
        "business_name",
        "gst_hst_number",
        *_BUSINESS_FACE_FIELDS,
        "business_logo_url",
        "business_logo_tile",
    ):
        filtered.pop(key, None)
    if "email" not in scopes:
        filtered.pop("email", None)
        filtered.pop("pending_email", None)
    return filtered


def _optional_person(request: Request) -> dict | None:
    """The signed-in person on a public route, or None (never an error)."""
    try:
        user = _get_current_user(request)
    except HTTPException:
        return None
    if not user or user.get("auth_type") in ("client_credentials", "master_token"):
        return None
    return user


@router.get("/api/auth/username/check", tags=["Auth"])
def api_auth_username_check(request: Request, u: str = Query("", max_length=64)):
    """Whether a username can be claimed, and free alternatives when it cannot.

    Public, for the sign-up form; rate-limited per address. Answers
    ``{available, canonical, reason, suggestions}`` where ``reason`` is null or
    one of ``length``, ``characters``, ``reserved``, ``taken``, ``cooldown``,
    and ``suggestions`` holds up to three handles nobody holds. A signed-in
    caller's own handle, and one they gave up that is still held for them,
    count as available to them.
    """
    allowed = _take_shared_rate_slot(
        _USERNAME_CHECK_NAMESPACE,
        _deps_get_real_client_ip(request),
        time.time(),
        limit=_USERNAME_CHECK_LIMIT,
        window_sec=_USERNAME_CHECK_WINDOW_SEC,
        buckets=_USERNAME_CHECK_BUCKETS,
        lock=_USERNAME_CHECK_LOCK,
    )
    if not allowed:
        raise HTTPException(429, "Too many checks. Please wait a moment.")
    person = _optional_person(request)
    user_id = str(person.get("user_id") or "") if person else ""
    result = UserStore.check_username(u, user_id or None)
    return {
        "available": bool(result["available"]),
        "canonical": result["canonical"],
        "reason": result["reason"],
        "suggestions": list(result["suggestions"])[: usernames.MAX_SUGGESTIONS],
    }


class UsernameUpdateRequest(BaseModel):
    username: str = Field(..., max_length=64)


@router.put("/api/auth/me/username", tags=["Auth"])
def api_auth_set_username(body: UsernameUpdateRequest, request: Request):
    """Claim a username, or change it.

    A change is allowed once every ``RENAME_COOLDOWN_DAYS`` days (a first claim
    is not a change). The handle given up keeps resolving to this account for
    ``HANDLE_HOLD_DAYS`` days and nobody else can take it; its old owner can
    take it back. Answers ``{ok, username, previous, can_rename_at}``; a refused
    handle answers 422 (shape) or 409 (``taken``, ``cooldown``) with the reason
    key in ``error.reason``.

    Only the person at their own first-party session may do it. The handle is
    the public name every profile link, review and message shows, and a change
    starts the cooldown, so a connector token (whatever scopes it carries) that
    renamed someone would leave them unable to change it back for a month.
    """
    from routes._deps import _is_interactive_human

    user = _require_user_grant(request)
    if not _is_interactive_human(user):
        raise HTTPException(
            403,
            {
                "error": {
                    "code": "person_required",
                    "message": "Only the person signed in to Xcelsior can change their username",
                }
            },
        )
    try:
        result = UserStore.set_username(str(user["user_id"]), body.username)
    except usernames.UsernameRefused as refused:
        raise _username_refusal(refused.reason, can_rename_at=refused.can_rename_at) from refused
    except LookupError as exc:
        raise HTTPException(404, "Account not found") from exc
    if result["previous"] != result["username"]:
        from routes._deps import append_user_audit_event

        append_user_audit_event(
            "user.username.changed",
            "user",
            str(user["user_id"]),
            user,
            data={"from": result["previous"], "to": result["username"]},
        )
    return {
        "ok": True,
        "username": result["username"],
        "previous": result["previous"],
        "username_changed_at": _iso(result["username_changed_at"]),
        "can_rename_at": _iso(result["can_rename_at"]),
    }


@router.get("/api/auth/me", tags=["Auth"])
def api_auth_me(request: Request):
    """Get the currently authenticated user's profile.

    Returns ``user: null`` when no session is present (HTTP 200) so public
    marketing pages can probe session state without console 401 noise.
    Invalid or machine credentials still return 401/403.
    """
    from routes._deps import _AUTH_COOKIE_NAME, _get_current_user, _is_delegated_connector_token

    auth = request.headers.get("authorization", "")
    bearer = auth[7:].strip() if auth.startswith("Bearer ") else ""
    cookie = request.cookies.get(_AUTH_COOKIE_NAME, "")
    if not bearer and not cookie:
        return {"ok": True, "user": None}

    user = _get_current_user(request)
    if not user:
        raise HTTPException(401, "Not authenticated")
    if user.get("auth_type") == "client_credentials":
        raise HTTPException(403, "Interactive user authentication required")
    if _is_delegated_connector_token(user) and not {"profile"} & set(user.get("scopes") or []):
        raise HTTPException(403, "Profile access requires the profile permission")

    email = user["email"]
    full_user = UserStore.get_user(email) or {}

    merged_user = {
        "user_id": user["user_id"],
        "email": email,
        "name": full_user.get("name", user.get("name", "")),
        "role": full_user.get("role", user.get("role", "submitter")),
        "is_admin": True if _is_platform_admin(full_user or user) else False,
        "customer_id": full_user.get("customer_id", ""),
        "provider_id": full_user.get("provider_id"),
        "country": full_user.get("country") or "",
        "province": full_user.get("province") or "",
        **{
            key: full_user.get(key) or ""
            for key in (
                "address_line1",
                "address_line2",
                "city",
                "postal_code",
                "account_type",
                "onboarding_intent",
            )
        },
        "business_name": full_user.get("business_name") or "",
        "gst_hst_number": full_user.get("gst_hst_number") or "",
        **_business_face(full_user, user["user_id"]),
        "team_id": full_user.get("team_id"),
        "oauth_provider": full_user.get("oauth_provider"),
        "created_at": full_user.get("created_at", 0),
        "auth_type": user.get("auth_type", "legacy_session"),
        "session_type": user.get("session_type", "browser"),
        # The public handle, when the change after this one is allowed (null:
        # now), and a prefill for an account that has not claimed one yet.
        "username": full_user.get("username") or None,
        "username_changed_at": _iso(full_user.get("username_changed_at")),
        "can_rename_at": _iso(
            usernames.can_rename_at(full_user.get("username"), full_user.get("username_changed_at"))
        ),
        "username_suggestion": _username_suggestion(full_user),
    }
    from host_metadata import profile_missing_fields

    merged_user["missing_profile_fields"] = profile_missing_fields(merged_user)
    merged_user["profile_complete"] = not merged_user["missing_profile_fields"]
    merged_user.update(_deps_team_context_for_user(merged_user))
    # An unconfirmed email change, so Settings can say where the link went
    # after a reload instead of offering the form again as if nothing were
    # pending. An expired one is not shown: its link no longer works.
    pending_email = full_user.get("pending_email") or ""
    if pending_email and float(full_user.get("email_change_expires") or 0) > time.time():
        merged_user["pending_email"] = pending_email
    avatar_url = None
    try:
        from user_avatars import avatar_public_url

        avatar_url = avatar_public_url(_parse_user_preferences(full_user), merged_user["user_id"])
    except Exception:
        pass
    if avatar_url:
        merged_user["avatar_url"] = avatar_url
    return {"ok": True, "user": _filter_auth_identity(user, merged_user)}


@router.get("/api/auth/introspect", tags=["Auth"], include_in_schema=False)
def api_auth_introspect(request: Request):
    """Validate any bearer token — interactive user OR machine/client_credentials —
    and return the principal. The MCP gateway uses this to authenticate agents,
    whose client_credentials tokens /api/auth/me intentionally rejects (403)."""
    from routes._deps import _get_current_user

    user = _get_current_user(request)
    if not user:
        raise HTTPException(401, "Invalid or expired token")
    identity = {
        "ok": True,
        "auth_type": user.get("auth_type"),
        "client_id": user.get("client_id"),
        "email": user.get("email"),
        "user_id": user.get("user_id"),
        "customer_id": user.get("customer_id"),
        "scopes": list(user.get("scopes") or []),
        "workspace_id": user.get("tenant_id")
        or user.get("workspace_customer_id")
        or user.get("customer_id"),
        "team_id": user.get("team_id"),
        "subject": user.get("user_id") or user.get("client_id"),
        "audience": user.get("audience"),
        "jti": user.get("jti"),
        "grant_type": user.get("grant_type"),
    }
    return _filter_auth_identity(user, identity)


def _sync_seller_address_from_account(email: str, body: ProfileUpdateRequest) -> None:
    """Keep the payout address equal to the account address.

    Provider onboarding collects the address once. Later edits update the
    seller record when one already exists.
    """
    watched = {"address_line1", "address_line2", "city", "postal_code", "country", "province"}
    if not (watched & body.model_fields_set):
        return
    record = UserStore.get_user(email) or {}
    provider_id = str(record.get("provider_id") or "").strip()
    line1 = str(record.get("address_line1") or "").strip()
    if not provider_id or not line1:
        return
    from stripe_connect import get_stripe_manager

    get_stripe_manager().sync_seller_address(
        provider_id,
        {
            "address_line1": line1,
            "address_line2": str(record.get("address_line2") or ""),
            "city": str(record.get("city") or ""),
            "province": str(record.get("province") or ""),
            "postal_code": str(record.get("postal_code") or ""),
            "country": str(record.get("country") or ""),
        },
    )


@router.patch("/api/auth/me", tags=["Auth"])
def api_auth_update_profile(body: ProfileUpdateRequest, request: Request):
    """Update the current user's profile fields."""
    user = _require_user_grant(request)
    _validate_profile_values(body, user)
    requested_role = None
    if body.role is not None:
        requested_role = body.role.strip().lower()
        if requested_role == "admin":
            raise HTTPException(403, "Platform admin access cannot be self-assigned")
        if requested_role not in VALID_ACCOUNT_ROLES:
            raise HTTPException(400, "Role must be submitter or provider")

    updates = {}
    if body.name is not None:
        updates["name"] = body.name
    if requested_role is not None:
        updates["role"] = requested_role
    if body.country is not None:
        updates["country"] = body.country
    if body.province is not None:
        updates["province"] = body.province
    updates.update(_business_profile_updates(body))
    updates.update(_account_profile_updates(body))
    if not updates:
        return {"ok": True, "message": "No changes"}
    UserStore.update_user(user["email"], updates)

    _sync_seller_address_from_account(user["email"], body)
    return {"ok": True, "message": "Profile updated"}


@router.post("/api/auth/me/avatar", tags=["Auth"])
async def api_auth_upload_avatar(request: Request, file: UploadFile = File(...)):
    """Upload a profile photo (JPEG, PNG, or WebP, max 2 MB)."""
    user = _require_user_grant(request)
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        from user_avatars import save_avatar

        avatar_key = save_avatar(user["user_id"], data, file.content_type)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, "Could not save avatar") from exc
    except Exception as exc:
        raise HTTPException(500, "Could not save avatar") from exc

    now = time.time()
    pref_patch = {"avatar_key": avatar_key, "avatar_updated_at": now}
    _merge_user_preferences(user["email"], pref_patch)
    return {
        "ok": True,
        "avatar_url": f"/api/auth/me/avatar?v={int(now)}",
    }


@router.get("/api/auth/me/avatar", tags=["Auth"])
def api_auth_get_avatar(request: Request):
    """Serve the authenticated user's profile photo."""
    user = _require_user_grant(request)

    # Primary store: Postgres (durable across redeploys).
    from db import AvatarStore

    rec = AvatarStore.get(user["user_id"])
    if rec:
        return Response(
            content=rec["data"],
            media_type=rec["content_type"],
            headers={"Cache-Control": "private, max-age=3600"},
        )

    from artifacts import StorageBackend, get_artifact_manager
    from user_avatars import legacy_avatar_file_for_user, local_avatar_path_for_key

    full_user = UserStore.get_user(user["email"])
    prefs = _parse_user_preferences(full_user or {})
    avatar_key = (prefs.get("avatar_key") or "").strip()

    if avatar_key:
        local_path = local_avatar_path_for_key(avatar_key)
        if local_path:
            media = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
            }.get(local_path.suffix.lower(), "application/octet-stream")
            return FileResponse(
                local_path,
                media_type=media,
                headers={"Cache-Control": "private, max-age=3600"},
            )

        mgr = get_artifact_manager()
        if mgr.primary.config.backend != StorageBackend.LOCAL:
            try:
                signed = mgr.primary.generate_download_url(avatar_key, expiry_sec=3600)
                return RedirectResponse(
                    signed["url"],
                    headers={"Cache-Control": "private, max-age=300"},
                )
            except Exception:
                raise HTTPException(404, "Avatar not found")

    path = legacy_avatar_file_for_user(user["user_id"])
    if not path:
        raise HTTPException(404, "Avatar not found")
    media = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=3600"})


def _business_account_or_409(user: dict) -> None:
    full_user = (UserStore.get_user(user["email"])) or {}
    if full_user.get("account_type") != "business":
        raise HTTPException(
            409,
            "A business logo needs a business account. Switch the account type to Business first.",
        )


_LOGO_HEADERS = {
    # Versioned by ?v= in the URL the API hands out, so a long private cache is safe.
    "Cache-Control": "private, max-age=86400, immutable",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'",
}


@router.post("/api/auth/me/business-logo", tags=["Auth"])
async def api_auth_upload_business_logo(request: Request, file: UploadFile = File(...)):
    """Upload the business logo (PNG, JPEG or WebP, max 2 MB).

    The image is re-encoded to a 512 px square before it is stored; a
    transparent logo stays transparent.
    """
    from business_profile import MAX_UPLOAD_BYTES, logo_url, process_logo
    from db import BusinessLogoStore

    # Decoding and re-encoding a large image takes long enough to stall every
    # other request on this worker, so it and the database calls run in a thread.
    user = await asyncio.to_thread(_require_user_grant, request)
    await asyncio.to_thread(_business_account_or_409, user)
    # One byte over the limit is enough to know, without reading a huge body.
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        logo = await asyncio.to_thread(process_logo, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    now = time.time()
    await asyncio.to_thread(
        BusinessLogoStore.put, user["user_id"], logo.content_type, logo.data, logo.tile, now
    )
    return {"ok": True, "business_logo_url": logo_url(now), "business_logo_tile": logo.tile}


@router.get("/api/auth/me/business-logo", tags=["Auth"])
def api_auth_get_business_logo(request: Request):
    """Serve the authenticated account's business logo."""
    from db import BusinessLogoStore

    user = _require_user_grant(request)
    rec = BusinessLogoStore.get(user["user_id"])
    if not rec:
        raise HTTPException(404, "No business logo")
    return Response(content=rec["data"], media_type=rec["content_type"], headers=_LOGO_HEADERS)


@router.delete("/api/auth/me/business-logo", tags=["Auth"])
def api_auth_delete_business_logo(request: Request):
    """Remove the business logo. Succeeds when there was none."""
    from db import BusinessLogoStore

    user = _require_user_grant(request)
    removed = BusinessLogoStore.delete(user["user_id"])
    return {"ok": True, "removed": removed}


@router.delete("/api/auth/me/avatar", tags=["Auth"])
def api_auth_delete_avatar(request: Request):
    """Remove the user's profile photo."""
    user = _require_user_grant(request)
    from user_avatars import delete_avatar_objects, delete_legacy_avatar_files

    full_user = UserStore.get_user(user["email"])
    prefs = _parse_user_preferences(full_user or {})
    avatar_key = (prefs.get("avatar_key") or "").strip() or None
    from db import AvatarStore

    AvatarStore.delete(user["user_id"])
    delete_avatar_objects(user["user_id"], avatar_key)
    delete_legacy_avatar_files(user["user_id"])
    prefs.pop("avatar_key", None)
    prefs.pop("avatar_updated_at", None)
    UserStore.update_user(user["email"], {"preferences": prefs})
    return {"ok": True}


def _oauth_refresh_record(refresh_token: str) -> dict | None:
    from db import OAuthStore
    from oauth_service import hash_token

    if not refresh_token:
        return None
    return OAuthStore.get_refresh_token(hash_token(refresh_token))


def _refresh_record_is_interactive(record: dict) -> bool:
    """Only the first-party browser session may be renewed here.

    A connector's refresh token is a delegation. Renewing it on this route
    minted an unscoped session. The token endpoint still rotates it.
    """
    return (
        str(record.get("session_type") or "") == "browser"
        and str(record.get("client_id") or "") == "xcelsior-web"
    )


@router.post("/api/auth/refresh", tags=["Auth"], deprecated=True)
def api_auth_refresh(request: Request):
    """Refresh an existing session token.

    Returns a new token with a fresh 30-day expiry.
    """
    from routes._deps import _person_is_present

    user = _get_current_user(request)
    if user and not _person_is_present(user):
        raise HTTPException(403, "Interactive session authentication required")

    refresh_token = _current_refresh_token(request, user)
    record = _oauth_refresh_record(refresh_token)
    if record is not None:
        if not _refresh_record_is_interactive(record):
            raise HTTPException(403, "Interactive session authentication required")
        try:
            token_bundle = rotate_refresh_token(refresh_token, request)
        except OAuthGrantError as exc:
            return _oauth_error_response(exc, deprecated_surface="/api/auth/refresh")

        refreshed_user = None
        email = str((user or {}).get("email", "")).strip()
        if email:
            refreshed_user = UserStore.get_user(email)
        refreshed_user = refreshed_user or user or {}
        return _build_auth_response(
            token_bundle,
            user=refreshed_user,
            deprecated_surface="/api/auth/refresh",
        )

    if not user:
        raise HTTPException(401, "Session expired or invalid")

    full_user = UserStore.get_user(user["email"]) or user

    # Invalidate old token (check header first, then cookie — same as logout)
    auth = request.headers.get("authorization", "")
    old_token = auth[7:] if auth.startswith("Bearer ") else ""
    if not old_token:
        old_token = request.cookies.get(_AUTH_COOKIE_NAME, "")
    UserStore.delete_session(old_token)

    session = _create_session(user["email"], full_user)
    body = {
        "ok": True,
        "access_token": session["token"],
        "token_type": "Bearer",
        "expires_in": SESSION_EXPIRY,
    }
    resp = JSONResponse(content=body)
    _set_auth_cookie(resp, session["token"])
    for key, value in build_deprecation_headers("/api/auth/refresh").items():
        resp.headers[key] = value
    return resp


@router.post("/api/auth/logout", tags=["Auth"])
def api_auth_logout(request: Request):
    """Logout — invalidate session and clear cookie."""
    user = _get_current_user(request)
    if user:
        auth_type = str(user.get("auth_type", ""))
        if auth_type in {"api_key", "client_credentials"}:
            raise HTTPException(403, "Interactive session authentication required")
        refresh_token = _current_refresh_token(request, user)
        if refresh_token:
            revoke_refresh_session(refresh_token)
        else:
            auth = request.headers.get("authorization", "")
            token = auth[7:] if auth.startswith("Bearer ") else ""
            if not token:
                token = request.cookies.get(_AUTH_COOKIE_NAME, "")
            if token:
                UserStore.delete_session(token)
                # The bearer that was presented, revoked exactly. Deleting the
                # session row does not reach it: an opaque access token resolves
                # from the auth cache alone.
                revoke_access_token(token)
    resp = JSONResponse(content={"ok": True})
    _clear_auth_cookie(resp)
    return resp


@router.delete("/api/auth/me", tags=["Auth"])
def api_auth_delete_account(request: Request):
    """Start the durable cross-store account deletion workflow."""
    from privacy_deletion import (
        PrivacyDeletionError,
        create_deletion_request,
    )

    user = _require_person_present(request)
    idempotency_key = request.headers.get("Idempotency-Key", "").strip()
    try:
        receipt = create_deletion_request(
            user_id=str(user.get("user_id") or ""),
            email=str(user.get("email") or ""),
            customer_ids=[str(user.get("customer_id") or "")],
            idempotency_key=idempotency_key,
            requested_by=str(user.get("user_id") or user.get("email") or ""),
            request_source="account_settings",
        )
    except PrivacyDeletionError as exc:
        raise HTTPException(428, str(exc)) from exc

    response = JSONResponse(
        status_code=202,
        content={
            "ok": True,
            "request_id": receipt.request_id,
            "state": receipt.state,
            "deadline_at": receipt.deadline_at.isoformat(),
            "status_token": receipt.status_token,
            "already_existed": receipt.already_existed,
            "message": (
                "Account deletion is in progress. Completion is reported only "
                "after every data store has recorded an outcome."
            ),
        },
    )
    _clear_auth_cookie(response)
    return response


@router.post("/api/keys/generate", tags=["Auth"], deprecated=True)
async def api_generate_api_key(request: Request):
    """API keys have been permanently disabled. Use OAuth 2.0 client_credentials."""
    raise HTTPException(
        410, "API keys are permanently disabled. Use OAuth 2.0: POST /api/oauth/clients"
    )


@router.get("/api/keys", tags=["Auth"], deprecated=True)
def api_list_keys(request: Request):
    """API keys have been permanently disabled. Use OAuth 2.0 client_credentials."""
    raise HTTPException(
        410, "API keys are permanently disabled. Use OAuth 2.0: POST /api/oauth/clients"
    )


@router.delete("/api/keys/{key_preview}", tags=["Auth"], deprecated=True)
def api_revoke_key(key_preview: str, request: Request):
    """API keys have been permanently disabled. Use OAuth 2.0 client_credentials."""
    raise HTTPException(
        410, "API keys are permanently disabled. Use OAuth 2.0: POST /api/oauth/clients"
    )


# ── Model: PasswordResetRequest ──


class PasswordResetRequest(BaseModel):
    """An email address or a username. ``email`` is the field's old name."""

    identifier: str = Field("", max_length=128)
    email: str = Field("", max_length=128)

    @property
    def account(self) -> str:
        return (self.identifier or self.email).strip()


#: The one answer to every reset request, whether or not an account matched.
_RESET_ANSWER = (
    "If an account matches, we've sent password reset instructions to its email address."
)


def _reset_recipient(user: dict, identifier: str) -> str | None:
    """Where a reset link for *user* may go: the account's own address, or nowhere.

    Never an address taken from the request. A request by username reaches
    only an address the account has verified, since a handle is public and the
    address behind an unverified account was never shown to be its owner's. A
    request that typed the address itself names the one it reaches.
    """
    address = str(user.get("email") or "").strip()
    if not address:
        return None
    if user.get("email_verified"):
        return address
    if _is_email_identifier(identifier) and identifier.strip().lower() == address.lower():
        return address
    return None


@router.post("/api/auth/password-reset", tags=["Auth"])
def api_auth_password_reset(req: PasswordResetRequest, request: Request):
    """Start a password reset for an email address or a username.

    Always answers the same, so it cannot be used to learn whether an account
    exists. When one matches, the link is mailed to that account's address
    (`_reset_recipient`), never to anything the request supplied.
    """
    _check_auth_rate_limit(request)
    reset_token = None
    user = _account_for_identifier(req.account) if req.account else None
    if user and _demo_account_refused(user, request):
        user = None  # off its whitelist the demo account is no account
    recipient = _reset_recipient(user, req.account) if user else None
    if user and recipient:
        reset_token = secrets.token_urlsafe(32)
        UserStore.update_user(
            str(user["email"]),
            {
                "reset_token": reset_token,
                "reset_token_expires": time.time() + 3600,
            },
        )
        base_url = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
        reset_url = f"{base_url}/reset-password?token={reset_token}"
        try:
            reset = account_emails.password_reset(greeting_name(user), reset_url)
            _send_team_email(
                to_email=recipient,
                subject=reset.subject,
                body_text=reset.text,
                cta_url=reset_url,
                cta_label="Choose a new password",
                html=reset.html,
            )
        except Exception as exc:
            # A failure here must not change the answer: that would tell the
            # caller an account matched.
            log.warning("password reset email failed for %s: %s", user.get("user_id"), exc)

    return {
        "ok": True,
        "message": _RESET_ANSWER,
        "reset_token": reset_token if os.environ.get("XCELSIOR_ENV") == "test" else None,
    }


# ── Model: PasswordResetConfirm ──


class PasswordResetConfirm(BaseModel):
    token: str
    new_password: str


@router.post("/api/auth/password-reset/confirm", tags=["Auth"])
def api_auth_password_reset_confirm(req: PasswordResetConfirm, request: Request):
    """Confirm password reset with token and set new password."""
    _check_auth_rate_limit(request)
    if len(req.new_password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")

    from db import auth_connection

    with auth_connection() as conn:
        row = conn.execute(
            "SELECT email, user_id, reset_token_expires FROM users WHERE reset_token = %s",
            (req.token,),
        ).fetchone()
        if not row or _demo_account_refused(row, request):
            raise HTTPException(400, "Invalid or expired reset token")
        if time.time() > (row["reset_token_expires"] or 0):
            raise HTTPException(400, "Reset token has expired")
        salt = secrets.token_hex(16)
        new_hash, _ = _hash_password(req.new_password, salt)
        conn.execute(
            "UPDATE users SET password_hash=%s, salt=%s, reset_token=NULL, reset_token_expires=NULL WHERE email=%s",
            (new_hash, salt, row["email"]),
        )
        # A reset is how someone takes their account back: every bearer issued
        # before it ends now, not when its 12-hour browser lifetime runs out.
        revoke_user_sessions(row["email"])
    # The link proved the mailbox and the password is new, so the attempts
    # counted against the old one no longer stand. Handles are public: without
    # this, anyone who spent an account's attempts kept its owner out after
    # the reset too, until the window ran out.
    _forget_login_attempts(str(row["user_id"] or ""))
    _keep_only_this_trusted_browser(request, str(row["user_id"] or ""))
    return {"ok": True, "message": "Password updated. Please log in again."}


def _keep_only_this_trusted_browser(request: Request, user_id: str) -> int:
    """After a new password, stop trusting every browser but the one that set it.

    A browser trusted by whoever knew the old password must not keep its own
    allowance of guesses once the password has changed. The one kept must pass
    the second factor again before it skips it.
    """
    if not user_id:
        return 0
    this_browser = trusted_browsers.recognise(_presented_trusted_browser(request), user_id)
    removed = trusted_browsers.remove_all(user_id, except_id=this_browser)
    trusted_browsers.forget_second_factor(user_id)
    return removed


# ── Model: ChangePasswordRequest ──


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@router.post("/api/auth/change-password", tags=["Auth"])
def api_auth_change_password(request: Request, req: ChangePasswordRequest):
    """Change password for the authenticated user."""
    user = _require_person_present(request)
    if len(req.new_password) < 8:
        raise HTTPException(400, "New password must be at least 8 characters")

    stored = UserStore.get_user(user["email"])
    if not stored:
        raise HTTPException(404, "User not found")
    expected, _ = _hash_password(req.current_password, stored.get("salt", ""))
    if not hmac.compare_digest(expected, stored.get("password_hash", "")):
        raise HTTPException(400, "Current password is incorrect")
    salt = secrets.token_hex(16)
    new_hash, _ = _hash_password(req.new_password, salt)
    UserStore.update_user(user["email"], {"password_hash": new_hash, "salt": salt})
    _keep_only_this_trusted_browser(
        request, str(stored.get("user_id") or user.get("user_id") or "")
    )
    # The password is the thing the other sessions were trusted with. Keep the
    # session that just changed it; drop every other session and its refresh token.
    current = str(user.get("session_token") or "")
    others = [token for token in UserStore.list_session_tokens(user["email"]) if token != current]
    revoke_sessions_or_raise(others)
    for token in others:
        UserStore.delete_session(token)

    return {"ok": True, "message": "Password changed successfully"}


# ── Model: VerifyEmailRequest ──


class VerifyEmailRequest(BaseModel):
    token: str


# ── Model: ResendVerificationRequest ──


class ResendVerificationRequest(BaseModel):
    email: str


@router.post("/api/auth/verify-email", tags=["Auth"])
def api_auth_verify_email(req: VerifyEmailRequest, request: Request):
    """Verify a user's email address with the token sent during registration."""
    _check_auth_rate_limit(request)
    from db import auth_connection

    with auth_connection() as conn:
        row = conn.execute(
            "SELECT email, email_verification_expires FROM users WHERE email_verification_token = %s",
            (req.token,),
        ).fetchone()
        if not row:
            raise HTTPException(400, "Invalid verification token")
        if time.time() > (row["email_verification_expires"] or 0):
            raise HTTPException(400, "Verification link has expired. Please request a new one.")
        conn.execute(
            "UPDATE users SET email_verified = 1, email_verification_token = NULL, email_verification_expires = NULL WHERE email = %s",
            (row["email"],),
        )
    email = row["email"]

    # Auto-login after verification
    user = UserStore.get_user(email)

    if not user:
        raise HTTPException(400, "User not found")

    token_bundle = issue_user_tokens(
        user, request, client_id="xcelsior-web", session_type="browser"
    )

    analytics.email_verified(user, request)

    # Send welcome email now that they're verified. Providers get a different
    # email that sets expectations "straight out" — the weekly uptime goal, how
    # scoring works, what reliability is worth, and the one thing that hurts the
    # whole network (dropping a job). Copy is derived from the real reputation
    # engine via provider_expectations, so it can never overstate the rewards.
    try:
        display_name = greeting_name(user)
        if user.get("role") == "provider":
            from provider_expectations import provider_welcome_paragraphs

            earn_url = "https://docs.xcelsior.ca/earn"
            welcome = account_emails.provider_welcome(
                display_name, provider_welcome_paragraphs(), earn_url
            )
            _send_team_email(
                email,
                welcome.subject,
                welcome.text,
                cta_url=earn_url,
                cta_label="See how you earn",
                html=welcome.html,
            )
        else:
            dashboard_url = f"{account_emails.site_root()}/dashboard"
            welcome = account_emails.welcome(display_name, dashboard_url)
            _send_team_email(
                email,
                welcome.subject,
                welcome.text,
                cta_url=dashboard_url,
                cta_label="Open your dashboard",
                html=welcome.html,
            )
    except Exception as e:
        log.debug("email notification send failed: %s", e)

    return _build_auth_response(token_bundle, user=user)


@router.post("/api/auth/resend-verification", tags=["Auth"])
def api_auth_resend_verification(req: ResendVerificationRequest, request: Request):
    """Resend the email verification link."""
    _check_auth_rate_limit(request)
    email = req.email.strip().lower()

    user = UserStore.get_user(email)

    if not user:
        # Don't reveal whether the email exists
        return {
            "ok": True,
            "message": "If that email is registered, a verification link has been sent.",
        }

    if user.get("email_verified"):
        return {"ok": True, "message": "Email is already verified."}

    verification_token = secrets.token_urlsafe(32)
    verification_expires = time.time() + 86400

    UserStore.update_user(
        email,
        {
            "email_verification_token": verification_token,
            "email_verification_expires": verification_expires,
        },
    )

    base_url = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
    verify_url = f"{base_url}/verify-email?token={verification_token}"
    try:
        verify = account_emails.verify_email(greeting_name(user), verify_url, new_account=False)
        _send_team_email(
            email,
            verify.subject,
            verify.text,
            cta_url=verify_url,
            cta_label="Confirm email",
            html=verify.html,
        )
    except Exception as e:
        # `log.warning`, not debug: production does not emit debug, so a user
        # got "check your email" while the failure left no trace anywhere. This
        # is a user-visible failure, not diagnostic detail.
        log.warning("verification email send failed for %s: %s", email, e)

    return {
        "ok": True,
        "message": "If that email is registered, a verification link has been sent.",
    }


# ── Profile + email change (self-service) ────────────────────────────────

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class EmailChangeRequest(BaseModel):
    new_email: str = Field(..., max_length=254)


class EmailChangeConfirmRequest(BaseModel):
    token: str = Field(..., max_length=128)


@router.put("/api/auth/me/profile", tags=["Auth"])
def api_auth_put_profile(body: ProfileUpdateRequest, request: Request):
    """Update the signed-in user's display name (and optional locale fields).

    Email is NOT changed here — that goes through the verified email-change flow.
    Neither is `role`; see the refusal below.

    Named distinctly from `api_auth_update_profile` (`PATCH /api/auth/me`),
    which it shadowed at module scope — two `def`s, one name, two different
    routes. Both routes worked, because the decorator had already captured each
    function object, but `routes.auth.api_auth_update_profile` resolved to
    whichever came last in the file, and the two behave differently on `role`.
    """
    user = _require_user_grant(request)
    _validate_profile_values(body, user)
    email = str(user.get("email") or "")
    # `ProfileUpdateRequest` carries `role`, and this route quietly dropped it:
    # a client sending {"role": "provider"} got `{"ok": true}` and an unchanged
    # role. Refusing points at the route that does honour it — and keeps role
    # assignment, which `PATCH /api/auth/me` guards against self-granted admin,
    # from acquiring a second and less careful entrance.
    if body.role is not None:
        raise HTTPException(
            400,
            "Role cannot be changed here; use PATCH /api/auth/me",
        )
    updates: dict = {}
    if body.name is not None:
        updates["name"] = body.name.strip()[:64]
    if body.country is not None:
        updates["country"] = body.country.strip()[:32]
    if body.province is not None:
        updates["province"] = body.province.strip()[:32]
    updates.update(_business_profile_updates(body))
    updates.update(_account_profile_updates(body))
    if not updates:
        return {"ok": True}
    UserStore.update_user(email, updates)
    return {"ok": True, **updates}


@router.post("/api/auth/me/email-change", tags=["Auth"])
def api_auth_email_change(body: EmailChangeRequest, request: Request):
    """Start a verified email change: emails a confirmation link to the NEW
    address. The account keeps its current email until the link is confirmed."""
    _check_auth_rate_limit(request)
    user = _require_person_present(request)
    from demo_account import is_demo_account

    if is_demo_account(user):
        # The whitelist that guards the demo account is keyed on its address.
        raise HTTPException(403, "The demo account's email address cannot be changed")
    current_email = user.get("email") or ""
    new_email = body.new_email.strip().lower()
    if not _EMAIL_RE.match(new_email):
        raise HTTPException(400, "Enter a valid email address")
    if new_email == current_email.lower():
        raise HTTPException(400, "That is already your email address")

    existing = UserStore.get_user(new_email)
    if existing:
        raise HTTPException(409, "That email is already registered to another account")

    token = secrets.token_urlsafe(32)
    expires = time.time() + 86400  # 24h
    change_fields = {
        "pending_email": new_email,
        "email_change_token": token,
        "email_change_expires": expires,
    }
    UserStore.update_user(current_email, change_fields)

    base_url = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
    confirm_url = f"{base_url}/verify-email-change?token={token}"
    try:
        confirm = account_emails.confirm_new_email(greeting_name(user), new_email, confirm_url)
        _send_team_email(
            new_email,
            confirm.subject,
            confirm.text,
            cta_url=confirm_url,
            cta_label="Confirm new email",
            require_delivery=True,
            html=confirm.html,
        )
    except Exception as e:
        # The page said "check your email" while nothing had been sent. Undo
        # this request (only this one: a newer request may have replaced it)
        # and say so.
        log.warning("email-change verification send failed: %s", e)
        from db import auth_connection

        with auth_connection() as conn:
            conn.execute(
                "UPDATE users SET pending_email = NULL, email_change_token = NULL, "
                "email_change_expires = NULL WHERE email = %s AND email_change_token = %s",
                (current_email, token),
            )
        raise HTTPException(503, "Could not send the verification email. Please try again.")

    return {
        "ok": True,
        "pending_email": new_email,
        "message": f"We sent a confirmation link to {new_email}.",
    }


@router.post("/api/auth/me/email-change/confirm", tags=["Auth"])
def api_auth_email_change_confirm(body: EmailChangeConfirmRequest, request: Request):
    """Confirm a pending email change via the token from the verification email.
    Works without an active session (the link may be opened from any device)."""
    _check_auth_rate_limit(request)
    token = body.token.strip()
    if not token:
        raise HTTPException(400, "Invalid confirmation link")

    try:
        old_email, new_email = UserStore.confirm_email_change(token)
    except ValueError as error:
        if str(error) == "Email already in use":
            raise HTTPException(409, "That email is now registered to another account")
        raise HTTPException(400, str(error))

    # In-app notification + confirmation email to the new address
    try:
        NotificationStore.create(
            new_email,
            "system",
            "Email address updated",
            f"Your account email was successfully changed to {new_email}.",
            {},
        )
    except Exception as e:
        log.debug("email-change notification failed: %s", e)
    name = ""
    try:
        name = greeting_name(UserStore.get_user(new_email))
        settings_url = f"{account_emails.site_root()}/dashboard/settings#profile"
        changed = account_emails.email_changed_to(name, new_email, settings_url)
        _send_team_email(
            new_email,
            changed.subject,
            changed.text,
            cta_url=settings_url,
            cta_label="Open settings",
            html=changed.html,
        )
    except Exception as e:
        log.debug("email-change confirmation send failed: %s", e)
    # The address the account just left hears about it too. Whoever holds a
    # session can request a change, so this is how the owner of the old
    # address learns of one they did not make.
    try:
        left = account_emails.email_changed_from(name, old_email, new_email)
        _send_team_email(
            old_email,
            left.subject,
            left.text,
            cta_url="mailto:support@xcelsior.ca",
            cta_label="Contact support",
            html=left.html,
        )
    except Exception as e:
        log.debug("email-change notice to the old address failed: %s", e)

    return {"ok": True, "email": new_email, "message": "Email address updated"}


@router.get("/api/auth/sessions", tags=["Auth"])
def api_auth_list_sessions(request: Request):
    """List active sessions for the current user."""
    user = _require_user_grant(request)
    current_token = _current_refresh_token(request, user)

    sessions = UserStore.list_user_sessions(user["email"])

    result = []
    for s in sessions:
        token = s["token"]
        result.append(
            {
                "token_prefix": token[:8],
                "is_current": token == current_token,
                "ip_address": s.get("ip_address", ""),
                "user_agent": s.get("user_agent", ""),
                "created_at": s.get("created_at"),
                "last_active": s.get("last_active"),
                "expires_at": s.get("expires_at"),
            }
        )

    return {"ok": True, "sessions": result}


@router.delete("/api/auth/sessions/{token_prefix}", tags=["Auth"])
def api_auth_revoke_session(token_prefix: str, request: Request):
    """Revoke a specific session by its token prefix."""
    user = _require_person_present(request)

    sessions = UserStore.list_user_sessions(user["email"])
    for s in sessions:
        if s["token"][:8] == token_prefix:
            revoke_refresh_session(s["token"])
            return {"ok": True, "message": "Session revoked"}

    raise HTTPException(404, "Session not found")


def _require_trusted_browser_person(request: Request) -> dict:
    """A person at a first-party session: refuses machines, API keys and connectors.

    Which browsers may skip the account-wide sign-in limit is the person's
    own call; no delegated credential lists or changes it.
    """
    from routes._deps import _is_interactive_human

    user = _require_user_grant(request)
    if not _is_interactive_human(user) or not user.get("user_id"):
        raise HTTPException(
            403,
            {
                "error": {
                    "code": "person_required",
                    "message": "Only the person signed in to Xcelsior can manage trusted browsers",
                }
            },
        )
    return user


@router.get("/api/auth/me/trusted-browsers", tags=["Auth"])
def api_auth_list_trusted_browsers(request: Request):
    """The browsers this account trusts, most recently used first."""
    user = _require_trusted_browser_person(request)
    user_id = str(user["user_id"])
    this_browser = trusted_browsers.recognise(_presented_trusted_browser(request), user_id)
    return {
        "ok": True,
        "browsers": [
            {
                "id": str(row["id"]),
                "label": row.get("label") or "",
                "created_at": _iso(row.get("created_at")),
                "last_used_at": _iso(row.get("last_used_at")),
                "current": str(row["id"]) == this_browser,
            }
            for row in trusted_browsers.list_for(user_id)
        ],
    }


@router.delete("/api/auth/me/trusted-browsers/{browser_id}", tags=["Auth"])
def api_auth_remove_trusted_browser(browser_id: str, request: Request, response: Response):
    """Stop trusting one browser. Its next failed sign-in counts against the account."""
    user = _require_trusted_browser_person(request)
    user_id = str(user["user_id"])
    this_browser = trusted_browsers.recognise(_presented_trusted_browser(request), user_id)
    if not trusted_browsers.remove(user_id, browser_id):
        raise HTTPException(404, "Trusted browser not found")
    if this_browser and this_browser == browser_id:
        response.delete_cookie(**_trusted_browser_cookie_kwargs())
    return {"ok": True}


@router.delete("/api/auth/me/trusted-browsers", tags=["Auth"])
def api_auth_remove_all_trusted_browsers(request: Request, response: Response):
    """Stop trusting every browser on the account, this one included."""
    user = _require_trusted_browser_person(request)
    removed = trusted_browsers.remove_all(str(user["user_id"]))
    if _presented_trusted_browser(request):
        response.delete_cookie(**_trusted_browser_cookie_kwargs())
    return {"ok": True, "removed": removed}


@router.get("/api/auth/me/data-export", tags=["Auth"])
def api_data_export(request: Request):
    """Export all personal data for the current user.

    Returns a JSON bundle of all user data: profile, jobs, billing,
    reputation, artifacts, and consent records.
    """
    user = _require_person_present(request)
    email = user["email"]
    customer_id = ""

    # Gather profile
    profile = UserStore.get_user(email) or {}
    customer_id = profile.get("customer_id", "")
    safe_profile = {k: v for k, v in profile.items() if k not in ("hashed_password", "password")}

    # Gather jobs
    all_jobs = list_jobs()
    user_jobs = [
        j for j in all_jobs if j.get("customer_id") == customer_id or j.get("submitted_by") == email
    ]

    # Gather billing
    billing_txns = []
    if customer_id:
        try:
            be = get_billing_engine()
            billing_txns = be.get_wallet_history(customer_id, limit=500)
        except Exception as e:
            log.debug("billing history fetch failed: %s", e)

    # Gather reputation
    rep_data = {}
    try:
        re = get_reputation_engine()
        rep_data = re.store.get_score(customer_id or email) or {}
    except Exception as e:
        log.debug("reputation data fetch failed: %s", e)

    export = {
        "exported_at": time.time(),
        "profile": safe_profile,
        "jobs": user_jobs[:200],
        "billing_transactions": billing_txns[:200],
        "reputation": rep_data,
        "total_jobs": len(user_jobs),
        "total_transactions": len(billing_txns),
    }
    return {"ok": True, "data_export": export}


@router.get("/api/users/me/preferences", tags=["Auth"])
def api_get_user_preferences(request: Request):
    """Get user preferences."""
    user = _require_user_grant(request)
    full_user = UserStore.get_user(user["email"]) or {}
    # Parse preferences JSONB (may be dict or JSON string)
    raw_prefs = full_user.get("preferences", {})
    if isinstance(raw_prefs, str):
        try:
            import json as _json

            raw_prefs = _json.loads(raw_prefs)
        except Exception as e:
            raw_prefs = {}
    prefs = raw_prefs if isinstance(raw_prefs, dict) else {}
    return {
        "ok": True,
        "notifications": bool(full_user.get("notifications_enabled", 1)),
        "receipt_emails": prefs.get("receipt_emails", True) is not False,
        # The "your GPU is free" email (hosts/gpu_free_emails.py), on unless
        # turned off; the in-app notice is sent either way.
        "gpu_free_emails": prefs.get(gpu_free_emails.PREFERENCE_KEY, True) is not False,
        "preferences": prefs,
    }


@router.put("/api/users/me/preferences", tags=["Auth"])
def api_set_user_preferences(request: Request, body: dict):
    """Update user preferences."""
    user = _require_user_grant(request)
    updates: dict = {}
    if "notifications" in body:
        updates["notifications_enabled"] = 1 if body["notifications"] else 0
    if "receipt_emails" in body:
        # A run's receipt by email when an instance finishes (default on).
        if not isinstance(body["receipt_emails"], bool):
            raise HTTPException(400, "receipt_emails must be true or false")
        body.setdefault("preferences", {})
        if isinstance(body["preferences"], dict):
            body["preferences"]["receipt_emails"] = body["receipt_emails"]
    if gpu_free_emails.PREFERENCE_KEY in body:
        # The email sent when a GPU the person asked to hear about is free.
        if not isinstance(body[gpu_free_emails.PREFERENCE_KEY], bool):
            raise HTTPException(400, "gpu_free_emails must be true or false")
        body.setdefault("preferences", {})
        if isinstance(body["preferences"], dict):
            body["preferences"][gpu_free_emails.PREFERENCE_KEY] = body[
                gpu_free_emails.PREFERENCE_KEY
            ]
    # Merge JSONB preferences (partial update)
    if "preferences" in body and isinstance(body["preferences"], dict):
        # Validate: only allow known preference keys
        allowed_pref_keys = {
            "onboarding",
            "ai_panel_open",
            "receipt_emails",
            gpu_free_emails.PREFERENCE_KEY,
        }
        incoming = body["preferences"]
        safe_prefs = {k: v for k, v in incoming.items() if k in allowed_pref_keys}
        if safe_prefs:
            # Merge with existing preferences
            existing_user = UserStore.get_user(user["email"]) or {}
            existing_prefs = existing_user.get("preferences", {})
            if isinstance(existing_prefs, str):
                try:
                    import json as _json

                    existing_prefs = _json.loads(existing_prefs)
                except Exception as e:
                    existing_prefs = {}
            if not isinstance(existing_prefs, dict):
                existing_prefs = {}
            merged = {**existing_prefs, **safe_prefs}
            updates["preferences"] = merged
    if updates:
        UserStore.update_user(user["email"], updates)
    return {"ok": True}


@router.put("/api/meta/consent", tags=["Auth"])
def api_set_ad_consent(request: Request, body: dict):
    """Save the cookie-banner marketing choice to the account.

    Payment webhooks and auto top-ups have no browser, so they read this to
    decide whether a Conversions API event may go out. Opting out also drops
    the stored click ids. Writes only when the choice changes.
    """
    user = _require_user_grant(request)
    marketing = body.get("marketing")
    source = body.get("source", "banner")
    if not isinstance(marketing, bool) or source not in ("banner", "settings"):
        raise HTTPException(422, "marketing must be true or false; source is banner or settings")
    email = user["email"]
    full_user = UserStore.get_user(email) or {}
    prefs = dict(_parse_user_preferences(full_user))
    current = prefs.get("ad_consent")
    unchanged = (
        isinstance(current, dict)
        and current.get("marketing") is marketing
        and (marketing or "meta_ads" not in prefs)
    )
    if unchanged:
        return {"ok": True, "marketing": marketing, "changed": False}
    prefs["ad_consent"] = {
        "marketing": marketing,
        "updated_at": time.time(),
        "source": source,
    }
    if not marketing:
        prefs.pop("meta_ads", None)
    UserStore.update_user(email, {"preferences": prefs})
    try:
        from meta_capi import forget_attribution

        forget_attribution(email)
    except Exception:
        log.debug("meta attribution cache reset skipped", exc_info=True)
    return {"ok": True, "marketing": marketing, "changed": True}


# ── OAuth Client Management ──────────────────────────────────────────


class OAuthClientUpdateRequest(BaseModel):
    client_name: str | None = None
    redirect_uris: list[str] | None = None
    grant_types: list[str] | None = None
    scopes: list[str] | None = None
    status: str | None = Field(None, pattern="^(active|disabled)$")


@router.patch("/api/oauth/clients/{client_id}", tags=["Auth"])
def api_update_oauth_client(client_id: str, body: OAuthClientUpdateRequest, request: Request):
    """Update an OAuth client's metadata (name, redirect URIs, scopes, status)."""
    user = _require_person_present(request)
    updates = body.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(400, "No fields to update")
    # Checked before the admin/non-admin split below, because both branches
    # write the scopes column.
    # No route-level scope check here any more: `OAuthStore.update_client*` enforce
    # delegation themselves (#16), so every writer inherits it instead of each route
    # remembering. Keeping both would be one rule in two places, which is precisely
    # what left this path unguarded when registration was fixed alone.
    from db import OAuthStore

    if _is_platform_admin(user):
        ok = OAuthStore.update_client(client_id, updates, None, actor=user)
    else:
        client = OAuthStore.get_client(client_id)
        if not client:
            raise HTTPException(404, "OAuth client not found or not permitted")
        _require_oauth_client_write(user, client)
        ok = OAuthStore.update_client_in_workspace(
            client_id,
            updates,
            workspace_customer_id=_oauth_workspace_customer_id(user),
            personal_customer_id=_canonical_owner_id(user),
            user_email=user["email"],
            actor=user,
        )
    if not ok:
        raise HTTPException(404, "OAuth client not found or not permitted")
    return {"ok": True}


@router.post("/api/oauth/clients/{client_id}/rotate-secret", tags=["Auth"])
def api_rotate_oauth_client_secret(client_id: str, request: Request):
    """Rotate an OAuth client's secret. Returns the new plaintext secret once."""
    user = _require_person_present(request)
    new_secret = base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("=")
    hash_, salt = hash_secret(new_secret)
    preview = f"{new_secret[:4]}...{new_secret[-4:]}"
    from db import OAuthStore

    if _is_platform_admin(user):
        ok = OAuthStore.rotate_client_secret(client_id, hash_, salt, preview, None)
    else:
        client = OAuthStore.get_client(client_id)
        if not client:
            raise HTTPException(404, "OAuth client not found or not permitted")
        _require_oauth_client_write(user, client)
        ok = OAuthStore.rotate_client_secret_in_workspace(
            client_id,
            hash_,
            salt,
            preview,
            workspace_customer_id=_oauth_workspace_customer_id(user),
            personal_customer_id=_canonical_owner_id(user),
            user_email=user["email"],
        )
    if not ok:
        raise HTTPException(404, "OAuth client not found or not permitted")
    return {
        "ok": True,
        "client_id": client_id,
        "client_secret": new_secret,
        "client_secret_preview": preview,
    }
