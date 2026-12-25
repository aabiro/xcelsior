"""Okta OpenID Connect helpers for Xcelsior website sign-in.

The website uses one Okta org, named by OKTA_ISSUER. These helpers build the
PKCE challenge, exchange the code with HTTP Basic, check the ID token, and
map Okta profile and group claims onto a Xcelsior account.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
from typing import Any

import jwt
from jwt import PyJWKSet


class OktaSignInError(Exception):
    """The Okta response cannot be trusted, so sign-in stops."""


def pkce_pair() -> tuple[str, str]:
    """Return a PKCE verifier and its S256 challenge."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def new_nonce() -> str:
    return secrets.token_urlsafe(32)


def authorization_params(code_challenge: str, nonce: str) -> dict[str, str]:
    return {
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "nonce": nonce,
        "prompt": "login",
    }


def client_secret_is_masked(secret: str) -> bool:
    """Okta's list-secrets API hides the real value behind asterisks."""
    value = str(secret or "")
    return value.count("*") >= 8


def token_request(
    *,
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
) -> dict[str, Any]:
    """Okta's Sign Up Agent expects the client secret as HTTP Basic."""
    if not client_secret or client_secret_is_masked(client_secret):
        raise OktaSignInError("Okta client secret is missing or masked")
    basic = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
    return {
        "data": {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
        "headers": {
            "Accept": "application/json",
            "Authorization": f"Basic {basic}",
        },
    }


def jwks_url(issuer: str) -> str:
    return f"{issuer.rstrip('/')}/v1/keys"


def validate_id_token(
    id_token: str,
    *,
    issuer: str,
    client_id: str,
    nonce: str,
    jwks: dict[str, Any],
) -> dict[str, Any]:
    """Check signature, issuer, audience, expiry, and nonce."""
    if not id_token or not nonce:
        raise OktaSignInError("Okta ID token or nonce is missing")
    try:
        key_set = PyJWKSet.from_dict(jwks)
        header = jwt.get_unverified_header(id_token)
        kid = str(header.get("kid") or "")
        signing_key = None
        for key in key_set.keys:
            if not kid or key.key_id == kid:
                signing_key = key.key
                if kid:
                    break
        if signing_key is None:
            raise OktaSignInError("Okta ID token key is unknown")
        claims = jwt.decode(
            id_token,
            signing_key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=issuer.rstrip("/"),
        )
    except OktaSignInError:
        raise
    except Exception as exc:
        raise OktaSignInError("Okta ID token did not validate") from exc
    if str(claims.get("nonce") or "") != nonce:
        raise OktaSignInError("Okta ID token nonce does not match")
    if not str(claims.get("sub") or "").strip():
        raise OktaSignInError("Okta ID token has no subject")
    return claims


def merge_profile(id_claims: dict[str, Any], userinfo: dict[str, Any]) -> dict[str, Any]:
    """Userinfo wins on overlap. The ID token supplies anything userinfo omitted."""
    merged = dict(id_claims)
    merged.update({k: v for k, v in userinfo.items() if v not in (None, "")})
    return merged


def subject_key(sub: str) -> str:
    value = str(sub or "").strip()
    if not value:
        raise OktaSignInError("Okta subject is missing")
    return f"okta:{value}"


def _text(value: Any) -> str:
    return str(value or "").strip()


def display_name(profile: dict[str, Any]) -> str:
    name = _text(profile.get("name"))
    if name:
        return name
    parts = [_text(profile.get("given_name")), _text(profile.get("family_name"))]
    joined = " ".join(part for part in parts if part)
    if joined:
        return joined
    return _text(profile.get("preferred_username"))


def groups_of(profile: dict[str, Any]) -> list[str]:
    raw = profile.get("groups")
    if isinstance(raw, str):
        names = [raw]
    elif isinstance(raw, (list, tuple)):
        names = list(raw)
    else:
        names = []
    cleaned = []
    for name in names:
        text = _text(name)
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _address(profile: dict[str, Any]) -> dict[str, str]:
    raw = profile.get("address")
    address = raw if isinstance(raw, dict) else {}
    country = _text(address.get("country") or profile.get("countryCode")).upper()
    province = _text(address.get("region") or profile.get("state"))
    city = _text(address.get("locality") or profile.get("city"))
    line1 = _text(address.get("street_address") or profile.get("streetAddress"))
    postal = _text(address.get("postal_code") or profile.get("zipCode"))
    mapped = {
        "country": country,
        "province": province,
        "city": city,
        "address_line1": line1,
        "postal_code": postal,
    }
    if country:
        try:
            from host_metadata import require_address_location

            checked = require_address_location(country, province)
            mapped["country"] = checked["country"]
            mapped["province"] = checked["province"]
        except Exception:
            mapped["country"] = ""
            mapped["province"] = ""
    return mapped


def mapped_account(profile: dict[str, Any]) -> dict[str, Any]:
    """Fields Xcelsior can take from an Okta profile without inventing any."""
    address = _address(profile)
    return {
        "email": _text(profile.get("email")),
        "name": display_name(profile),
        "subject": subject_key(_text(profile.get("sub"))),
        "preferred_username": _text(profile.get("preferred_username"))[:64],
        "groups": groups_of(profile),
        "locale": _text(profile.get("locale")),
        "zoneinfo": _text(profile.get("zoneinfo")),
        "picture": _text(profile.get("picture")),
        **address,
    }


def preference_patch(
    mapped: dict[str, Any], existing: dict[str, Any] | None = None
) -> dict[str, Any]:
    prefs = dict(existing or {})
    if mapped.get("groups"):
        prefs["okta_groups"] = list(mapped["groups"])
    for key in ("locale", "zoneinfo", "picture"):
        value = _text(mapped.get(key))
        if value:
            prefs[f"okta_{key}"] = value
    return prefs


def empty_profile_updates(user: dict[str, Any], mapped: dict[str, Any]) -> dict[str, Any]:
    """Copy Okta profile fields only onto blanks, so a saved Xcelsior profile stays."""
    updates: dict[str, Any] = {}
    if mapped.get("name") and not _text(user.get("name")):
        updates["name"] = mapped["name"]
    for field in ("country", "province", "city", "address_line1", "postal_code"):
        value = _text(mapped.get(field))
        if value and not _text(user.get(field)):
            updates[field] = value
    return updates


def admin_group() -> str:
    return os.environ.get("OKTA_ADMIN_GROUP", "").strip()


def grants_admin(groups: list[str]) -> bool:
    wanted = admin_group()
    return bool(wanted) and wanted in groups


def sso_domains() -> list[str]:
    """Email domains that sign in through Okta instead of a password."""
    raw = os.environ.get("OKTA_SSO_DOMAINS", "")
    domains = []
    for part in raw.split(","):
        domain = part.strip().lower().lstrip("@")
        if domain and domain not in domains:
            domains.append(domain)
    return domains


def email_domain(value: str) -> str:
    text = str(value or "").strip().lower()
    if "@" not in text:
        return ""
    return text.rsplit("@", 1)[-1]


def email_uses_sso(value: str, domains: list[str] | None = None) -> bool:
    domain = email_domain(value)
    return bool(domain) and domain in (domains if domains is not None else sso_domains())
