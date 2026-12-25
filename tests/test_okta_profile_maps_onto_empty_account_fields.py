"""Okta profile claims fill empty Xcelsior account fields and leave saved ones alone."""

from okta_signin import (
    OktaSignInError,
    client_secret_is_masked,
    display_name,
    email_uses_sso,
    empty_profile_updates,
    grants_admin,
    groups_of,
    mapped_account,
    preference_patch,
    sso_domains,
    subject_key,
    token_request,
)


def test_okta_name_falls_back_to_given_and_family_name():
    assert display_name({"given_name": "Ada", "family_name": "Lovelace"}) == "Ada Lovelace"


def test_okta_groups_are_kept_as_unique_names():
    assert groups_of({"groups": ["Xcelsior Users", "Xcelsior Users", "Xcelsior Admins"]}) == [
        "Xcelsior Users",
        "Xcelsior Admins",
    ]


def test_okta_subject_is_prefixed_so_it_cannot_collide_with_another_provider():
    assert subject_key("00u123") == "okta:00u123"


def test_okta_address_maps_only_when_the_country_and_province_are_real():
    mapped = mapped_account(
        {
            "sub": "00u123",
            "email": "ada@example.test",
            "address": {"country": "CA", "region": "ON", "locality": "London"},
        }
    )
    assert mapped["country"] == "CA"
    assert mapped["province"] == "ON"
    assert mapped["city"] == "London"


def test_okta_does_not_overwrite_a_saved_xcelsior_profile():
    mapped = mapped_account(
        {
            "sub": "00u123",
            "name": "Okta Name",
            "address": {"country": "CA", "region": "ON"},
        }
    )
    updates = empty_profile_updates(
        {"name": "Saved Name", "country": "US", "province": "NY"},
        mapped,
    )
    assert updates == {}


def test_okta_admin_group_is_off_until_named(monkeypatch):
    monkeypatch.delenv("OKTA_ADMIN_GROUP", raising=False)
    assert grants_admin(["Xcelsior Admins"]) is False
    monkeypatch.setenv("OKTA_ADMIN_GROUP", "Xcelsior Admins")
    assert grants_admin(["Xcelsior Admins"]) is True


def test_a_masked_okta_client_secret_is_refused():
    assert client_secret_is_masked("K6b***************************9") is True
    assert client_secret_is_masked("real-secret-value") is False
    try:
        token_request(
            client_id="client",
            client_secret="K6b***************************9",
            code="code",
            redirect_uri="https://xcelsior.ca/api/auth/oauth/okta/callback",
            code_verifier="verifier",
        )
    except OktaSignInError:
        return
    raise AssertionError("a masked Okta client secret was accepted")


def test_okta_sso_domains_match_the_email_domain(monkeypatch):
    monkeypatch.setenv("OKTA_SSO_DOMAINS", "xcelsior.ca, Example.COM")
    assert sso_domains() == ["xcelsior.ca", "example.com"]
    assert email_uses_sso("ada@xcelsior.ca") is True
    assert email_uses_sso("ada@other.test") is False
    assert email_uses_sso("kestrel") is False


def test_okta_preferences_keep_groups_locale_and_picture():
    prefs = preference_patch(
        {
            "groups": ["Xcelsior Users"],
            "locale": "en_CA",
            "zoneinfo": "America/Toronto",
            "picture": "https://example.okta.com/photo.png",
        }
    )
    assert prefs["okta_groups"] == ["Xcelsior Users"]
    assert prefs["okta_locale"] == "en_CA"
    assert prefs["okta_zoneinfo"] == "America/Toronto"
    assert prefs["okta_picture"] == "https://example.okta.com/photo.png"
