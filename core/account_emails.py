"""What the account, security and team emails say.

Each function returns the finished message (subject, plain text, HTML) drawn
by ``email_brand.compose``; the routes decide who gets it and when. The words
live here so they can be read, previewed and tested without a request.
"""

from __future__ import annotations

import os

from email_brand import Email, RenderedEmail, compose, greeting

SUPPORT = "support@xcelsior.ca"


def site_root() -> str:
    return os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca").rstrip("/")


def _links(root: str) -> tuple[tuple[str, str], ...]:
    return (("Privacy", f"{root}/privacy"), ("Terms", f"{root}/terms"))


def _account(
    *,
    subject: str,
    preview: str,
    headline: str,
    name: str | None,
    lead: tuple[str, ...],
    action: tuple[str, str] | None,
    details: tuple[tuple[str, str], ...] = (),
    notes: tuple[str, ...] = (),
    show_link: bool = False,
    reason: str = "",
    kicker: str = "",
    kind: str = "account",
    root: str | None = None,
) -> RenderedEmail:
    root = root or site_root()
    return compose(
        Email(
            kind=kind,
            subject=subject,
            preview=preview,
            headline=headline,
            greeting=greeting(name),
            lead=lead,
            details=details,
            action=action,
            show_link=show_link,
            notes=notes,
            reason=reason,
            footer_links=_links(root),
            kicker=kicker,
        ),
        root,
    )


def verify_email(name: str | None, url: str, *, new_account: bool = True) -> RenderedEmail:
    """The link that proves the address. ``new_account`` is the sign-up; else a resend."""
    lead = (
        (
            "Thanks for signing up for Xcelsior. Confirm this is your email address "
            "and your account is ready to use.",
        )
        if new_account
        else ("Here's a fresh link to confirm your email address for Xcelsior.",)
    )
    return _account(
        subject="Confirm your email address",
        preview="One click and your Xcelsior account is ready.",
        headline="Confirm your email",
        name=name,
        lead=lead,
        details=(("Link works for", "24 hours"),),
        action=("Confirm email", url),
        show_link=True,
        notes=("If you didn't create an Xcelsior account, you can ignore this email.",),
        reason="You're getting this because this address was used to sign up for Xcelsior.",
    )


def password_reset(name: str | None, url: str) -> RenderedEmail:
    return _account(
        subject="Reset your Xcelsior password",
        preview="Choose a new password with the link inside. It works for one hour.",
        headline="Reset your password",
        name=name,
        lead=(
            "We got a request to reset the password on your Xcelsior account. "
            "Choose a new one with the button below.",
        ),
        details=(("Link works for", "1 hour"),),
        action=("Choose a new password", url),
        show_link=True,
        notes=("If you didn't ask for this, ignore this email. Your password stays the same.",),
        reason="You're getting this because a password reset was requested for your account.",
        kicker="Security",
    )


def confirm_new_email(name: str | None, new_email: str, url: str) -> RenderedEmail:
    return _account(
        subject="Confirm your new email address",
        preview="Confirm it and your account moves to this address.",
        headline="Confirm your new email",
        name=name,
        lead=(
            "You asked to move your Xcelsior account to this address. Confirm it and "
            "we'll switch everything over. Until then, your account keeps using your "
            "current email.",
        ),
        details=(("New email", new_email), ("Link works for", "24 hours")),
        action=("Confirm new email", url),
        show_link=True,
        notes=("If you didn't ask for this, ignore this email and nothing will change.",),
        reason="You're getting this because this address was entered on an Xcelsior account.",
        kicker="Security",
    )


def email_changed_to(name: str | None, new_email: str, settings_url: str) -> RenderedEmail:
    """To the address the account just moved to."""
    return _account(
        subject="Your email address was changed",
        preview="Your Xcelsior account now uses this address.",
        headline="Your email is updated",
        name=name,
        lead=("Your Xcelsior account now uses this email address for sign-in and receipts.",),
        details=(("Email", new_email),),
        action=("Open settings", settings_url),
        notes=(f"If you didn't make this change, write to {SUPPORT} right away.",),
        reason="You're getting this because the email on your Xcelsior account changed.",
        kicker="Security",
    )


def email_changed_from(name: str | None, old_email: str, new_email: str) -> RenderedEmail:
    """To the address the account just left: how its owner learns of a change."""
    return _account(
        subject="Your email address was changed",
        preview="If that was you, there's nothing to do.",
        headline="Your email was changed",
        name=name,
        lead=(
            "The email on your Xcelsior account was changed. If that was you, there's "
            "nothing to do.",
        ),
        details=(("Old email", old_email), ("New email", new_email)),
        action=("Contact support", f"mailto:{SUPPORT}"),
        notes=(
            f"If you didn't make this change, reply to this email or write to {SUPPORT} "
            "so we can secure your account.",
        ),
        reason="You're getting this because this address was on the account when it changed.",
        kicker="Security",
    )


def welcome(name: str | None, dashboard_url: str) -> RenderedEmail:
    return _account(
        subject="Welcome to Xcelsior",
        preview="Your account is ready. Here's where to start.",
        headline="You're all set",
        name=name,
        lead=(
            "Your email is confirmed and your account is ready. Browse live GPU "
            "capacity, launch an instance in a few clicks, and pay only for the "
            "seconds you use.",
        ),
        action=("Open your dashboard", dashboard_url),
        notes=(
            "We're in early access, so if you run into anything or have a question, "
            "just reply to this email. We'd love to hear from you.",
        ),
        reason="You're getting this because you created an Xcelsior account.",
        kicker="Welcome",
    )


def provider_welcome(name: str | None, paragraphs: tuple[str, ...], earn_url: str) -> RenderedEmail:
    """The host welcome; its paragraphs come from ``provider_expectations``."""
    return _account(
        subject="Welcome to Xcelsior: here's how you earn",
        preview="What we expect from a host, and how you get paid more for it.",
        headline="Here's how you earn",
        name=name,
        lead=paragraphs,
        action=("See how you earn", earn_url),
        reason="You're getting this because you signed up to host GPUs on Xcelsior.",
        kicker="Welcome, host",
        kind="host",
    )


def team_added(name: str | None, team: str, role: str, url: str) -> RenderedEmail:
    return _account(
        subject=f"You've joined {team} on Xcelsior",
        preview=f"You're now a {role} on {team}.",
        headline=f"You're on {team}",
        name=name,
        lead=(
            f"You've been added to {team} on Xcelsior. You can now share billing and "
            "manage GPU instances with your team.",
        ),
        details=(("Team", team), ("Role", role.capitalize())),
        action=("View your team", url),
        reason="You're getting this because a team admin added you on Xcelsior.",
        kicker="Teams",
    )


def team_invited(inviter: str, team: str, role: str, url: str) -> RenderedEmail:
    return _account(
        subject=f"{inviter} invited you to {team} on Xcelsior",
        preview="Create your account to accept. The invitation works for 7 days.",
        headline=f"Join {team} on Xcelsior",
        name=None,
        lead=(
            f"{inviter} invited you to join {team} on Xcelsior, the GPU compute "
            "marketplace. Create your account to accept.",
        ),
        details=(("Team", team), ("Role", role.capitalize()), ("Invitation works for", "7 days")),
        action=("Accept invitation", url),
        show_link=True,
        notes=("If you weren't expecting this, you can ignore it.",),
        reason="You're getting this because someone on Xcelsior invited this address.",
        kicker="Teams",
    )


def team_removed(name: str | None, team: str, url: str) -> RenderedEmail:
    return _account(
        subject=f"You're no longer on {team}",
        preview="Your own Xcelsior account is unchanged.",
        headline=f"You're no longer on {team}",
        name=name,
        lead=(
            f"Your Xcelsior account is no longer a member of {team}. Your own account "
            "is unchanged.",
        ),
        details=(("Team", team),),
        action=("Open your dashboard", url),
        notes=("If you think this is a mistake, contact the team's owner.",),
        reason="You're getting this because your team membership changed.",
        kicker="Teams",
    )


def plain_notice(subject: str, body_text: str, action: tuple[str, str] | None) -> RenderedEmail:
    """Any other account notice: its own words, in the same layout."""
    paragraphs = tuple(p.strip() for p in body_text.strip().split("\n\n") if p.strip())
    hello = paragraphs[0] if paragraphs and paragraphs[0].startswith("Hi") else ""
    return compose(
        Email(
            kind="account",
            subject=subject,
            preview=paragraphs[1 if hello else 0] if paragraphs else subject,
            headline=subject,
            greeting=hello or greeting(None),
            lead=paragraphs[1:] if hello else paragraphs,
            action=action,
            footer_links=_links(site_root()),
        ),
        site_root(),
    )
