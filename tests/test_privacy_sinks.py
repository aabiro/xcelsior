"""Concrete privacy sink behavior against the migrated PostgreSQL schema."""

from __future__ import annotations

import time
import uuid

import pytest

from privacy_deletion import (
    _REQUEST_COLUMNS,
    _row_mapping,
    create_deletion_request,
)
from privacy_sinks import (
    delete_authoritative_subject,
    delete_retrieval_subject,
    verify_subject_absence,
)

try:
    from db import UserStore, _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _conn:
        _has_schema = (
            _conn.execute("SELECT to_regclass('privacy_deletion_requests')").fetchone()[0]
            is not None
        )
except Exception as _exc:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"privacy sink database unavailable: {_exc}")
    _pool = None
else:
    if not _has_schema:  # pragma: no cover
        pytestmark = pytest.mark.skip("privacy schema missing; upgrade to >= 081")


@pytest.fixture
def subject(monkeypatch):
    monkeypatch.setenv(
        "XCELSIOR_PRIVACY_REFERENCE_SECRET",
        "sink-test-privacy-reference-secret-with-enough-entropy",
    )
    suffix = uuid.uuid4().hex
    user_id = f"privacy-sink-user-{suffix}"
    email = f"privacy-sink-{suffix}@example.test"
    customer_id = f"privacy-sink-customer-{suffix}"
    UserStore.create_user(
        {
            "user_id": user_id,
            "email": email,
            "customer_id": customer_id,
            "name": "Sensitive Name",
            "password_hash": "sensitive-password-hash",
            "salt": "sensitive-salt",
            "role": "submitter",
        }
    )
    receipt = create_deletion_request(
        user_id=user_id,
        email=email,
        customer_ids=[customer_id],
        idempotency_key=f"privacy-sink-test-{suffix}",
        requested_by=user_id,
    )
    with _pool.connection() as conn:
        request = _row_mapping(
            conn.execute(
                """
                SELECT * FROM privacy_deletion_requests
                 WHERE request_id = %s
                """,
                (receipt.request_id,),
            ).fetchone(),
            _REQUEST_COLUMNS,
        )
        conn.rollback()

    context = {
        "user_id": user_id,
        "email": email,
        "customer_id": customer_id,
        "request": request,
        "receipt": receipt,
    }
    yield context

    with _pool.connection() as conn:
        conn.execute(
            """
            DELETE FROM chat_feedback
             WHERE message_id IN (
                 SELECT m.id::text
                   FROM chat_messages m
                   JOIN chat_conversations c
                     ON c.conversation_id = m.conversation_id
                  WHERE c.user_id = %s
             )
            """,
            (user_id,),
        )
        conn.execute(
            """
            DELETE FROM chat_messages
             WHERE conversation_id IN (
                 SELECT conversation_id FROM chat_conversations
                  WHERE user_id = %s
             )
            """,
            (user_id,),
        )
        conn.execute("DELETE FROM chat_conversations WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM ai_confirmations WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM ai_conversations WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM business_logos WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM casl_consent WHERE user_id = %s", (user_id,))
        conn.execute(
            "DELETE FROM consent_records WHERE entity_id = ANY(%s)",
            ([user_id, email, customer_id],),
        )
        conn.execute(
            "DELETE FROM retention_records WHERE entity_id IN (%s, %s, %s)",
            (user_id, email, request["subject_reference_hash"]),
        )
        conn.execute("DELETE FROM user_encryption_keys WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM wallet_holds WHERE customer_id = %s", (customer_id,))
        # The wallet and its ledger rows stay: the ledger is append-only, a
        # wallet with ledger rows is part of that record, and the customer id
        # is new each run.
        conn.execute("DELETE FROM payment_intents WHERE customer_id = %s", (customer_id,))
        conn.execute("DELETE FROM invoices WHERE customer_id = %s", (customer_id,))
        conn.execute(
            "DELETE FROM privacy_deletion_sink_status WHERE request_id = %s",
            (receipt.request_id,),
        )
        conn.execute(
            "DELETE FROM privacy_deletion_requests WHERE request_id = %s",
            (receipt.request_id,),
        )
        conn.execute(
            """
            DELETE FROM outbox_events
             WHERE aggregate_type = 'privacy_deletion'
               AND aggregate_id = %s
            """,
            (receipt.request_id,),
        )
        conn.execute("DELETE FROM users WHERE user_id = %s", (user_id,))
        conn.commit()


def test_authority_revokes_access_anonymizes_identity_and_retains_finance(subject):
    from billing import get_billing_engine

    user_id = subject["user_id"]
    email = subject["email"]
    customer_id = subject["customer_id"]
    UserStore.create_session(
        {
            "token": f"privacy-session-{uuid.uuid4().hex}",
            "email": email,
            "user_id": user_id,
            "role": "submitter",
            "name": "Sensitive Name",
            "created_at": time.time(),
            "expires_at": time.time() + 3_600,
        }
    )
    with _pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO casl_consent (
                consent_id, user_id, tenant_id, consent_type, purpose,
                granted_at, expires_at, withdrawn_at, source, ip_address, active
            ) VALUES (
                %s, %s, %s, 'express', 'newsletter', to_timestamp(%s),
                NULL, NULL, 'test', '203.0.113.10', true
            )
            """,
            (f"consent-{uuid.uuid4().hex}", user_id, user_id, time.time()),
        )
        conn.execute(
            """
            INSERT INTO user_encryption_keys (user_id, tenant_id, fernet_key)
            VALUES (%s, %s, 'test-fernet-key')
            """,
            (user_id, user_id),
        )
        conn.commit()
    from db import BusinessLogoStore

    BusinessLogoStore.put(user_id, "image/png", b"\x89PNG\r\n\x1a\nlogo", "light", time.time())
    UserStore.update_user(
        email,
        {
            "business_display_name": "Sensitive Studio",
            "business_website": "https://sensitive.example",
            "business_tagline": "Identifying tagline",
        },
    )
    get_billing_engine().deposit(
        customer_id,
        10,
        description="privacy retention fixture",
        idempotency_key=f"privacy-deposit-{uuid.uuid4().hex}",
    )

    outcome = delete_authoritative_subject(subject["request"], {})
    assert outcome.status == "completed"
    assert outcome.evidence["identity_anonymized"] is True
    assert outcome.evidence["finance_records"].startswith("retained")

    with _pool.connection() as conn:
        user = conn.execute(
            """
            SELECT email, name, provider_id, notifications_enabled,
                   email_verified, is_admin, business_display_name,
                   business_website, business_tagline
              FROM users WHERE user_id = %s
            """,
            (user_id,),
        ).fetchone()
        sessions = conn.execute(
            "SELECT count(*) FROM sessions WHERE user_id = %s", (user_id,)
        ).fetchone()[0]
        logos = conn.execute(
            "SELECT count(*) FROM business_logos WHERE user_id = %s", (user_id,)
        ).fetchone()[0]
        consents = conn.execute(
            "SELECT count(*) FROM casl_consent WHERE user_id = %s", (user_id,)
        ).fetchone()[0]
        key = conn.execute(
            """
            SELECT active, fernet_key FROM user_encryption_keys
             WHERE user_id = %s
            """,
            (user_id,),
        ).fetchone()
        wallet = conn.execute(
            """
            SELECT balance_micros, auto_topup_enabled,
                   stripe_payment_method_id
              FROM wallets WHERE customer_id = %s
            """,
            (customer_id,),
        ).fetchone()
        ledger_rows = conn.execute(
            "SELECT count(*) FROM ledger_transactions WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()[0]
    assert user[0].endswith("@deleted.invalid")
    assert user[0] != email
    assert user[1] == "Deleted account"
    assert user[2] is None
    assert not bool(user[3])
    assert not bool(user[4])
    assert int(user[5]) == 0
    assert (user[6], user[7], user[8]) == ("", "", "")
    assert sessions == 0
    assert logos == 0
    assert consents == 0
    assert key[0] is False and key[1] == "DESTROYED"
    assert int(wallet[0]) == 10_000_000
    assert ledger_rows == 1, "erasure must keep the finance record it says it retains"
    assert wallet[1] is False
    assert wallet[2] is None


def test_retrieval_sink_deletes_conversations_and_verifier_passes(subject):
    conversation_id = str(uuid.uuid4())
    chat_id = str(uuid.uuid4())
    with _pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO ai_conversations (
                conversation_id, user_id, title, created_at, updated_at
            ) VALUES (%s, %s, 'Sensitive conversation', %s, %s)
            """,
            (
                conversation_id,
                subject["user_id"],
                time.time(),
                time.time(),
            ),
        )
        conn.execute(
            """
            INSERT INTO ai_messages (
                message_id, conversation_id, role, content, created_at
            ) VALUES (%s, %s, 'user', 'sensitive prompt', %s)
            """,
            (str(uuid.uuid4()), conversation_id, time.time()),
        )
        conn.execute(
            """
            INSERT INTO chat_conversations (
                conversation_id, ip_hash, user_id, created_at, updated_at
            ) VALUES (%s, 'hashed-ip', %s, %s, %s)
            """,
            (chat_id, subject["user_id"], time.time(), time.time()),
        )
        conn.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, role, content, created_at
            ) VALUES (%s, 'user', 'sensitive support message', %s)
            """,
            (chat_id, time.time()),
        )
        conn.commit()

    authority = delete_authoritative_subject(subject["request"], {})
    retrieval = delete_retrieval_subject(subject["request"], {})
    verification = verify_subject_absence(subject["request"], {})

    assert authority.status == "completed"
    assert retrieval.status == "completed"
    assert retrieval.evidence["rows_deleted_or_anonymized"]["ai_conversations"] == 1
    assert retrieval.evidence["rows_deleted_or_anonymized"]["chat_conversations"] == 1
    assert verification.status == "completed"
    assert verification.evidence["residual_counts"] == {}


def test_authority_ends_the_bearers_a_browser_holds_not_only_the_session_rows(subject):
    """Found by the registration canary on production, 2026-12-07.

    A browser's bearer resolves from the auth cache alone, so deleting the
    session rows left a deleted account's session working for up to 12 hours.
    """
    import oauth_service

    oauth_service.reset_auth_cache_for_tests()
    user = UserStore.get_user(subject["email"])
    laptop = oauth_service.issue_user_tokens(user, None)
    phone = oauth_service.issue_user_tokens(user, None)
    rotated = oauth_service.rotate_refresh_token(phone["refresh_token"], None)
    bearers = [laptop["access_token"], phone["access_token"], rotated["access_token"]]
    assert all(oauth_service.resolve_opaque_access_token(b) for b in bearers)

    outcome = delete_authoritative_subject(subject["request"], {})

    assert outcome.status == "completed"
    assert outcome.evidence["live_sessions_revoked"] >= 3
    alive = [b for b in bearers if oauth_service.resolve_opaque_access_token(b)]
    assert not alive, f"{len(alive)} bearer(s) of a deleted account still work"
    with _pool.connection() as conn:
        assert not conn.execute(
            "SELECT 1 FROM oauth_refresh_tokens WHERE user_id = %s", (subject["user_id"],)
        ).fetchone()
        conn.rollback()


def test_authority_fails_rather_than_completes_when_bearers_cannot_be_ended(subject, monkeypatch):
    import oauth_service

    oauth_service.reset_auth_cache_for_tests()
    user = UserStore.get_user(subject["email"])
    bearer = oauth_service.issue_user_tokens(user, None)["access_token"]
    monkeypatch.setattr(oauth_service, "_cache_set_json", lambda *a, **k: False)

    with pytest.raises(oauth_service.AuthCacheUnavailableError):
        delete_authoritative_subject(subject["request"], {})

    monkeypatch.undo()
    assert oauth_service.resolve_opaque_access_token(bearer), "nothing was half-done"
    with _pool.connection() as conn:
        row = conn.execute(
            "SELECT email FROM users WHERE user_id = %s", (subject["user_id"],)
        ).fetchone()
        conn.rollback()
    assert row[0] == subject["email"], "the identity was not anonymized by a failed run"


def test_erasure_forgets_every_browser_the_account_trusted(subject):
    """A trusted browser skips the sign-in code (189) and names the device.

    The user row is anonymized, not deleted, so the cascade on
    `trusted_browsers.user_id` never fires; the sink deletes the rows itself,
    and the absence check counts them.
    """
    import trusted_browsers

    user_id = subject["user_id"]
    trusted_browsers.remember(
        user_id,
        current_token=None,
        user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Firefox/133.0",
        second_factor=True,
    )
    trusted_browsers.remember(user_id, current_token=None, user_agent="curl/8.5.0")
    assert len(trusted_browsers.list_for(user_id)) == 2

    authority = delete_authoritative_subject(subject["request"], {})
    verification = verify_subject_absence(subject["request"], {})

    assert authority.status == "completed"
    assert authority.evidence["rows_affected"]["trusted_browsers"] == 2
    assert trusted_browsers.list_for(user_id) == []
    assert verification.evidence["checks_run"] >= 1
    assert "trusted_browsers" not in verification.evidence["residual_counts"]


def test_the_absence_check_reports_a_trusted_browser_left_behind(subject):
    import trusted_browsers

    user_id = subject["user_id"]
    trusted_browsers.remember(user_id, current_token=None, user_agent="curl/8.5.0")

    verification = verify_subject_absence(subject["request"], {})

    assert verification.evidence["residual_counts"].get("trusted_browsers") == 1


@pytest.fixture
def peer():
    suffix = uuid.uuid4().hex
    user_id = f"privacy-sink-peer-{suffix}"
    UserStore.create_user(
        {
            "user_id": user_id,
            "email": f"privacy-peer-{suffix}@example.test",
            "customer_id": f"privacy-peer-customer-{suffix}",
            "name": "Peer",
            "password_hash": "peer-hash",
            "salt": "peer-salt",
            "role": "submitter",
        }
    )
    yield user_id
    with _pool.connection() as conn:
        conn.execute("DELETE FROM users WHERE user_id = %s", (user_id,))
        conn.commit()


def test_erasure_takes_down_the_public_profile_the_handle_and_what_the_person_wrote(subject, peer):
    """The profile tables (181-187) cascade from `users`, which erasure keeps.

    Before 2026-12-09 nothing named them: an erased account's /@handle kept
    its bio, the handle it gave up stayed held for it, and its messages stayed
    in the other person's inbox. The other person's own messages stay.
    """
    user_id = subject["user_id"]
    handle = f"gone{uuid.uuid4().hex[:12]}"
    with _pool.connection() as conn:
        conn.execute("UPDATE users SET username = %s WHERE user_id = %s", (handle, user_id))
        conn.execute(
            """
            INSERT INTO username_history (username, user_id, held_until)
            VALUES (%s, %s, clock_timestamp() + interval '90 days')
            """,
            (f"old{uuid.uuid4().hex[:12]}", user_id),
        )
        conn.execute(
            """
            INSERT INTO user_profiles (user_id, is_public, tagline, about)
            VALUES (%s, true, 'Identifying tagline', 'A bio that names me')
            """,
            (user_id,),
        )
        low, high = sorted((user_id, peer))
        conversation_id = conn.execute(
            """
            INSERT INTO dm_conversations (user_low, user_high) VALUES (%s, %s)
            RETURNING conversation_id
            """,
            (low, high),
        ).fetchone()[0]
        for sender, body in ((user_id, "from the erased person"), (peer, "from the peer")):
            conn.execute(
                """
                INSERT INTO dm_messages (conversation_id, sender_id, body)
                VALUES (%s, %s, %s)
                """,
                (conversation_id, sender, body),
            )
        conn.execute(
            "INSERT INTO profile_stars (user_id, starred_user_id) VALUES (%s, %s)",
            (peer, user_id),
        )
        conn.execute(
            "INSERT INTO user_blocks (blocker_id, blocked_id) VALUES (%s, %s)",
            (user_id, peer),
        )
        conn.commit()

    authority = delete_authoritative_subject(subject["request"], {})
    retrieval = delete_retrieval_subject(subject["request"], {})
    verification = verify_subject_absence(subject["request"], {})

    assert authority.status == "completed"
    assert retrieval.status == "completed"
    with _pool.connection() as conn:
        left = {
            name: conn.execute(sql, (user_id,)).fetchone()[0]
            for name, sql in {
                "handle": "SELECT count(*) FROM users WHERE user_id = %s AND username IS NOT NULL",
                "history": "SELECT count(*) FROM username_history WHERE user_id = %s",
                "profile": "SELECT count(*) FROM user_profiles WHERE user_id = %s",
                "own_messages": "SELECT count(*) FROM dm_messages WHERE sender_id = %s",
                "stars": "SELECT count(*) FROM profile_stars WHERE starred_user_id = %s",
                "blocks": "SELECT count(*) FROM user_blocks WHERE blocker_id = %s",
            }.items()
        }
        peers_messages = conn.execute(
            "SELECT body FROM dm_messages WHERE conversation_id = %s", (conversation_id,)
        ).fetchall()
        conn.rollback()
    assert left == dict.fromkeys(left, 0)
    assert [row[0] for row in peers_messages] == ["from the peer"]
    assert verification.evidence["residual_counts"] == {}
