"""Checkpoint key custody for Automatic Resume (spec §5, phase 1).

A checkpoint image is a dump of a renter's process and GPU memory. The agent
encrypts it with a key this module issues for one attempt, and only the host
that holds that attempt's current fence and live lease may receive it. The key
is 32 random bytes, sent as standard base64 with padding, and stored encrypted
with ``security.encrypt_secret``. It is never logged and never written to
``jobs.payload`` or any response but the issuing one.

Erasing a key (``key_ciphertext`` NULL) makes every sealed copy of the image
unreadable. It does not reach the plaintext dump Docker writes before the agent
seals it (``criu_hosts.pause_job``): that file is deleted after sealing, and
deleting it does not overwrite the disk blocks it used. The host erases it when it deletes its image; the control plane
erases it when the attempt ends (status report or lease expiry). The row is
kept as the record of when and why.

All functions run inside the caller's transaction.
"""

from __future__ import annotations

import base64
import secrets
from typing import Any

from psycopg import Connection

from control_plane.leases import FencingViolation, LeaseError, require_current_fence

KEY_BYTES = 32
ERASE_REASON_MAX = 200
ATTEMPT_ENDED = "attempt_ended"


class CheckpointKeyRefused(LeaseError):
    """The attempt is current but not running under a live lease."""

    code = "checkpoint_key_refused"


def _get(row: Any, key: str, index: int) -> Any:
    if isinstance(row, dict):
        return row[key]
    return row[index]


def issue_checkpoint_key(
    conn: Connection,
    *,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
) -> str:
    """The attempt's key (base64), issued on first request and returned after.

    A key that was erased is replaced by a new one. Raises
    :class:`FencingViolation` when the tuple is not the job's current authority
    and :class:`CheckpointKeyRefused` when the attempt is not ``running`` under
    an active, unexpired lease.
    """
    from security import decrypt_secret, encrypt_secret

    # Job row first, the lock order every lifecycle writer uses, so a lease
    # expiry that erases this key cannot interleave with issuing it.
    conn.execute("SELECT job_id FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,)).fetchone()
    require_current_fence(
        conn,
        job_id=job_id,
        attempt_id=attempt_id,
        host_id=host_id,
        fencing_token=fencing_token,
    )
    live = conn.execute(
        """
        SELECT COALESCE(NULLIF(j.tenant_id, ''), NULLIF(j.owner_id, ''), '') AS tenant_id
          FROM job_attempts a
          JOIN jobs j ON j.job_id = a.job_id
          JOIN placement_leases l ON l.attempt_id = a.attempt_id
                                 AND l.job_id = a.job_id
                                 AND l.host_id = a.host_id
                                 AND l.fencing_token = a.fencing_token
         WHERE a.attempt_id = %s
           AND a.status = 'running'
           AND l.status = 'active'
           AND l.expires_at >= clock_timestamp()
         LIMIT 1
        """,
        (attempt_id,),
    ).fetchone()
    if live is None:
        raise CheckpointKeyRefused(
            "a checkpoint key needs a running attempt under a live lease",
            job_id=job_id,
            attempt_id=attempt_id,
            fencing_token=fencing_token,
        )
    fresh = encrypt_secret(base64.b64encode(secrets.token_bytes(KEY_BYTES)).decode("ascii"))
    row = conn.execute(
        """
        INSERT INTO attempt_checkpoint_keys (attempt_id, tenant_id, key_ciphertext)
        VALUES (%s, %s, %s)
        ON CONFLICT (attempt_id) DO UPDATE
           SET key_ciphertext = COALESCE(attempt_checkpoint_keys.key_ciphertext,
                                         EXCLUDED.key_ciphertext),
               erased_at = CASE WHEN attempt_checkpoint_keys.key_ciphertext IS NULL
                                THEN NULL ELSE attempt_checkpoint_keys.erased_at END,
               erase_reason = CASE WHEN attempt_checkpoint_keys.key_ciphertext IS NULL
                                   THEN NULL ELSE attempt_checkpoint_keys.erase_reason END
        RETURNING key_ciphertext
        """,
        (attempt_id, str(_get(live, "tenant_id", 0)), fresh),
    ).fetchone()
    try:
        return decrypt_secret(str(_get(row, "key_ciphertext", 0)))
    except ValueError as exc:
        # The secrets key changed since this key was stored: it is gone.
        raise CheckpointKeyRefused("the stored checkpoint key cannot be read") from exc


def erase_checkpoint_key(conn: Connection, attempt_id: str, reason: str) -> bool:
    """Erase one attempt's key; idempotent. The first erasure's time and reason stay.

    Returns True when a key was present and is now gone.
    """
    result = conn.execute(
        """
        UPDATE attempt_checkpoint_keys
           SET key_ciphertext = NULL,
               erased_at = clock_timestamp(),
               erase_reason = %s
         WHERE attempt_id = %s
           AND key_ciphertext IS NOT NULL
        """,
        (reason[:ERASE_REASON_MAX], attempt_id),
    )
    return result.rowcount == 1


def erase_checkpoint_key_for_host(
    conn: Connection,
    *,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
    reason: str,
) -> bool:
    """A host's attestation that it deleted its image: erase the key.

    The attempt must be this host's, for this job, under this fence, but it need
    not still hold authority: a host must be able to attest deletion for an
    attempt it already lost.
    """
    owned = conn.execute(
        """
        SELECT 1 FROM job_attempts
         WHERE attempt_id = %s AND job_id = %s AND host_id = %s AND fencing_token = %s
        """,
        (attempt_id, job_id, host_id, fencing_token),
    ).fetchone()
    if owned is None:
        raise FencingViolation(
            "attempt/host/fence tuple does not name this host's attempt",
            job_id=job_id,
            attempt_id=attempt_id,
            host_id=host_id,
            fencing_token=fencing_token,
        )
    return erase_checkpoint_key(conn, attempt_id, reason)
