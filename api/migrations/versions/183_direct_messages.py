"""People can message each other one to one, and block someone who should not.

Lean by design: two-person conversations only, plain text, no attachments.

**`dm_conversations`**: one per pair of accounts. The pair is stored ordered
(``user_low < user_high``) so the unique constraint makes a second
conversation between the same two people impossible.

**`dm_messages`**: the messages, newest found through
``(conversation_id, message_id DESC)``.

**`dm_read_state`**: per person and conversation, the last message they read
(unread counts are the messages after it from the other person) and whether
they archived the conversation (a new message brings it back).

**`user_blocks`**: a blocked account cannot start a conversation with, or send
to, the person who blocked it.

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py).
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "183"
down_revision = "182"
branch_labels = None
depends_on = None

CREATE_DM_CONVERSATIONS = """
    CREATE TABLE IF NOT EXISTS dm_conversations (
        conversation_id  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        user_low         TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        user_high        TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_dm_conversations_pair UNIQUE (user_low, user_high),
        CONSTRAINT ck_dm_conversations_ordered CHECK (user_low < user_high)
    )
"""

CREATE_DM_MESSAGES = """
    CREATE TABLE IF NOT EXISTS dm_messages (
        message_id       BIGSERIAL PRIMARY KEY,
        conversation_id  UUID NOT NULL
            REFERENCES dm_conversations (conversation_id) ON DELETE CASCADE,
        sender_id        TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        body             TEXT NOT NULL,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_dm_messages_body CHECK (char_length(body) BETWEEN 1 AND 4000)
    )
"""

CREATE_DM_READ_STATE = """
    CREATE TABLE IF NOT EXISTS dm_read_state (
        conversation_id       UUID NOT NULL
            REFERENCES dm_conversations (conversation_id) ON DELETE CASCADE,
        user_id               TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        last_read_message_id  BIGINT NOT NULL DEFAULT 0,
        archived_at           TIMESTAMPTZ,
        PRIMARY KEY (conversation_id, user_id)
    )
"""

CREATE_USER_BLOCKS = """
    CREATE TABLE IF NOT EXISTS user_blocks (
        blocker_id  TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        blocked_id  TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (blocker_id, blocked_id),
        CONSTRAINT ck_user_blocks_not_self CHECK (blocker_id <> blocked_id)
    )
"""

TABLES = ("dm_conversations", "dm_messages", "dm_read_state", "user_blocks")


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("dm_conversations", _exec(CREATE_DM_CONVERSATIONS)),
            (
                "dm_conversations by high member",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_dm_conversations_high "
                    "ON dm_conversations (user_high)"
                ),
            ),
            ("dm_messages", _exec(CREATE_DM_MESSAGES)),
            (
                "dm_messages by conversation",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_dm_messages_conversation "
                    "ON dm_messages (conversation_id, message_id DESC)"
                ),
            ),
            (
                "dm_messages by sender",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_dm_messages_sender "
                    "ON dm_messages (sender_id, created_at DESC)"
                ),
            ),
            ("dm_read_state", _exec(CREATE_DM_READ_STATE)),
            (
                "dm_read_state by user",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_dm_read_state_user "
                    "ON dm_read_state (user_id)"
                ),
            ),
            ("user_blocks", _exec(CREATE_USER_BLOCKS)),
            (
                "user_blocks by blocked",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_user_blocks_blocked "
                    "ON user_blocks (blocked_id)"
                ),
            ),
        ],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [
            ("drop user_blocks", _exec("DROP TABLE IF EXISTS user_blocks")),
            ("drop dm_read_state", _exec("DROP TABLE IF EXISTS dm_read_state")),
            ("drop dm_messages", _exec("DROP TABLE IF EXISTS dm_messages")),
            ("drop dm_conversations", _exec("DROP TABLE IF EXISTS dm_conversations")),
        ],
        tables=TABLES,
    )
