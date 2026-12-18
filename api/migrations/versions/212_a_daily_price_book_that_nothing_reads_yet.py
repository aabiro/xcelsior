"""A daily price book: one published rate per GPU type and quality tier, kept forever.

The definitive billing rules ("How the engine computes a rate", "How often
prices change", "Launch overrides", "Market data") set rates in a price book
that Xcelsior publishes once a day. ``billing/price_book.py`` computes and
publishes it; this revision adds what it reads and writes. Nothing reads the
book for a launch, a quote or a bill yet: launch and billing switch to it
together in a later release, so the price a customer sees is always the price
billed.

**`pricing_configs`**: the engine's settings, one row per version, every number
an integer column the database checks (basis points, whole cents, days,
seconds). The quality tier multipliers must rise with the tier. Version 1 is
the rules' starting values.

**`gpu_types`**: one row per GPU the book prices (model, VRAM, form factor,
frequency), with the admin's price floor in whole cents. A GPU type without a
floor is not priced. Seeded once from the variants the imported Stripe catalog
lists today, without floors.

**`market_references`**: the weekly reference table a person fills: one public
on-demand price for a Standard-comparable machine, its provider, the day it was
seen and where.

**`price_overrides`**: a pinned rate or a payout top-up for one GPU type and
tier, each with a start, an expiry and a reason. A row is never edited; it can
only be removed once, which records who removed it and when.

**`price_books`** and **`price_rows`**: each publish is a new book version and
its rows. A scheduled book names its publish slot, the UTC instant of that
day's publish time, and a slot has one book (``uq_price_books_slot``). A
rollback publishes a copy of an older book and names the book it copied.

**`live_price_book`**: one row, the book now live. The publish moves it in the
same transaction that inserts the book.

Configs, references, books and rows refuse ``UPDATE``, ``DELETE`` and
``TRUNCATE`` for every role: the stored history proves every past rate. Each
unit is idempotent and runs in its own short-lock transaction. Downgrade drops
the tables only while no book has been published, since a published book is the
record of a price that was shown.

The runtime floor moves to 212: the background worker's publish task reads
these tables.

Revision ID: 212
Revises: 211
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "212"
down_revision = "211"
branch_labels = None
depends_on = None

#: The quality tiers, lowest first. ``billing/price_book.py`` holds the same
#: tuple and ``tests/test_the_daily_price_book.py`` fails if they differ.
TIERS = ("community", "standard", "pro", "secure")

CREATE_CONFIGS = """
    CREATE TABLE IF NOT EXISTS pricing_configs (
        config_version          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        publish_local_time      TIME NOT NULL,
        publish_time_zone       TEXT NOT NULL,
        deadband_bp             INTEGER NOT NULL,
        max_step_bp             INTEGER NOT NULL,
        target_discount_bp      INTEGER NOT NULL,
        nudge_bp                INTEGER NOT NULL,
        busy_above_bp           INTEGER NOT NULL,
        quiet_below_bp          INTEGER NOT NULL,
        ceiling_ratio_bp        INTEGER NOT NULL,
        reference_max_age_days  INTEGER NOT NULL,
        community_multiplier_bp INTEGER NOT NULL,
        standard_multiplier_bp  INTEGER NOT NULL,
        pro_multiplier_bp       INTEGER NOT NULL,
        secure_multiplier_bp    INTEGER NOT NULL,
        stale_after_s           INTEGER NOT NULL,
        reason                  TEXT NOT NULL,
        created_by              TEXT NOT NULL,
        created_at              TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_pricing_configs_time_zone CHECK (publish_time_zone <> ''),
        CONSTRAINT ck_pricing_configs_deadband CHECK (deadband_bp BETWEEN 0 AND 10000),
        CONSTRAINT ck_pricing_configs_max_step CHECK (max_step_bp BETWEEN 1 AND 10000),
        CONSTRAINT ck_pricing_configs_target_discount
            CHECK (target_discount_bp BETWEEN 0 AND 9999),
        CONSTRAINT ck_pricing_configs_nudge CHECK (nudge_bp BETWEEN 0 AND 9999),
        CONSTRAINT ck_pricing_configs_busy
            CHECK (quiet_below_bp >= 0 AND quiet_below_bp < busy_above_bp
                   AND busy_above_bp <= 10000),
        CONSTRAINT ck_pricing_configs_ceiling CHECK (ceiling_ratio_bp >= 10000),
        CONSTRAINT ck_pricing_configs_reference_age CHECK (reference_max_age_days >= 1),
        CONSTRAINT ck_pricing_configs_tiers_rise
            CHECK (community_multiplier_bp > 0
                   AND community_multiplier_bp < standard_multiplier_bp
                   AND standard_multiplier_bp < pro_multiplier_bp
                   AND pro_multiplier_bp < secure_multiplier_bp),
        CONSTRAINT ck_pricing_configs_stale CHECK (stale_after_s > 0),
        CONSTRAINT ck_pricing_configs_reason CHECK (reason <> '' AND created_by <> '')
    )
"""

# The rules' starting values ("How often prices change" and "How the engine
# computes a rate"). Inserted only into an empty table, so a re-run adds nothing.
SEED_CONFIG = """
    INSERT INTO pricing_configs (
        publish_local_time, publish_time_zone, deadband_bp, max_step_bp,
        target_discount_bp, nudge_bp, busy_above_bp, quiet_below_bp, ceiling_ratio_bp,
        reference_max_age_days, community_multiplier_bp, standard_multiplier_bp,
        pro_multiplier_bp, secure_multiplier_bp, stale_after_s, reason, created_by)
    SELECT '09:00', 'America/Toronto', 300, 500, 1000, 500, 8500, 5000, 12000,
           14, 8500, 10000, 12000, 14500, 129600,
           'Starting values from the definitive billing rules', 'migration 212'
     WHERE NOT EXISTS (SELECT 1 FROM pricing_configs)
"""

CREATE_GPU_TYPES = """
    CREATE TABLE IF NOT EXISTS gpu_types (
        gpu_type_id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        gpu_model           TEXT NOT NULL,
        vram_gb             INTEGER NOT NULL,
        form_factor         TEXT NOT NULL,
        high_frequency      BOOLEAN NOT NULL DEFAULT FALSE,
        price_floor_micros  BIGINT,
        active              BOOLEAN NOT NULL DEFAULT TRUE,
        updated_by          TEXT NOT NULL DEFAULT '',
        updated_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_gpu_types_variant
            UNIQUE (gpu_model, vram_gb, form_factor, high_frequency),
        CONSTRAINT ck_gpu_types_model CHECK (gpu_model <> ''),
        CONSTRAINT ck_gpu_types_vram CHECK (vram_gb > 0),
        CONSTRAINT ck_gpu_types_form_factor CHECK (form_factor IN ('PCIe', 'SXM', 'OAM')),
        CONSTRAINT ck_gpu_types_floor
            CHECK (price_floor_micros IS NULL
                   OR (price_floor_micros > 0 AND price_floor_micros % 10000 = 0))
    )
"""

SEED_GPU_TYPES = """
    INSERT INTO gpu_types (gpu_model, vram_gb, form_factor, high_frequency, updated_by)
    SELECT DISTINCT gpu_model, vram_gb, form_factor, high_frequency, 'migration 212'
      FROM gpu_pricing
     WHERE active AND form_factor IN ('PCIe', 'SXM', 'OAM')
    ON CONFLICT ON CONSTRAINT uq_gpu_types_variant DO NOTHING
"""

CREATE_REFERENCES = """
    CREATE TABLE IF NOT EXISTS market_references (
        reference_id   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        gpu_type_id    BIGINT NOT NULL REFERENCES gpu_types (gpu_type_id),
        provider       TEXT NOT NULL,
        price_micros   BIGINT NOT NULL,
        observed_on    DATE NOT NULL,
        source_url     TEXT NOT NULL,
        recorded_by    TEXT NOT NULL,
        recorded_at    TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_market_references_provider CHECK (provider <> ''),
        CONSTRAINT ck_market_references_price CHECK (price_micros > 0),
        CONSTRAINT ck_market_references_source CHECK (source_url <> ''),
        CONSTRAINT ck_market_references_recorded_by CHECK (recorded_by <> '')
    )
"""

CREATE_OVERRIDES = """
    CREATE TABLE IF NOT EXISTS price_overrides (
        override_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        gpu_type_id    BIGINT NOT NULL REFERENCES gpu_types (gpu_type_id),
        tier           TEXT NOT NULL,
        kind           TEXT NOT NULL,
        amount_micros  BIGINT NOT NULL,
        starts_at      TIMESTAMPTZ NOT NULL,
        expires_at     TIMESTAMPTZ NOT NULL,
        reason         TEXT NOT NULL,
        created_by     TEXT NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        removed_by     TEXT,
        removed_at     TIMESTAMPTZ,
        CONSTRAINT ck_price_overrides_tier
            CHECK (tier IN ('community', 'standard', 'pro', 'secure')),
        CONSTRAINT ck_price_overrides_kind CHECK (kind IN ('pin', 'topup')),
        CONSTRAINT ck_price_overrides_amount
            CHECK (amount_micros > 0 AND amount_micros % 10000 = 0),
        CONSTRAINT ck_price_overrides_window CHECK (expires_at > starts_at),
        CONSTRAINT ck_price_overrides_reason CHECK (reason <> '' AND created_by <> ''),
        CONSTRAINT ck_price_overrides_removal
            CHECK ((removed_at IS NULL) = (removed_by IS NULL)
                   AND (removed_by IS NULL OR removed_by <> ''))
    )
"""

CREATE_BOOKS = """
    CREATE TABLE IF NOT EXISTS price_books (
        book_version      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        config_version    BIGINT NOT NULL REFERENCES pricing_configs (config_version),
        slot_at           TIMESTAMPTZ,
        copied_from       BIGINT REFERENCES price_books (book_version),
        published_by      TEXT NOT NULL,
        reason            TEXT NOT NULL DEFAULT '',
        published_at      TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_price_books_slot UNIQUE (slot_at),
        CONSTRAINT ck_price_books_kind
            CHECK ((slot_at IS NULL) = (copied_from IS NOT NULL)),
        CONSTRAINT ck_price_books_copy_reason CHECK (copied_from IS NULL OR reason <> ''),
        CONSTRAINT ck_price_books_published_by CHECK (published_by <> '')
    )
"""

CREATE_ROWS = """
    CREATE TABLE IF NOT EXISTS price_rows (
        book_version         BIGINT NOT NULL REFERENCES price_books (book_version),
        gpu_type_id          BIGINT NOT NULL REFERENCES gpu_types (gpu_type_id),
        tier                 TEXT NOT NULL,
        list_rate_micros     BIGINT NOT NULL,
        base_rate_micros     BIGINT NOT NULL,
        payout_topup_micros  BIGINT NOT NULL DEFAULT 0,
        set_by_hand          BOOLEAN NOT NULL,
        carried_over         BOOLEAN NOT NULL,
        market_ref_micros    BIGINT,
        floor_micros         BIGINT NOT NULL,
        ceiling_micros       BIGINT,
        busy_bp              INTEGER,
        PRIMARY KEY (book_version, gpu_type_id, tier),
        CONSTRAINT ck_price_rows_tier
            CHECK (tier IN ('community', 'standard', 'pro', 'secure')),
        CONSTRAINT ck_price_rows_whole_cents
            CHECK (list_rate_micros > 0 AND list_rate_micros % 10000 = 0
                   AND base_rate_micros > 0 AND base_rate_micros % 10000 = 0),
        CONSTRAINT ck_price_rows_topup
            CHECK (payout_topup_micros >= 0 AND payout_topup_micros % 10000 = 0),
        CONSTRAINT ck_price_rows_floor
            CHECK (list_rate_micros >= LEAST(floor_micros, COALESCE(ceiling_micros, floor_micros))),
        CONSTRAINT ck_price_rows_busy CHECK (busy_bp IS NULL OR busy_bp BETWEEN 0 AND 10000)
    )
"""

CREATE_LIVE = """
    CREATE TABLE IF NOT EXISTS live_price_book (
        singleton     BOOLEAN PRIMARY KEY DEFAULT TRUE,
        book_version  BIGINT NOT NULL REFERENCES price_books (book_version),
        moved_at      TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_live_price_book_singleton CHECK (singleton)
    )
"""

INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_market_references_type_day "
    "ON market_references (gpu_type_id, observed_on DESC)",
    "CREATE INDEX IF NOT EXISTS idx_price_overrides_type_tier "
    "ON price_overrides (gpu_type_id, tier, kind) WHERE removed_at IS NULL",
    "CREATE INDEX IF NOT EXISTS idx_price_rows_type ON price_rows (gpu_type_id, book_version)",
)

APPEND_ONLY_FUNCTION = """
    CREATE OR REPLACE FUNCTION price_history_append_only() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path = pg_catalog
    AS $$
    BEGIN
        RAISE EXCEPTION '% is the price history and is never changed: % refused',
                        TG_TABLE_NAME, TG_OP
            USING ERRCODE = 'insufficient_privilege';
    END
    $$
"""

OVERRIDE_REMOVAL_FUNCTION = """
    CREATE OR REPLACE FUNCTION price_override_only_removed_once() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path = pg_catalog, public
    AS $$
    BEGIN
        IF TG_OP <> 'UPDATE' OR OLD.removed_at IS NOT NULL
           OR NEW.removed_at IS NULL
           OR (NEW.override_id, NEW.gpu_type_id, NEW.tier, NEW.kind, NEW.amount_micros,
               NEW.starts_at, NEW.expires_at, NEW.reason, NEW.created_by, NEW.created_at)
              IS DISTINCT FROM
              (OLD.override_id, OLD.gpu_type_id, OLD.tier, OLD.kind, OLD.amount_micros,
               OLD.starts_at, OLD.expires_at, OLD.reason, OLD.created_by, OLD.created_at)
        THEN
            RAISE EXCEPTION 'a price override is only ever removed, once: % refused', TG_OP
                USING ERRCODE = 'insufficient_privilege';
        END IF;
        RETURN NEW;
    END
    $$
"""

HISTORY_TABLES = ("pricing_configs", "market_references", "price_books", "price_rows")

#: ``(name, table, definition)``. Each is dropped first, so a re-run replaces it.
TRIGGERS = (
    *(
        (
            f"{table}_append_only",
            table,
            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION price_history_append_only()",
        )
        for table in HISTORY_TABLES
    ),
    *(
        (
            f"{table}_no_truncate",
            table,
            f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION price_history_append_only()",
        )
        for table in HISTORY_TABLES
    ),
    (
        "price_overrides_removed_once",
        "price_overrides",
        "CREATE TRIGGER price_overrides_removed_once BEFORE UPDATE OR DELETE "
        "ON price_overrides FOR EACH ROW EXECUTE FUNCTION price_override_only_removed_once()",
    ),
    (
        "price_overrides_no_truncate",
        "price_overrides",
        "CREATE TRIGGER price_overrides_no_truncate BEFORE TRUNCATE ON price_overrides "
        "FOR EACH STATEMENT EXECUTE FUNCTION price_history_append_only()",
    ),
    (
        "live_price_book_kept",
        "live_price_book",
        "CREATE TRIGGER live_price_book_kept BEFORE DELETE ON live_price_book "
        "FOR EACH ROW EXECUTE FUNCTION price_history_append_only()",
    ),
)

TABLES = (
    "pricing_configs",
    "gpu_types",
    "market_references",
    "price_overrides",
    "price_books",
    "price_rows",
    "live_price_book",
)


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def _create(conn) -> None:
    for statement in (
        CREATE_CONFIGS,
        CREATE_GPU_TYPES,
        CREATE_REFERENCES,
        CREATE_OVERRIDES,
        CREATE_BOOKS,
        CREATE_ROWS,
        CREATE_LIVE,
        *INDEXES,
        APPEND_ONLY_FUNCTION,
        OVERRIDE_REMOVAL_FUNCTION,
    ):
        conn.execute(text(statement))
    for name, table, definition in TRIGGERS:
        conn.execute(text(f"DROP TRIGGER IF EXISTS {name} ON {table}"))
        conn.execute(text(definition))


def _seed_gpu_types(conn) -> None:
    # gpu_pricing exists on every chain this follows (it is created long before
    # 212); its rows exist only once the Stripe catalog has been imported.
    conn.execute(text(SEED_GPU_TYPES))


def upgrade() -> None:
    apply_in_own_transactions(
        [
            ("price book tables", _create),
            ("pricing config starting values", _run(SEED_CONFIG)),
            ("GPU types from the catalog", _seed_gpu_types),
        ],
        tables=("pricing_configs", "gpu_types", "gpu_pricing"),
    )


def _drop_unpublished(conn) -> None:
    present = [
        table
        for table in reversed(TABLES)
        if conn.execute(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table}).scalar()
    ]
    for table in present:
        conn.execute(text(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE"))
    if "price_books" in present and conn.execute(text("SELECT 1 FROM price_books LIMIT 1")).first():
        raise RuntimeError(
            "A price book has been published; it is the record of a rate that was shown, "
            "so the price book tables are not dropped"
        )
    for table in reversed(TABLES):
        conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
    conn.execute(text("DROP FUNCTION IF EXISTS price_history_append_only()"))
    conn.execute(text("DROP FUNCTION IF EXISTS price_override_only_removed_once()"))


def downgrade() -> None:
    apply_in_own_transactions([("unpublished price book", _drop_unpublished)], tables=TABLES)
