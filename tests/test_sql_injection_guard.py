"""Static-analysis guard against SQL injection via dynamic identifier interpolation.

psycopg parameterization (%s) only protects *values*, never identifiers
(table names, column names, ORDER BY clauses, JSONB paths). Any f-string or
.format() that injects a Python variable into those positions is a potential
SQL injection unless the variable is allowlisted upstream.

Every match below has been manually audited and confirmed safe. If this test
fails, a new occurrence was introduced — either:
  1. Add it to KNOWN_SAFE after verifying the variable is allowlisted, OR
  2. Rewrite to use psycopg.sql.Identifier / literal_column / %s parameters.

This keeps SQL injection hygiene as a one-liner regression check rather than
a quarterly audit.
"""

from __future__ import annotations

import ast
import re
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent

# Files audited and verified safe. Each entry is (relative_path, variable_names_allowlist_source).
KNOWN_SAFE = {
    # f"SELECT COUNT(*) FROM {table}" — `table` iterates the module-level literal
    # `_NODE_TABLES = ("nodes", "machines")` and is then filtered against the
    # names actually present in `sqlite_master`, so it can only ever be one of
    # two hardcoded strings. Headscale renamed `machines` to `nodes`, which is
    # why both are tried. A table name cannot be a bound parameter, and the
    # allowlist is a tuple of literals two lines from the query.
    "api/scripts/headscale_failover.py",
    # f"ORDER BY {order}" — order is mapped through _SORT_MAP allowlist.
    "billing/marketplace.py",
    # f"... SET {set_clause} ..." — keys come from ALLOWED_FIELDS set.
    "core/db.py",
    # f"... WHERE {where} ..." — where_parts are static literals, values via %s.
    "core/events.py",
    # f"... WHERE {where_clause} ..." / {group_sql} — static parts or _GROUP_SQL map.
    "api/routes/admin.py",
    "api/routes/billing.py",
    # f"... {placeholders}" — %s count for IN clause (no identifiers).
    "core/ai_assistant.py",
    # f"... {billable_end_sql('a')} ..." — the one billing-end expression from
    # control_plane/attempt_billing.py over the literal alias "a" (it refuses a
    # non-identifier); every value is a %s parameter.
    "billing/host_failures.py",
    # f"... {job}.spec ..." - funding_floor_sql's jobs alias: the function
    # itself refuses anything outside {"j", "paid"} before building the
    # string, so the interpolated identifier can only ever be one of two
    # literals written in the same function; every value is a %s parameter.
    "control_plane/launch/spend_cap.py",
    # f"SELECT {_COLUMNS} FROM host_events ..." — `_COLUMNS` is the module's
    # literal column list; every value is a %s parameter.
    "hosts/host_events.py",
    # f"SELECT {_TICKET_COLUMNS} ..." / f"... RETURNING {_TICKET_COLUMNS}" — the
    # module's literal column list, plus the literal ", context" for staff;
    # f"ORDER BY updated_at {order}" — `order` is "ASC" or "DESC", chosen by an
    # if on a status already checked against STATUSES. Every value is a %s parameter.
    "core/support_tickets.py",
    # Dev-only migration script — reads table names from a hardcoded TABLES list.
    "api/scripts/migrate_sqlite_to_pg.py",
    # Applied migration — every identifier comes from the immutable WALLET_MONEY tuple.
    "api/migrations/versions/068_wallet_ledger_micro_units.py",
    # Applied migrations. Each interpolates only DDL identifiers taken from a
    # literal tuple written in the same file — no caller, request or database
    # value reaches them. Postgres accepts no placeholder for an identifier or
    # a DEFAULT expression, so these cannot be parameterised.
    #   054: constraint/table names from the loop literal at L179, columns L425
    #   056: columns from the literal tuple at L397
    #   066: columns from the literals at L80 and L270
    #   067: DDL fragments and columns from literals at L204 and L314
    #   080: columns/defaults from the literal tuples at L299 and L315
    #   085: (table, column) pairs from the module-level DEAD_COLUMNS tuple
    "api/migrations/versions/054_control_plane_core_columns.py",
    "api/migrations/versions/056_durable_control_work.py",
    "api/migrations/versions/066_ln_deposits_typed_money_and_time.py",
    "api/migrations/versions/067_shared_state_contract.py",
    "api/migrations/versions/080_authoritative_provider_settlement.py",
    "api/migrations/versions/085_drop_dead_columns.py",
    #   087: table/trigger/column names from the module-level DERIVED tuple
    "api/migrations/versions/087_drop_derived_cad_columns.py",
    #   090: table/column names from the literal tuples at L49, L92, L100,
    #        L146, L183 and L192; nothing external reaches the DDL
    "api/migrations/versions/090_privacy_tables_companion_parity.py",
    #   092: table/column names are literals written inline in the same file
    #   093/094: single hardcoded table and column each, no variables at all
    #   095: (table, column) pairs from the module-level COLUMNS tuple; the
    #        micros name is derived from that column by _micros_name, so every
    #        identifier originates in this file and none is reachable by a
    #        caller, a request, or a database value
    "api/migrations/versions/092_drop_residency_and_sovereignty.py",  # noqa: residency-guard
    "api/migrations/versions/095_float_money_cutover_to_micros.py",
    #   097: same COLUMNS tuple, same closed set of identifiers
    "api/migrations/versions/097_drop_float_cad_columns.py",
    # 128-142 also interpolate SQL fragments (column types, CHECK expressions,
    # WHERE predicates), which no placeholder or Identifier can carry. Each one
    # is still a literal written in the same file:
    #   128: table, key, predicate and SET list are literal arguments in
    #        upgrade() at L141-L168, built from the module constants at L28-L39
    #   130: constraint names and expressions from the literal list at L65
    #   133: column names and types from the literal list at L47
    #   135: columns from the module-level COLUMNS dict; constraints from the
    #        literal dict at L129
    #   139: table names from the literal tuple at L37
    #   140: columns from the literal tuple at L39; _retire_empty_column is
    #        only called with literal (table, column) pairs at L69 and L72
    #   141: columns from the module-level COLUMNS tuple
    #   142: the module-level MISSING predicate, which interpolates nothing
    #   149: table names from the module-level TABLES tuple
    #   151: table names from the module-level TABLES and DEFAULTED tuples
    "api/migrations/versions/128_backfill_recorded_control_plane_metadata.py",
    "api/migrations/versions/130_contract_job_projection_columns.py",
    "api/migrations/versions/133_durable_scheduling_policy.py",
    "api/migrations/versions/135_retire_job_placement_projections.py",
    "api/migrations/versions/139_connect_mapping_authority.py",
    "api/migrations/versions/140_contract_recorded_runtime_metadata.py",
    "api/migrations/versions/141_archive_lightning_compatibility_columns.py",
    "api/migrations/versions/142_durable_host_observation_sessions.py",
    "api/migrations/versions/149_drop_tier_multiplier.py",
    "api/migrations/versions/151_clear_stamped_regions.py",
    #   164: table, email and user-id column names from the module-level
    #        CHILDREN, USER_ID_TABLES and INDEXES tuples; nothing else reaches
    #        the DDL, the backfill or the generated trigger body
    #   165: table, column and parent names from the module-level REFERENCES
    #        tuple and INDEXES dict
    "api/migrations/versions/164_user_identity_by_user_id.py",
    "api/migrations/versions/165_live_reference_foreign_keys.py",
    #   171: table, column and parent names from the module-level CHILDREN,
    #        COPIED, USER_ID_TABLES, EMAIL_INDEXES and RECEIPT_SHARE_JOB tuples
    #        and 165's REFERENCES; no runtime value reaches the DDL
    "api/migrations/versions/171_user_identity_contract.py",
    #   174: key names from the module-level COPIES tuple and fixed column
    #        expressions; no runtime value reaches the UPDATE
    "api/migrations/versions/174_job_payload_copies_contract.py",
    #   212: table names from the module-level HISTORY_TABLES tuple in the
    #        append-only triggers; no runtime value reaches the DDL
    "api/migrations/versions/212_a_daily_price_book_that_nothing_reads_yet.py",
    #   213: column names and types from the module-level COLUMNS tuple (the
    #        ADD/DROP COLUMN lists, the write-once trigger body and its column
    #        list) and fixed JSON paths in the backfill; no runtime value
    #        reaches the DDL or the UPDATE
    "api/migrations/versions/213_a_rental_keeps_the_rates_it_started_at.py",
    #   216/217: the DEFAULT of one ADD COLUMN each, from the module-level
    #        integer STOPPED_LOCK_S / DISK_STORAGE_RATE_MICROS; Postgres takes no
    #        placeholder in a DEFAULT, and no runtime value reaches the DDL
    "api/migrations/versions/216_a_stopped_instance_keeps_its_rate_for_seven_days.py",
    "api/migrations/versions/217_a_stopped_instances_disk_is_stored_and_billed.py",
    #   224: table, column, type and constraint names and CHECK bodies from the
    #        module-level COLUMNS, RECORDS and RECORD_CHECKS dicts, and the DEFAULT
    #        of each ADD COLUMN, the int() of a seed seed_values() parsed and
    #        range-checked (Postgres takes no placeholder in a DEFAULT); no
    #        environment text reaches the DDL
    "api/migrations/versions/224_every_billing_number_has_one_home_in_the_pricing_config.py",
    # f"SELECT {_ROW_COLUMNS} ..." / {_SETTINGS_COLUMNS} — column lists that are
    # module-level string literals; every value is a %s parameter.
    "billing/price_book.py",
}

# SQL keywords must be UPPERCASE — this is the codebase convention for all real
# SQL, and it prevents false positives from Python `from X import Y` statements
# and prose that happens to contain words like "from" or "set".
SCAN_PATTERNS = [
    # f-string with UPPERCASE SQL keyword + brace-interpolated Python variable.
    re.compile(
        r"""f["'][^"']*\b(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE|ORDER\s+BY|GROUP\s+BY|JOIN|SET|ALTER\s+TABLE|DROP\s+COLUMN|CREATE\s+INDEX|TRUNCATE)\b[^"']*\{[a-zA-Z_][\w]*\}""",
    ),
    # .format() called directly on an UPPERCASE-SQL string literal.
    re.compile(
        r"""["'][^"']*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^"']*["']\s*\.\s*format\(""",
    ),
    # execute("..." + variable) style concatenation.
    re.compile(
        r"""\bexecute\w*\s*\(\s*["'][^"']*["']\s*\+\s*[a-zA-Z_]""",
    ),
]


def _source_files(root: pathlib.Path = REPO):
    for path in root.rglob("*.py"):
        # Only directories inside the checkout count. A checkout that itself
        # lives under `artifacts/worktrees/` must still be scanned, not skipped.
        parts = set(path.relative_to(root).parts)
        # Exclude venv, caches, third-party, tests themselves.
        if any(
            p in parts
            for p in (
                "venv",
                ".venv",
                "env",
                "__pycache__",
                "site-packages",
                "tests",
                ".hypothesis",
                # Local checkouts and generated trees are not the shipped source.
                "artifacts",
                "worktrees",
            )
        ):
            continue
        yield path


def test_no_new_dynamic_sql_identifier_interpolation():
    """Fail if a new file introduces dynamic SQL identifier interpolation.

    Adding a match in a file already in KNOWN_SAFE is allowed (a human already
    vetted that file's interpolations). Adding such a match to a new file is
    a finding — either audit it and extend KNOWN_SAFE, or rewrite the query.
    """
    offenders: dict[str, list[tuple[int, str]]] = {}

    for path in _source_files():
        rel = str(path.relative_to(REPO))
        if rel in KNOWN_SAFE:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat in SCAN_PATTERNS:
                if pat.search(line):
                    offenders.setdefault(rel, []).append((lineno, line.strip()[:200]))
                    break

    if offenders:
        msg = ["New dynamic-SQL interpolation detected (possible SQL injection):"]
        for rel, hits in offenders.items():
            msg.append(f"  {rel}:")
            for lineno, line in hits:
                msg.append(f"    L{lineno}: {line}")
        msg.append("")
        msg.append("Fix options:")
        msg.append(
            "  1. Rewrite the query to use psycopg %s placeholders or psycopg.sql.Identifier()."
        )
        msg.append(
            "  2. If the interpolated variable is rigorously allowlisted, audit this test and"
        )
        msg.append("     add the file to KNOWN_SAFE with a comment naming the allowlist source.")
        raise AssertionError("\n".join(msg))


def test_a_checkout_under_a_worktrees_directory_is_still_scanned(tmp_path):
    """Exclusions match directories inside the checkout, never the ones above it."""
    root = tmp_path / "artifacts" / "worktrees" / "checkout"
    for rel in (
        "control_plane/grants.py",
        ".venv/lib/vendored.py",
        "tests/test_fixture.py",
        "artifacts/worktrees/nested/control_plane/grants.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("", encoding="utf-8")

    scanned = {str(path.relative_to(root)) for path in _source_files(root)}

    assert scanned == {"control_plane/grants.py"}


def test_known_safe_files_still_exist():
    """Every KNOWN_SAFE entry must still be a real file."""
    for rel in KNOWN_SAFE:
        assert (REPO / rel).exists(), f"KNOWN_SAFE references missing file: {rel}"


# ── SQL written across lines ──────────────────────────────────────────
#
# The patterns above read one line at a time, so an f-string that opens on
# one line and names its SQL on the next (``f"""`` and parenthesised
# concatenations alike) was never scanned: a new module could interpolate a
# request value into a multi-line query and this guard stayed green. The scan
# below reads the syntax tree instead.

#: Files that already held multi-line f-string SQL when that scan was added
#: (2026-12-09) and are not in KNOWN_SAFE. Not audited: the ones sampled then
#: interpolate allowlisted keys or literal clause lists, not request values.
#: Audit one, then move it to KNOWN_SAFE with its reason. Nothing new joins.
MULTILINE_SQL_NOT_YET_AUDITED = frozenset(
    {
        "api/migrations/versions/042_normalize_gpu_names_sessions_index.py",
        "api/migrations/versions/043_add_b200_amd_gpu_pricing.py",
        "api/migrations/versions/044_drop_sovereign_premium_reprice.py",  # noqa: residency-guard
        "api/migrations/versions/055_attempts_allocations_fenced_leases.py",
        "api/migrations/versions/059_runtime_projection_triggers.py",
        "api/migrations/versions/069_action_plans_mcp_policy_audit.py",
        "api/migrations/versions/079_settlement_meters_reprice.py",
        "api/migrations/versions/088_agent_api_keys_companion_parity.py",
        "api/migrations/versions/119_privacy_epoch_columns_any_numeric_type.py",
        "api/migrations/versions/137_allow_native_host_eviction_results.py",
        "api/migrations/versions/152_slurm_cluster_registry.py",
        "api/migrations/versions/155_slurm_registry_transport_and_progress.py",
        "api/migrations/versions/158_slurm_submissions_and_billing_ledger.py",
        "api/migrations/versions/185_host_owner_user.py",
        "api/routes/control_plane_v1.py",
        "api/routes/instances.py",
        "api/scripts/incident/audit_operator_clients.py",
        "api/serverless/billing_authority.py",
        "api/serverless/metering.py",
        "api/serverless/repo.py",
        "billing/billing.py",
        "billing/provider_settlement.py",
        "billing/receipt_emails.py",
        "billing/run_receipts.py",
        "billing/rate_quote.py",
        "control_plane/agent_tokens.py",
        "control_plane/attempt_billing.py",
        "control_plane/event_stream.py",
        "control_plane/ops_alerts.py",
        "control_plane/scheduler/fairness.py",
        "workers/inference.py",
    }
)

_SQL_WORD = re.compile(
    r"\b(?:SELECT|INSERT|UPDATE|DELETE|WHERE|ORDER\s+BY|GROUP\s+BY|JOIN|ALTER\s+TABLE)\b"
)


def _multiline_fstring_sql(text: str) -> list[int]:
    """Lines where an f-string spanning several lines holds SQL and a ``{value}``."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr) or (node.end_lineno or 0) <= node.lineno:
            continue
        literal = "".join(
            part.value
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
        interpolates = any(isinstance(part, ast.FormattedValue) for part in node.values)
        if interpolates and _SQL_WORD.search(literal):
            found.append(node.lineno)
    return sorted(found)


def test_a_query_written_across_lines_is_scanned_too():
    source = (
        "def find(cur, name):\n"
        '    cur.execute(f"""\n'
        "        SELECT * FROM users WHERE name = '{name}'\n"
        '    """)\n'
    )
    assert not any(
        pat.search(line) for line in source.splitlines() for pat in SCAN_PATTERNS
    ), "the per-line patterns see this one after all; the tree scan may be redundant"
    assert _multiline_fstring_sql(source) == [2]


def test_no_new_file_interpolates_into_sql_written_across_lines():
    offenders: dict[str, list[int]] = {}
    for path in _source_files():
        rel = str(path.relative_to(REPO))
        if rel in KNOWN_SAFE or rel in MULTILINE_SQL_NOT_YET_AUDITED:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lines = _multiline_fstring_sql(text)
        if lines:
            offenders[rel] = lines
    assert not offenders, (
        "Multi-line f-string SQL with an interpolated value (possible SQL injection): "
        f"{offenders}. Use %s placeholders or psycopg.sql, or audit it into KNOWN_SAFE."
    )


def test_every_file_waiting_for_its_multiline_audit_still_exists():
    for rel in MULTILINE_SQL_NOT_YET_AUDITED:
        assert (REPO / rel).exists(), f"MULTILINE_SQL_NOT_YET_AUDITED names a missing file: {rel}"
