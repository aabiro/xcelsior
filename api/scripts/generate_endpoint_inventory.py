#!/usr/bin/env python3
"""Emit every API endpoint with method, path, auth dependency, and docstring.

This is step 1 of GT0 in `docs/mcp-tool-surface-plan.md`: the tool-surface
enumeration is an *audit* deliverable, not a guess from route names. The plan is
explicit — "I am not going to invent tool names from endpoint paths I haven't
read" — so the classification columns are emitted deliberately blank. A human
(or a research pass) fills `class` with one of:

    covered    a tool already reaches it
    gap        a journey needs it and no tool reaches it
    internal   never exposed, with a reason in `notes`
    redundant  folded into another tool, named in `notes`

Zero rows may remain unclassified when GT0 closes.

The point of the file is condensation: 41 route modules and ~14k lines become
one table a reviewer can read in a sitting, which is what makes the surface
argument checkable by someone who did not write it.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_PATH = ROOT / "docs" / "generated" / "endpoint-inventory.md"
#: GT0's judgement, hand-maintained. Separate from the generated table so that
#: regenerating the inventory does not erase the audit.
CLASSIFICATION_PATH = ROOT / "docs" / "endpoint-classification.json"
HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
# Machinery, not product surface. Listing these buries the endpoints that matter.
SKIP_PREFIXES = ("/static", "/docs", "/redoc", "/openapi.json")


# This codebase authenticates *inside* handler bodies (`_require_auth(request)`),
# not through FastAPI `Depends`. Reading only `route.dependant` reports "no
# dependency" for all 528 operations, which a reader would reasonably — and
# dangerously — take to mean "unauthenticated". So the guard is recovered from
# the handler source as well, and the two sources are labelled differently.
_AUTH_CALLS = (
    "_require_scope",
    "_require_auth",
    "_require_admin",
    "_require_agent_auth",
    "_require_provider_access",
    "_require_provider_or_admin",
    "_require_host_operator",
    "_require_worker_callback",
    "_require_worker_status_update",
    # Its own docstring: "This should guard every endpoint that mutates
    # user-owned state: MFA, password, profile, sessions, preferences,
    # privacy/consent, and account deletion." Omitting it reported that entire
    # cluster as unguarded.
    "_require_user_grant",
    "_require_write_access",
    # Every remaining function in `routes/` that refuses with 401/403 itself.
    # Derived rather than recalled — `tests/test_auth_guards_are_all_known.py`
    # fails when a new one appears, because this list going stale is what made
    # the column report 192 guarded routes as unguarded.
    "_require_team_instance_write",
    "_require_team_billing_write",
    "_require_volume_write_role",
    "_require_customer_access",
    "_check_job_access",
    "_require_platform_worker",
    "_require_entity_event_access",
    "_require_inference_job_access",
    "_require_inference_endpoint_access",
    "_resolve_serverless_endpoint_auth",
    "_resolve_artifact_job_id",
    # The calling credential must be a Quick Connect key (MCP permission
    # requests); refuses everything else with 403.
    "_require_quick_connect_key",
    # Wise payout console: a platform admin at a first-party session (403
    # for any machine, agent or connector credential).
    "_require_wise_admin",
    # Wise bank details (routes/wise.py): the provider themself at a
    # first-party session (403 for any machine, agent or connector credential).
    "_require_destination_editor",
    # Provider payouts console (routes/payouts.py): the same rule as Wise.
    "_require_payout_admin",
    # Direct messages (routes/messages.py): a person at a first-party session
    # (403 for any machine, agent key or connector credential).
    "_require_messaging_person",
    # Profile writes (routes/profiles.py): the same rule; a card, star or
    # review is said in public in someone's name.
    "_require_profile_person",
    # Pod writes (routes/pod.py): the same rule; racking, pausing and a pod's
    # perks change what renters are offered in the owner's name.
    "_require_pod_person",
    # Trusted browsers (routes/auth.py): the same rule; which browsers skip
    # the account-wide sign-in limit is the person's own call.
    "_require_trusted_browser_person",
    "_prepare_authorization",
    "_refuse_undelegatable_scopes",
    "_authorize_instance_mutation",
    "refresh_stream_principal",
    "authorize_job_stream",
    "require_terminal_attempt",
    "_require_human_to_weaken_mfa",
    "_require_reputation_entity_access",
    "_check_terminal_access",
    # Refuses with 403 an order created for another wallet before capturing it.
    # Named rather than `_paypal_capture_order`: the webhook calls that helper
    # with no wallet to check, and naming it reported the webhook as guarded.
    "_refuse_paypal_order_for_another_wallet",
    "_get_current_user",
    "_resolve_current_user",
    "validate_key",
    # Refuses a suspended account with 403 after the session is resolved.
    # Without it, every route that merges the full user reads as unguarded.
    "_merge_auth_user",
    # Refuses with 403 a consent record or privacy configuration that belongs
    # to another account (routes/privacy.py).
    "_require_own_privacy_subject",
    # The synthetic monitor's shared secret (routes/admin.py): 401 for any
    # other bearer, 503 until it is configured.
    "_require_synthetic_monitor",
    # Account deletion, export, password and MFA changes: a person at a
    # first-party session. No credential is 401; a machine credential is 403.
    "_require_person_present",
    "_protection_owner",
    "_approve_or_start",
    "_execute_image_sweep_plan",
    # Worker routes: a customer credential cannot act as a host, and a host
    # credential can write only a job it is running.
    "_reject_unbound_customer",
    "_require_caller_runs_job",
    # Marketplace writes: the host in the body has to be one this account owns.
    "_caller_account",
    "_require_owned_host",
)


#: Handler source, parsed once per module, so an indirect guard can be resolved.
_MODULE_FUNCTIONS: dict[str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}


def _functions_in(path: pathlib.Path) -> dict:
    table: dict = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return table
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            table[node.name] = node
    return table


#: Every module-level function in the `routes` package, by name. The guards
#: themselves live in `routes/_deps.py` while the handlers are in sibling
#: modules, so a same-module-only lookup resolves almost none of them.
_PACKAGE_FUNCTIONS: dict = {}


def _package_functions() -> dict:
    if _PACKAGE_FUNCTIONS:
        return _PACKAGE_FUNCTIONS
    routes_dir = pathlib.Path(__file__).resolve().parent.parent / "routes"
    for path in sorted(routes_dir.glob("*.py")):
        for name, node in _functions_in(path).items():
            # First definition wins; a handler's own module is layered on top
            # in `_module_functions`, so a local override still takes priority.
            _PACKAGE_FUNCTIONS.setdefault(name, node)
    return _PACKAGE_FUNCTIONS


def _module_functions(module_name: str) -> dict:
    """Module-level functions visible to a handler in *module_name*.

    The package-wide table underneath, the handler's own module on top — so a
    name defined in both (`_require_auth` exists in `_deps.py` and in
    `auth.py`) resolves to the one the handler actually calls.

    Cached because `collect` asks once per operation and there are 557 of them
    across 36 modules.
    """
    if module_name in _MODULE_FUNCTIONS:
        return _MODULE_FUNCTIONS[module_name]

    table: dict = dict(_package_functions())
    module = sys.modules.get(module_name)
    path = getattr(module, "__file__", None)
    if path:
        table.update(_functions_in(pathlib.Path(path)))
    _MODULE_FUNCTIONS[module_name] = table
    return table


def _called_names(node) -> list[str]:
    """Names this function calls, in source order, duplicates removed.

    AST rather than a substring scan: `# _require_admin(...)` in a comment is
    not a call, and the old scan could not tell the difference.
    """
    out: list[str] = []
    seen: set[str] = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        target = sub.func
        # Async sign-in sends synchronous authorization work off the event
        # loop. The first argument is still the function enforcing the guard.
        if (
            isinstance(target, ast.Attribute)
            and target.attr == "to_thread"
            and isinstance(target.value, ast.Name)
            and target.value.id == "asyncio"
            and sub.args
        ):
            target = sub.args[0]
        name = getattr(target, "id", None) or getattr(target, "attr", None)
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _auth_dependencies(route, endpoint) -> str:
    """The guards that run for this route, from both places they can live.

    Reported rather than interpreted: "which guard runs here" is exactly the
    question a reviewer asks, and paraphrasing it into `public`/`authed` would
    throw away the distinction between guards that differ in what they enforce.
    `_get_current_user` in particular is *not* a guard — it resolves an optional
    principal — so it is reported under its own name and never merged with the
    `_require_*` family.
    """
    names: list[str] = []
    seen: set[str] = set()

    def add(name: str | None) -> None:
        if name and name not in seen:
            seen.add(name)
            names.append(name)

    def walk(dependant, depth: int = 0) -> None:
        if depth > 4:
            return
        for sub in getattr(dependant, "dependencies", []) or []:
            add(getattr(getattr(sub, "call", None), "__name__", None))
            walk(sub, depth + 1)

    walk(getattr(route, "dependant", None) or object())

    # Resolve the guard through one level of indirection.
    #
    # This used to substring-scan the handler's own source for a hand-kept list
    # of eleven names. Several route modules authenticate through a local
    # helper instead — `routes/instances.py` calls
    # `_authorize_instance_mutation`, which is what actually reaches
    # `_require_auth` — so seven guarded instance routes, and many others,
    # reported "none found". That is the most dangerous direction for this
    # column to be wrong in: a reader takes it to mean "public". 192 of 557
    # rows said it.
    #
    # A handler's own calls are reported plainly; a guard reached through a
    # module-level helper is reported as `helper → guard`, so the distinction
    # between "this handler checks" and "something it calls checks" survives
    # into the table rather than being flattened away.
    module_name = getattr(endpoint, "__module__", "") or ""
    functions = _module_functions(module_name)
    handler = functions.get(getattr(endpoint, "__name__", ""))

    if handler is None:
        # Not a module-level def (a closure, or a decorated wrapper). Fall back
        # to the original text scan rather than reporting nothing.
        try:
            source = inspect.getsource(endpoint)
        except (OSError, TypeError):
            source = ""
        for call in _AUTH_CALLS:
            if f"{call}(" in source:
                add(call)
        return ", ".join(names) or "none found — verify by hand"

    direct = _called_names(handler)
    for call in direct:
        if call in _AUTH_CALLS:
            add(call)

    for call in direct:
        if call in _AUTH_CALLS:
            continue
        helper_node = functions.get(call)
        if helper_node is None:
            continue
        # Grouped per helper — `helper → a, b` rather than `helper → a,
        # helper → b`. This is one cell of a table a person reads across.
        reached = [inner for inner in _called_names(helper_node) if inner in _AUTH_CALLS]
        if reached:
            add(f"{call} → {' + '.join(reached)}")

    return ", ".join(names) or "none found — verify by hand"


def _summary(endpoint) -> str:
    doc = inspect.getdoc(endpoint) or ""
    first = doc.strip().split("\n", 1)[0].strip()
    return first.replace("|", "\\|") or "—"


def _module(endpoint) -> str:
    mod = getattr(endpoint, "__module__", "") or ""
    return mod.rsplit(".", 1)[-1] if mod else "—"


def collect(app) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for route in app.routes:
        path = getattr(route, "path", "")
        methods = getattr(route, "methods", None)
        endpoint = getattr(route, "endpoint", None)
        if not path or not methods or endpoint is None:
            continue
        if any(path.startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        for method in sorted(m for m in methods if m in HTTP_METHODS):
            rows.append(
                {
                    "method": method,
                    "path": path,
                    "module": _module(endpoint),
                    "auth": _auth_dependencies(route, endpoint),
                    "summary": _summary(endpoint),
                }
            )
    rows.sort(key=lambda r: (r["module"], r["path"], r["method"]))
    return rows


VALID_CLASSES = {"covered", "gap", "internal", "redundant"}


def load_classification() -> dict[str, dict[str, str]]:
    """GT0's labels, keyed ``"METHOD /path"``.

    Kept beside this generator rather than inside its output because the output
    is regenerated: 158 rows of audit were filled into the table by hand once,
    and the next regeneration would have erased every one of them. Storing the
    judgement separately is what makes the audit survive its own tooling.

    A stale key — a label for an endpoint that no longer exists — is reported by
    `tests/test_gt0_classification_ratchet.py` rather than ignored here, because
    a route being deleted is exactly when its classification should be revisited.
    """
    if not CLASSIFICATION_PATH.exists():
        return {}
    data = json.loads(CLASSIFICATION_PATH.read_text(encoding="utf-8"))
    for key, entry in data.items():
        label = entry.get("class", "")
        if label not in VALID_CLASSES:
            raise SystemExit(f"{key}: {label!r} is not one of {sorted(VALID_CLASSES)}")
        if len(entry.get("notes", "")) < 8:
            raise SystemExit(f"{key}: labelled {label!r} with no reason")
    return data


def render(rows: list[dict[str, str]]) -> str:
    by_module: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_module.setdefault(row["module"], []).append(row)

    classification = load_classification()
    classified = sum(1 for row in rows if f"{row['method']} {row['path']}" in classification)

    out: list[str] = [
        "# Endpoint inventory (generated)",
        "",
        "Generated by `scripts/generate_endpoint_inventory.py`. **Do not edit by "
        "hand** — regenerate it. GT0 step 1 of "
        "[mcp-tool-surface-plan.md](../mcp-tool-surface-plan.md).",
        "",
        f"**{len(rows)} operations across {len(by_module)} modules.**",
        "",
        "**Auth column:** this codebase authenticates inside handler bodies rather "
        "than via FastAPI `Depends`, so the guard is recovered from the handler "
        "source. A guard reached through a module-level helper is written "
        "`helper → guard` — several modules authenticate that way, and reading "
        "only the handler's own calls reported them as unguarded. "
        "`_get_current_user` resolves an *optional* principal and is not a "
        "guard. `none found` still means exactly that — verify by hand before "
        "concluding an endpoint is public: resolution follows one level of "
        "indirection within the same module, so a guard behind two hops, or in "
        "another module, is not found here.",
        "",
        f"**{classified} of {len(rows)} operations classified.** `class` is "
        "`covered` / `gap` / `internal` / `redundant`, each with a reason, and "
        "GT0 closes only when zero rows are unclassified. Edit "
        "[endpoint-classification.json](../endpoint-classification.json), not "
        "this table — this file is regenerated and would discard the labels.",
        "",
    ]
    for module in sorted(by_module):
        module_rows = by_module[module]
        out.append(f"## `routes/{module}.py` — {len(module_rows)} operations")
        out.append("")
        out.append("| Method | Path | Auth dependency | Summary | class | notes |")
        out.append("|---|---|---|---|---|---|")
        for row in module_rows:
            label = classification.get(f"{row['method']} {row['path']}", {})
            out.append(
                f"| {row['method']} | `{row['path']}` | {row['auth']} "
                f"| {row['summary']} | {label.get('class', '')} "
                f"| {label.get('notes', '')} |"
            )
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    os.environ.setdefault("XCELSIOR_API_TOKEN", "inventory")
    from api import app

    rows = collect(app)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(rows), encoding="utf-8")
    modules = len({row["module"] for row in rows})
    print(f"Wrote {args.output} — {len(rows)} operations across {modules} modules")


if __name__ == "__main__":
    main()
