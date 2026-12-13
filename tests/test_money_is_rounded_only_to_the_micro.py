"""Money is rounded only to the micro, never to four decimals.

Money is integer micros in storage and arithmetic (AGENTS.md), and the
definitive billing rules round a bill once, to the micro. ``round(x, 4)`` on a
CAD amount or rate kept a hundred-micro precision beside the micro one, so a
quote, a page and a bill could disagree. A float-typed amount or rate that must
be rounded goes through ``money.round_to_micro``. Every ``round(x, 4)`` left is
named below, with what it rounds, and none of them is money.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("api", "auth", "billing", "control_plane", "core", "hosts", "privacy", "workers")
SKIP_PARTS = {"node_modules", "migrations", "tests", "frontend", "mcp", "mcp-cli", "wizard"}

#: (file, the expression rounded): not money, or money already at the micro.
NOT_MONEY = {
    ("api/routes/control_plane_v1.py", "min(1.0, elapsed / time_limit)"),  # progress
    ("api/routes/control_plane_v1.py", "count / previous"),  # funnel ratio
    ("api/routes/health.py", "cold / total_infer"),  # cold-start ratio
    ("api/routes/sla.py", "record.uptime_pct"),
    ("api/routes/sla.py", "uptime_30d"),
    ("api/routes/sla.py", "uptime"),
    ("api/routes/sla.py", "rec.uptime_pct"),
    ("control_plane/capacity.py", "max(0.0, min(total, total - used))"),  # GB
    ("control_plane/capacity.py", "float(expected_free_gb) - float(current_free_gb)"),
    ("core/admin_investor.py", "daily_gpu.get(day, 0.0) / 3600"),  # GPU hours
    ("core/reputation.py", "bayesian"),
    ("core/reputation.py", "alpha"),
    ("core/reputation.py", "prior"),
    ("core/reputation.py", "success_rate"),
    ("core/reputation.py", "confidence"),
    ("core/reputation.py", "termination_rate"),
    ("core/reputation.py", "reliability"),
    ("hosts/host_evidence.py", "1 - n_faults / n_ended"),
    ("workers/mining_response.py", "1.0 - miss"),
    ("workers/mining_response.py", "min(1.0, c + max(0.0, min(S5_MAX, prior)))"),
    ("workers/scheduler.py", "max(0.0, min(total, free - amount_gb))"),  # VRAM GB
    ("workers/scheduler.py", "max(0.0, min(total, free + amount_gb))"),
    ("workers/slurm_billing.py", "drift"),  # a percentage
    ("workers/xcelsior_bench.py", "min(p50 / peak, 1.0)"),
    ("workers/xcelsior_bench.py", "sum((1 for b in bits if b & THERMAL_FAULT_MASK)) / n"),
    ("workers/xcelsior_bench.py", "sum((1 for b in bits if b & POWER_FAULT_MASK)) / n"),
    (
        "workers/xcelsior_bench.py",
        "sum((1 for b in bits if b & THROTTLE_BITS['sw_power_cap'])) / n",
    ),
    ("workers/xcelsior_bench.py", "sum((1 for b in bits if b & bit)) / n"),
    # Cents to four places is the micro: 0.0001 cents is 0.000001 CAD.
    ("api/serverless/metering.py", "rate_sec * 100.0"),
    # Serving KPIs and model evaluation, not money.
    ("api/scripts/capture_live_proxy_served_kpi.py", "total_cached / total_in"),
    ("api/scripts/capture_live_served_kpi.py", "total_cached / total_in"),
    ("api/scripts/capture_live_speculative_proxy.py", "accepted / draft"),
    ("api/scripts/live_vllm_common.py", "accepted / draft"),
    ("api/scripts/live_vllm_e2e.py", "accepted / (accepted + rejected)"),
    ("api/scripts/live_vllm_e2e.py", "accepted / draft"),
    ("api/scripts/mcp_tool_eval.py", "1.0 - abstention_rate"),
    ("api/scripts/mcp_tool_eval.py", "abstention_rate"),
    ("api/scripts/mcp_tool_eval.py", "estimated_cost_usd(args.model)"),  # an eval's LLM spend
    ("api/scripts/mcp_tool_eval.py", "rate"),
    ("api/scripts/mcp_tool_eval.py", "resolution"),
    ("api/scripts/mcp_tool_eval.py", "standard_error"),
    ("api/serverless/kv_kpi.py", "total_cached / total_in"),
    ("api/serverless/observability.py", "(len(completed) + proxy_success) / denom"),
    ("api/serverless/observability.py", "len(failed) / denom"),
    ("api/serverless/observability.py", "total_cached_tokens / total_in_tokens"),
    ("api/serverless/speculative_gate.py", "float(acceptance_rate)"),
    ("api/serverless/speculative_gate.py", "mean_rate"),
    ("api/serverless/speculative_gate.py", "rate"),
}


def _four_decimal_roundings() -> set[tuple[str, str]]:
    found = set()
    for package in PACKAGES:
        for path in (ROOT / package).rglob("*.py"):
            if SKIP_PARTS & set(path.relative_to(ROOT).parts):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "round"
                    and len(node.args) == 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == 4
                ):
                    found.add((path.relative_to(ROOT).as_posix(), ast.unparse(node.args[0])))
    return found


def test_nothing_rounds_money_to_four_decimals():
    unnamed = sorted(_four_decimal_roundings() - NOT_MONEY)
    assert not unnamed, (
        "round(x, 4) found. Money rounds to the micro: use money.round_to_micro, or "
        f"compute in integer micros. If it is not money, name it in NOT_MONEY: {unnamed}"
    )


def test_every_named_exception_still_exists():
    assert not sorted(NOT_MONEY - _four_decimal_roundings())


def test_round_to_micro_rounds_half_up_to_six_decimals():
    from money import round_to_micro

    assert round_to_micro(0.1234565) == 0.123457
    assert round_to_micro("1.0000005") == 1.000001
    assert round_to_micro(3.6) == 3.6
