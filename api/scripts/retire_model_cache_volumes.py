#!/usr/bin/env python3
"""Retire NFS model cache volumes that managed vLLM endpoints no longer need.

Since every host runs agent 2.5.1, a managed vLLM endpoint keeps its model cache
on the host that runs it and new endpoints get no NFS cache volume
(``serverless.cache.keeps_model_cache_on_host``). The volumes made before then
are still billed as storage. This retires named ones:

1. Refuses a volume that is not a platform model cache (its name must start
   with ``slvr-cache-``), one still attached to an instance, or one a live
   endpoint other than a managed vLLM one still uses.
2. Clears ``cache_volume_id`` on every endpoint that names it, so no new worker
   is told to mount it.
3. Deletes it (storage removed, billing stopped) once no unfinished job lists
   it; until then it says which jobs, and running it again later finishes.

Preview by default; ``--apply`` acts. Run in the API container:

  docker exec -i xcelsior-api-1 python api/scripts/retire_model_cache_volumes.py VOL [VOL ...]
  docker exec -i xcelsior-api-1 python api/scripts/retire_model_cache_volumes.py VOL [VOL ...] --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, *(ROOT / d for d in ("api", "workers", "core", "billing", "auth", "hosts"))):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from psycopg.rows import dict_row  # noqa: E402

LIVE_VOLUME = ("available", "attached")


def _terminal_job_statuses() -> list[str]:
    from events import TERMINAL_STATES

    return sorted(str(getattr(state, "value", state)) for state in TERMINAL_STATES)


def inspect_volume(conn, volume_id: str) -> dict:
    """What retiring this volume would do, and whether anything forbids it."""
    from serverless.cache import keeps_model_cache_on_host
    from volumes import PLATFORM_CACHE_PREFIX

    report: dict = {"volume_id": volume_id, "refused": [], "waiting_for_jobs": []}
    vol = conn.execute(
        "SELECT volume_id, owner_id, name, status, size_gb FROM volumes WHERE volume_id = %s",
        (volume_id,),
    ).fetchone()
    if not vol:
        report["refused"].append("no such volume")
        return report
    report.update(
        owner_id=vol["owner_id"], name=vol["name"], status=vol["status"], size_gb=vol["size_gb"]
    )
    if not str(vol["name"] or "").startswith(PLATFORM_CACHE_PREFIX):
        report["refused"].append(
            f"not a platform model cache (name must start {PLATFORM_CACHE_PREFIX})"
        )
    endpoints = conn.execute(
        """SELECT endpoint_id, owner_id, mode, managed_engine, status
             FROM serverless_endpoints WHERE cache_volume_id = %s ORDER BY endpoint_id""",
        (volume_id,),
    ).fetchall()
    report["endpoints"] = [dict(e) for e in endpoints]
    for e in endpoints:
        if e["owner_id"] != vol["owner_id"]:
            report["refused"].append(f"endpoint {e['endpoint_id']} belongs to another owner")
        if e["status"] != "deleted" and not keeps_model_cache_on_host(
            e["mode"], e["managed_engine"]
        ):
            report["refused"].append(
                f"endpoint {e['endpoint_id']} is not a managed vLLM endpoint and still needs it"
            )
    attached = conn.execute(
        "SELECT instance_id FROM volume_attachments WHERE volume_id = %s AND detached_at = 0",
        (volume_id,),
    ).fetchall()
    if attached:
        report["refused"].append(
            "attached to " + ", ".join(str(a["instance_id"]) for a in attached)
        )
    jobs = conn.execute(
        """SELECT job_id, status FROM jobs
            WHERE (spec->'volume_ids' ? %s OR payload->'volume_ids' ? %s)
              AND status <> ALL(%s) ORDER BY job_id""",
        (volume_id, volume_id, _terminal_job_statuses()),
    ).fetchall()
    report["waiting_for_jobs"] = [f"{j['job_id']} ({j['status']})" for j in jobs]
    return report


def retire(volume_ids: list[str], *, apply: bool, pool=None, engine=None) -> list[dict]:
    if pool is None:
        from db import _get_pg_pool

        pool = _get_pg_pool()
    results = []
    for volume_id in volume_ids:
        with pool.connection() as conn:
            conn.row_factory = dict_row
            report = inspect_volume(conn, volume_id)
            report["cleared_endpoints"] = 0
            report["deleted"] = False
            if report["refused"] or not apply:
                conn.rollback()
                results.append(report)
                continue
            report["cleared_endpoints"] = conn.execute(
                "UPDATE serverless_endpoints SET cache_volume_id = NULL, updated_at = "
                "EXTRACT(EPOCH FROM clock_timestamp()) WHERE cache_volume_id = %s",
                (volume_id,),
            ).rowcount
            conn.commit()
        if report["status"] in LIVE_VOLUME and not report["waiting_for_jobs"]:
            if engine is None:
                from volumes import get_volume_engine

                engine = get_volume_engine()
            engine.delete_volume(volume_id, report["owner_id"])
            report["deleted"] = True
        results.append(report)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("volume_ids", nargs="+")
    parser.add_argument("--apply", action="store_true", help="act; without it, only preview")
    args = parser.parse_args()
    results = retire(args.volume_ids, apply=args.apply)
    print(json.dumps(results, indent=2, default=str))
    return 1 if any(r["refused"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
