"""The two sample profiles an admin opens at /sample-profile.

Kestrel is one person's home pod and Fennick Compute is a partner's data
centre, both from the profile design, as far as a host can have come since
Xcelsior opened (``FOUNDED``): Elite, every badge but the year, a full rack,
a partner on core. Every date is on or after the founding and before ``now``,
and the tiers, badges and records follow from the same dates, so Zenith (365
days hosted) and the one-year badge show as the road ahead. An admin sees the
whole page as it looks when nothing is held back, as the owner or as a visitor.

Neither is an account and nothing here is stored. The page answers its own
reads from what this returns and keeps the admin's clicks (a star, a rack
move, an edit) in the browser tab. The figures that belong to the platform
are read from where every real profile reads them, so a sample never shows a
stale copy: the ladder's targets, payout days, perks and card art
(``hosts/ladder.py``), the badges and their rarity (``core/badges.py``), the
edit options (``core/profiles.py``), the pod's levels and perks and each
card's rate (``hosts/pod.py``), the README badge, the bench and worker
versions. Everything else (hours, reviews, names) is the sample's own.
"""

from __future__ import annotations

import datetime as dt
import random
import time
from typing import Any
from urllib.parse import quote

DAY = 86_400
HOUR = 3_600

#: Xcelsior opened on 2026-02-08 (UTC). No sample date falls before it.
FOUNDED = 1_770_508_800.0

#: The handles the samples answer to. ``core/usernames.py`` reserves both, so
#: no account can hold one and a sample never stands in for a person.
KESTREL = "kestrel"
FENNICK = "fennick"
HANDLES = (KESTREL, FENNICK)

#: Kestrel's record against the ladder: hosting since the first weeks, past
#: every Elite target and every Zenith target but its 365 days hosted.
_KESTREL_FACTS = {
    "days_hosted": 300,
    "counted_jobs": 3120,
    "success_pct": 99.6,
    "uptime_30d_pct": 99.93,
    "clean_days": 131,
}

#: Days since Fennick Compute listed its hall: Elite, on core since its 29th day.
_FENNICK_DAYS = 98

#: (gpu id, model, VRAM GB, machine, state, hours busy so far)
_KESTREL_GPUS: tuple[tuple[str, str, int, str, str, float | None], ...] = (
    ("sample-k-01", "RTX 5090", 32, "KESTREL-01", "busy", 6.2),
    ("sample-k-02", "RTX 5090", 32, "KESTREL-01", "idle", None),
    ("sample-k-03", "RTX 4090", 24, "KESTREL-02", "busy", 14.5),
    ("sample-k-04", "RTX 4090", 24, "KESTREL-02", "idle", None),
    ("sample-k-05", "RTX 4090", 24, "KESTREL-03", "busy", 2.7),
    ("sample-k-06", "RTX 3090", 24, "KESTREL-03", "idle", None),
    ("sample-k-07", "RTX 3090", 24, "KESTREL-04", "host", 1.0),
    ("sample-k-08", "RTX 4080 Super", 16, "KESTREL-04", "idle", None),
)

#: Sample bench figures per model: (fp16 TFLOPS, memory GB/s, PCIe host-to-device GB/s).
_BENCH = {
    "RTX 5090": (209.5, 1648.0, 53.1),
    "RTX 4090": (165.2, 938.0, 25.6),
    "RTX 3090": (71.0, 861.0, 24.9),
    "RTX 4080 Super": (104.6, 683.0, 25.2),
    "H100": (756.0, 3010.0, 54.8),
}
#: Each model under load: allocatable VRAM (GB), sustained SM clock (MHz), peak temperature (C).
_UNDER_LOAD = {
    "RTX 5090": (31.4, 2655, 71),
    "RTX 4090": (23.6, 2610, 68),
    "RTX 3090": (23.6, 1860, 74),
    "RTX 4080 Super": (15.6, 2700, 66),
    "H100": (79.1, 1755, 67),
}


def iso(at: float) -> str:
    return dt.datetime.fromtimestamp(at, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(at: float) -> str:
    return dt.datetime.fromtimestamp(at, dt.timezone.utc).strftime("%Y-%m-%d")


# ── What the platform owns, read from where every profile reads it ───


def _ladder(facts: dict, since: dict[str, float]) -> dict:
    """The ladder against its own targets: the tiers in ``since`` reached, the highest current."""
    from ladder import PERKS, TIER_KEYS, UNLOCKS, payout_weekdays, requirements

    current = max((TIER_KEYS.index(key) for key in since), default=0)
    steps = []
    for n, key in enumerate(TIER_KEYS):
        backdrop, frame = UNLOCKS[key]
        status = (
            "earned"
            if n < current
            else "current" if n == current else "next" if n == current + 1 else "ahead"
        )
        steps.append(
            {
                "key": key,
                "status": status,
                "payout_weekdays": list(payout_weekdays(key)),
                "since": iso(since[key]) if key in since else None,
                "requirements": requirements(key, facts),
                "perks": list(PERKS[key]),
                "unlocks": {"backdrop": backdrop, "frame": frame},
            }
        )
    return {"current": TIER_KEYS[current], "steps": steps}


def _badges(
    earned_at: dict[str, float], held_by: dict[str, float], progress: dict[str, dict]
) -> list[dict]:
    """Every badge in the catalog, with the catalog's rarity and threshold.

    A badge in ``earned_at`` is earned; any other stands where ``progress``
    says, and the one furthest toward is ``next``, as ``badges.badges_view``
    marks it.
    """
    from badges import CATALOG

    out = [
        {
            "key": b.key,
            "status": "earned" if b.key in earned_at else "locked",
            "earned_at": iso(earned_at[b.key]) if b.key in earned_at else None,
            "progress": None if b.key in earned_at else progress.get(b.key),
            "rarity": b.rarity,
            "held_by_pct": held_by.get(b.key),
            "requirement": (
                {"value": b.requirement[0], "unit": b.requirement[1]} if b.requirement else None
            ),
        }
        for b in CATALOG
    ]
    candidates = [
        (min(1.0, p["current"] / p["target"]), n)
        for n, p in enumerate(b["progress"] for b in out)
        if p is not None and p["target"]
    ]
    if candidates:
        out[max(candidates)[1]]["status"] = "next"
    return out


def _options(tier: str, host: dict, badges: list[dict]) -> dict:
    from profiles import _options as profile_options

    earned = [str(b["key"]) for b in badges if b["status"] == "earned"]
    return profile_options(tier, host, badges, earned)


def _pod_perks() -> dict[str, list[str]]:
    """The perks each pod level holds, so a rack move in the page levels the pod as the API would."""
    from pod import POD_LEVELS, pod_perks

    return {str(level): pod_perks(level) for level in (0, *POD_LEVELS)}


def _rate(model: str, vram_gb: int) -> dict:
    from pod import listed_rate

    return {
        "on_demand": listed_rate(model, vram_gb, "on_demand"),
        "spot": listed_rate(model, vram_gb, "spot"),
    }


def _checks_total() -> int:
    from release_facts import verification_check_count

    return verification_check_count()


def _protection(now: float, gpus: int) -> dict:
    """All five layers current. The host-reported versions are the sample's; the
    toolkit floor and the worker version are the platform's own."""
    from security import MINIMUM_VERSIONS

    checked = iso(now - 2 * HOUR)
    layers = [
        ("hardware", {"gpus_matched": gpus}),
        (
            "stack",
            {
                "runc": "1.2.6",
                "container_toolkit": MINIMUM_VERSIONS["nvidia_toolkit"],
                "container_toolkit_required": MINIMUM_VERSIONS["nvidia_toolkit"],
                "driver": "570.133.07",
                "docker": "28.1.1",
            },
        ),
        ("worker", {**_worker_version(), "signature_valid": True}),
    ]
    out = [{"key": k, "status": "ok", "checked_at": checked, "evidence": e} for k, e in layers]
    out += [
        {"key": k, "status": "ok", "checked_at": None, "evidence": {}}
        for k in ("container", "volumes")
    ]
    return {"checked_at": checked, "layers": out}


def _worker_version() -> dict:
    """The worker version every host runs now; left out if the file cannot be read."""
    from release_facts import worker_agent_version

    try:
        return {"worker_version": worker_agent_version()}
    except (OSError, RuntimeError, ValueError):
        return {}


def _badge_inline(profile: dict, models: list[str]) -> str:
    """The README badge the API would draw for this profile, as a data URI the page can show."""
    from profiles import badge_svg, badge_text

    return "data:image/svg+xml;charset=utf-8," + quote(badge_svg(*badge_text(profile, models)))


def _bench(gpu_id: str, model: str, ran_at: float, system: dict, concurrent: int) -> dict:
    from pod import bench_title
    from xcelsior_bench import BENCH_VERSION

    fp16, mem, pcie = _BENCH[model]
    vram, clock, temp = _UNDER_LOAD[model]
    return {
        "gpu_device_id": gpu_id,
        "title": bench_title(model),
        "ran_at": iso(ran_at),
        "bench_version": BENCH_VERSION,
        "verdict": "pass",
        "concurrent_gpus": concurrent,
        "allocatable_vram_gb": vram,
        "sustained_clock_mhz": clock,
        "peak_temp_c": temp,
        "thermal_throttle_pct": 0.0,
        "perf": {
            "fp16_tflops": {"value": fp16, "median": round(fp16 * 0.95, 1)},
            "memory_bandwidth_gbps": {"value": mem, "median": round(mem * 0.96)},
            "pcie_h2d_gbps": {"value": pcie, "median": round(pcie * 0.93, 1)},
        },
        "system": system,
    }


def _gpu(
    gpu_id: str,
    host_id: str,
    host_name: str,
    model: str,
    vram: int,
    state: str,
    busy_since: float | None,
    verified_at: float,
    benched_at: float,
    rate: dict,
    checks: int,
) -> dict:
    return {
        "gpu_device_id": gpu_id,
        "host_id": host_id,
        "model": model,
        "vram_gb": vram,
        "host_name": host_name,
        "state": state,
        "busy_since": iso(busy_since) if busy_since is not None and state == "busy" else None,
        "mine": False,
        "pause_pending": False,
        "checks_passed": checks,
        "checks_total": checks,
        "verified_at": iso(verified_at),
        "benched_at": iso(benched_at),
        "rate_micros_per_hour": rate,
        "notify_requested": False,
    }


def _record(rng: random.Random, now: float, days: int, hours: Any, months_from: float) -> dict:
    """``ProfileRecord``: a day per UTC day ending today, and hours per month."""
    out_days = []
    months: dict[str, float] = {}
    for i in range(days):
        at = now - (days - 1 - i) * DAY
        h = hours(i, rng)
        uptime = 100.0 if rng.random() > 0.08 else round(99.4 + rng.random() * 0.5, 2)
        out_days.append({"day": _day(at), "hours": h, "paused": False, "uptime_pct": uptime})
        if at >= months_from:
            month = _day(at)[:7]
            months[month] = months.get(month, 0) + h
    return {
        "days": out_days,
        "months": [{"month": m, "hours": round(h)} for m, h in sorted(months.items())],
    }


def _review(n: int, at: float, **fields: Any) -> dict:
    return {
        "id": n,
        "author": {"handle": None, "display_name": fields["name"], "avatar_url": None},
        "stars": fields.get("stars", 5),
        "body": fields["body"],
        "tags": fields.get("tags", []),
        "gpu_model": fields["model"],
        "job_seconds": int(fields["hours"] * HOUR),
        "created_at": iso(at),
        "reply": fields.get("reply"),
        "replied_at": iso(at + 5 * HOUR) if fields.get("reply") else None,
        "mine": False,
    }


def _praise(items: list[dict], scale: int) -> dict:
    from profiles import REVIEW_TAGS

    return {tag: scale * sum(1 for r in items if tag in r["tags"]) for tag in REVIEW_TAGS}


# ── Kestrel: one person's home pod ───────────────────────────────────


def _kestrel(now: float) -> dict:
    rng = random.Random(7)
    joined = now - _KESTREL_FACTS["days_hosted"] * DAY
    since = {
        "operator": joined,
        "veteran": joined + 31 * DAY,
        "elite": joined + 95 * DAY,
    }
    earned_at = {
        "founding": joined,
        "first_light": joined + 1 * DAY,
        "century": joined + 12 * DAY,
        "clean_30": joined + 31 * DAY,
        "hours_1k": joined + 58 * DAY,
        "always_on": joined + 64 * DAY,
        "marathon": joined + 80 * DAY,
        "clean_60": joined + 92 * DAY,
        "clean_90": joined + 122 * DAY,
        "hours_5k": joined + 241 * DAY,
    }
    progress = {
        "one_year": {"current": _KESTREL_FACTS["days_hosted"], "target": 365, "unit": "days"}
    }
    held_by = {
        "founding": 4.0,
        "first_light": 81.0,
        "century": 63.0,
        "hours_1k": 22.0,
        "hours_5k": 5.0,
        "clean_30": 34.0,
        "clean_60": 15.0,
        "clean_90": 11.0,
        "always_on": 17.0,
        "marathon": 9.0,
    }
    checks = _checks_total()
    gpus: dict[str, dict] = {}
    bench: dict[str, dict] = {}
    systems = {
        "KESTREL-01": ("AMD Ryzen 9 9950X", 16, 32, 192, "Gen 5 x16"),
        "KESTREL-02": ("AMD Ryzen 9 7950X", 16, 32, 128, "Gen 4 x16"),
        "KESTREL-03": ("AMD Ryzen 9 7950X", 16, 32, 128, "Gen 4 x16"),
        "KESTREL-04": ("Intel Core i9-14900K", 24, 32, 96, "Gen 4 x16"),
    }
    for gpu_id, model, vram, box, state, busy_hours in _KESTREL_GPUS:
        host_id = f"sample-{box.lower()}"
        busy_since = now - busy_hours * HOUR if busy_hours is not None else None
        benched = now - (2 + int(gpu_id[-1])) * DAY
        gpus[gpu_id] = _gpu(
            gpu_id,
            host_id,
            box,
            model,
            vram,
            state,
            busy_since,
            joined + 1 * DAY,
            benched,
            _rate(model, vram),
            checks,
        )
        cpu, cores, threads, ram, pcie = systems[box]
        system = {
            "pcie": pcie,
            "cpu": cpu,
            "cpu_cores": cores,
            "cpu_threads": threads,
            "ram_gb": ram,
            "disk": "2 TB NVMe",
            "disk_free_gb": 1_420,
            "network": "2.5 Gb/s",
        }
        bench[gpu_id] = _bench(gpu_id, model, benched, system, 2)
    free = sum(1 for g in gpus.values() if g["state"] == "idle")
    host = {
        "online": True,
        "last_report_at": iso(now - 20),
        "hold": False,
        "free_gpus": free,
        "pod_count": len(gpus),
    }
    stats = {
        "uptime_30d_pct": _KESTREL_FACTS["uptime_30d_pct"],
        "sla_target_pct": 99.5,
        "job_success_pct": _KESTREL_FACTS["success_pct"],
        "success_top_pct": 2,
        "hours_served": 9_870,
        "hours_served_7d": 142,
        "earned_micros": 6_412_000_000,
        "earned_7d_micros": 118_400_000,
        "clean_streak_days": _KESTREL_FACTS["clean_days"],
        "best_streak_days": _KESTREL_FACTS["clean_days"],
        "renters": 412,
        "repeat_renters": 188,
        "jobs_run": _KESTREL_FACTS["counted_jobs"],
        "jobs_7d": 61,
    }
    badges = _badges(earned_at, held_by, progress)
    profile = {
        "handle": KESTREL,
        "kind": "member",
        "card_number": "0007",
        "display_name": "Kestrel",
        "avatar_url": None,
        "is_public": True,
        "is_owner": True,
        "tagline": "A home-office pod. The lights stay on.",
        "about": (
            "Four boxes in a home office on fibre and a UPS. I keep them cool, patched and "
            "online, and I watch every long run to the end."
        ),
        "title": {"source": "tier", "key": "elite"},
        "backdrop": "nebula",
        "frame": "elite",
        "links": {"github": "", "huggingface": "", "website": "kestrel.example"},
        "presence": {"state": "online", "last_seen_at": None},
        "host": host,
        "tier": "elite",
        "stats": stats,
        "show_earnings": True,
        "facts": {
            "location": {"country": "CA", "subdivision": "ON", "subdivision_name": "Ontario"},
            "joined_at": iso(joined),
            "founding": True,
            "sla_tier": "secure",
            "sla_target_pct": 99.5,
            "identity_verified": True,
            "payouts_verified": True,
            "gpus_verified": len(gpus),
            "gpus_total": len(gpus),
        },
        "badges": badges,
        "showcase": ["founding", "hours_5k", "clean_90"],
        "ladder": _ladder(_KESTREL_FACTS, since),
        "road_ahead": None,
        "protection": _protection(now, len(gpus)),
        "stars": {"count": 2_481, "starred_by_me": False},
        "viewer": {"signed_in": True, "can_message": False, "can_star": False, "blocked": False},
        "partner": None,
        "share": {},
    }
    profile["share"] = _share(KESTREL, profile, [g["model"] for g in gpus.values()])
    from pod import POD_LEVELS, pod_perks

    pod = {
        "bays": list(gpus),
        "tray": [],
        "gpus": gpus,
        "count": len(gpus),
        "level": POD_LEVELS[-1],
        "perks": pod_perks(POD_LEVELS[-1]),
        "host": host,
    }

    def hours(i: int, r: random.Random) -> float:
        return float(min(24 * 8, round(60 + r.random() * 90 + i * 0.12)))

    record = _record(rng, now, _KESTREL_FACTS["days_hosted"] + 1, hours, joined)
    record["job_lengths"] = {"under_1h": 1210, "h1_to_8": 1302, "h8_to_24": 486, "multi_day": 122}

    items = [
        _review(
            12,
            now - 26 * HOUR,
            name="Mira",
            body="Ran a 14 h fine-tune overnight. Not one hiccup, and it finished early.",
            tags=["uptime", "speed"],
            model="RTX 5090",
            hours=14,
            reply="Glad it went clean. The 5090 is yours any night.",
        ),
        _review(
            11,
            now - 3 * DAY,
            name="Tomasz",
            body="Third run here. Same card, same speed, every time.",
            tags=["value", "uptime"],
            model="RTX 4090",
            hours=3,
        ),
        _review(
            10,
            now - 6 * DAY,
            name="Ana",
            body="Two 5090s on one box with room to spare. Exactly what my sweep needed.",
            tags=["card_choice", "speed"],
            model="RTX 5090",
            hours=9,
            reply="Thanks Ana. Both are on the same PCIe 5 board, so the pair stays fast.",
        ),
        _review(
            9,
            now - 9 * DAY,
            name="Devon",
            body="Long eval run, three days straight. It never dropped.",
            tags=["uptime"],
            model="RTX 4090",
            hours=72,
        ),
        _review(
            8,
            now - 13 * DAY,
            name="Priya",
            stars=4,
            body="Fast and steady. The image took a minute longer to pull than I expected.",
            tags=["speed"],
            model="RTX 3090",
            hours=5,
            reply="Fair point. I have since added a local cache for the common images.",
        ),
        _review(
            7,
            now - 18 * DAY,
            name="Jonas",
            body="Cheapest 24 GB I could find that actually stayed up.",
            tags=["value", "uptime"],
            model="RTX 3090",
            hours=11,
        ),
        _review(
            6,
            now - 25 * DAY,
            name="Lea",
            body="Booked the 4080 Super for a quick test and kept it all afternoon.",
            tags=["value"],
            model="RTX 4080 Super",
            hours=4,
        ),
        _review(
            5,
            now - 33 * DAY,
            name="Sam",
            body="Checkpointed every hour and never needed one.",
            tags=["uptime"],
            model="RTX 4090",
            hours=19,
        ),
    ]
    reviews = {
        "count": 214,
        "praise": _praise(items, 17),
        "renters": stats["renters"],
        "repeat_renters": stats["repeat_renters"],
        "models": sorted({r["gpu_model"] for r in items}),
        "items": items,
        "eligibility": {
            "job_id": "sample-job-kestrel",
            "gpu_model": "RTX 4090",
            "job_seconds": 5 * HOUR,
            "ended_at": iso(now - 3 * HOUR),
        },
    }
    regulars = {
        "renters": stats["renters"],
        "returning": stats["repeat_renters"],
        "people": [
            {"handle": h, "display_name": n, "avatar_url": None, "runs": runs, "since": iso(s)}
            for h, n, runs, s in (
                ("mira-ml", "Mira", 41, joined + 20 * DAY),
                ("tomasz-k", "Tomasz", 33, joined + 44 * DAY),
                ("ana-r", "Ana", 27, joined + 70 * DAY),
                ("devon-labs", "Devon", 19, joined + 120 * DAY),
                ("priya-n", "Priya", 12, joined + 200 * DAY),
                ("jonas-v", "Jonas", 9, joined + 260 * DAY),
                ("lea-p", "Lea", 7, joined + 280 * DAY),
            )
        ],
        # Everyone who rented here without a public profile: counted, not named.
        "others": stats["renters"] - 7,
    }
    activity = [
        ("rented", "sample-k-05", now - 2.7 * HOUR, {}, False),
        ("host_using", "sample-k-07", now - 1 * HOUR, {}, False),
        ("finished", "sample-k-02", now - 4 * HOUR, {"hours": 9}, False),
        ("rented", "sample-k-01", now - 6.2 * HOUR, {}, False),
        ("finished", "sample-k-04", now - 9 * HOUR, {"hours": 14}, False),
        ("rented", "sample-k-03", now - 14.5 * HOUR, {}, False),
        ("verified", "sample-k-08", now - 2 * DAY, {}, False),
        ("racked", "sample-k-08", now - 2 * DAY, {"bay": 8}, True),
        ("pod_level", None, now - 2 * DAY, {"level": 8}, False),
        ("online_again", "sample-k-06", now - 5 * DAY, {"minutes": 3}, False),
    ]
    return {
        "profile": profile,
        "options": _options("elite", host, badges),
        "pod": pod,
        "pod_perks": _pod_perks(),
        "record": record,
        "reviews": reviews,
        "regulars": regulars,
        "activity": [
            {
                "id": f"sample-a-{n}",
                "at": iso(at),
                "gpu_device_id": gpu,
                "kind": kind,
                "params": params,
                "mine": False,
                "owner_only": owner_only,
            }
            for n, (kind, gpu, at, params, owner_only) in enumerate(activity)
        ],
        "bench": bench,
        "hosts": [],
    }


# ── Fennick Compute: a partner's data centre ─────────────────────────


def _fennick(now: float) -> dict:
    rng = random.Random(11)
    listed = now - _FENNICK_DAYS * DAY
    checks = _checks_total()
    model, vram = "H100", 80
    rate = _rate(model, vram)
    racks, nodes, per_node = 4, 8, 8
    draining = "sample-fennick-c06"
    gpus: dict[str, dict] = {}
    bench: dict[str, dict] = {}
    hosts: list[dict] = []
    system = {
        "pcie": "Gen 5 x16",
        "cpu": "AMD EPYC 9654",
        "cpu_cores": 96,
        "cpu_threads": 192,
        "ram_gb": 2_048,
        "disk": "30 TB NVMe",
        "disk_free_gb": 24_100,
        "network": "400 Gb/s",
    }
    for r in range(racks):
        for n in range(nodes):
            name = f"FENNICK-{'ABCD'[r]}{n + 1:02d}"
            host_id = f"sample-fennick-{'abcd'[r]}{n + 1:02d}"
            hosts.append(
                {
                    "host_id": host_id,
                    "hostname": name,
                    "version": 1,
                    "ip": "",
                    "gpu_model": model,
                    "vram_gb": vram,
                    "status": "draining" if host_id == draining else "active",
                    "cost_per_hour": 0,
                    "gpu_count": per_node,
                    "admitted": True,
                    "verified": True,
                }
            )
            bench[host_id] = _bench("", model, now - 3 * DAY, system, per_node)
            for g in range(per_node):
                gpu_id = f"sample-f-{'abcd'[r]}{n + 1:02d}-{g}"
                busy = host_id != draining and rng.random() < (0.55 if r == 3 else 0.82)
                state = "busy" if busy else ("hold" if host_id == draining else "idle")
                gpus[gpu_id] = _gpu(
                    gpu_id,
                    host_id,
                    name,
                    model,
                    vram,
                    state,
                    now - rng.uniform(0.5, 60) * HOUR if busy else None,
                    listed + 2 * DAY,
                    now - 3 * DAY,
                    rate,
                    checks,
                )
    free = sum(1 for g in gpus.values() if g["state"] == "idle")
    host = {
        "online": True,
        "last_report_at": iso(now - 15),
        "hold": False,
        "free_gpus": free,
        "pod_count": len(gpus),
    }
    stats = {
        "uptime_30d_pct": 99.96,
        "sla_target_pct": 99.9,
        "job_success_pct": 99.4,
        "success_top_pct": 1,
        "hours_served": 444_000,
        "hours_served_7d": 38_000,
        "earned_micros": None,
        "earned_7d_micros": None,
        "clean_streak_days": 90,
        "best_streak_days": 90,
        "renters": 61,
        "repeat_renters": 44,
        "jobs_run": 48_230,
        "jobs_7d": 3_410,
    }
    #: Days after listing each badge was reached: 256 GPUs serve 5,000 hours in
    #: a day, and a clean streak or a month at 99.5% takes the days it names.
    reached = {
        "founding": 0,
        "first_light": 1,
        "century": 1,
        "hours_1k": 1,
        "hours_5k": 2,
        "marathon": 3,
        "clean_30": 31,
        "always_on": 31,
        "clean_60": 61,
        "clean_90": 91,
    }
    earned_at = {key: listed + days * DAY for key, days in reached.items()}
    progress = {"one_year": {"current": _FENNICK_DAYS, "target": 365, "unit": "days"}}
    badges = _badges(earned_at, {}, progress)
    profile = {
        "handle": FENNICK,
        "kind": "partner",
        "card_number": "P-003",
        "display_name": "Fennick Compute",
        "avatar_url": None,
        "is_public": True,
        "is_owner": True,
        "tagline": "256 H100s on core, under our own Slurm and Kubernetes.",
        "about": (
            "A Tier III hall with four racks of H100 SXM nodes on an InfiniBand fabric. Three "
            "racks train under Slurm, one serves under Kubernetes."
        ),
        "title": {"source": "tier", "key": "elite"},
        "backdrop": "foil",
        "frame": "elite",
        "links": {"github": "", "huggingface": "", "website": "fennick.example"},
        "presence": {"state": "online", "last_seen_at": None},
        "host": host,
        "tier": "elite",
        "stats": stats,
        "show_earnings": False,
        "facts": {
            "location": {"country": "DE", "subdivision": "HE", "subdivision_name": "Hesse"},
            "joined_at": iso(listed),
            "founding": True,
            "sla_tier": "secure",
            "sla_target_pct": 99.9,
            "identity_verified": True,
            "payouts_verified": True,
            "gpus_verified": len(gpus),
            "gpus_total": len(gpus),
        },
        "badges": badges,
        "showcase": ["hours_5k", "clean_90", "founding"],
        "ladder": None,
        "road_ahead": None,
        "protection": _protection(now, len(gpus)),
        "stars": {"count": 3_906, "starred_by_me": False},
        "viewer": {"signed_in": True, "can_message": False, "can_star": False, "blocked": False},
        "partner": {
            "declared": [
                {"key": "fabric", "value": "InfiniBand NDR, fat tree"},
                {"key": "switches", "value": "12"},
                {"key": "shared_storage", "value": "2 PB parallel filesystem"},
                {"key": "facility", "value": "Tier III"},
            ],
            "observed": {
                "hosts": len(hosts),
                "gpus": len(gpus),
                "gpus_verified": len(gpus),
                "uptime_30d_pct": stats["uptime_30d_pct"],
                "job_success_pct": stats["job_success_pct"],
                "hours_served": stats["hours_served"],
            },
            "team": [
                {"handle": h, "display_name": n, "avatar_url": None, "role": role}
                for h, n, role in (
                    ("mkoenig", "Mara Koenig", "owner"),
                    ("jsato", "Jun Sato", "admin"),
                    ("arossi", "Alba Rossi", "member"),
                    ("ltran", "Linh Tran", "member"),
                    ("pnair", "Priya Nair", "viewer"),
                )
            ],
            "path": [
                {"stage": "listed", "reached_at": iso(listed)},
                {"stage": "verified", "reached_at": iso(listed + 2 * DAY)},
                {"stage": "core", "reached_at": iso(listed + 29 * DAY)},
            ],
        },
        "share": {},
    }
    profile["share"] = _share(FENNICK, profile, [model])
    pod = {
        "bays": [],
        "tray": [],
        "gpus": gpus,
        "count": len(gpus),
        "level": 0,
        "perks": [],
        "host": host,
    }

    def hours(i: int, r: random.Random) -> float:
        return float(round(len(gpus) * 24 * (0.68 + r.random() * 0.18)))

    record = _record(rng, now, _FENNICK_DAYS, hours, listed)
    record["job_lengths"] = {
        "under_1h": 21_400,
        "h1_to_8": 18_900,
        "h8_to_24": 5_600,
        "multi_day": 2_330,
    }
    items = [
        _review(
            4,
            now - 2 * DAY,
            name="Northwind Research",
            body="Seven-day pretraining run across 64 GPUs. Not one node fell out.",
            tags=["uptime", "card_choice"],
            model=model,
            hours=168,
            reply="Thank you. Rack B is yours whenever the next run is ready.",
        ),
        _review(
            3,
            now - 8 * DAY,
            name="Halden AI",
            body="Our Slurm scripts ran unchanged. Queue to running in under a minute.",
            tags=["speed"],
            model=model,
            hours=31,
        ),
        _review(
            2,
            now - 15 * DAY,
            name="Orbit Labs",
            body="Inference on their Kubernetes rack has been rock solid for a month.",
            tags=["uptime", "value"],
            model=model,
            hours=720,
        ),
    ]
    reviews = {
        "count": 67,
        "praise": {"uptime": 41, "speed": 28, "card_choice": 33, "value": 19},
        "renters": stats["renters"],
        "repeat_renters": stats["repeat_renters"],
        "models": [model],
        "items": items,
        "eligibility": None,
    }
    return {
        "profile": profile,
        "options": _options("elite", host, badges),
        "pod": pod,
        "pod_perks": _pod_perks(),
        "record": record,
        "reviews": reviews,
        "regulars": {
            "renters": stats["renters"],
            "returning": stats["repeat_renters"],
            "people": [],
            "others": stats["renters"],
        },
        "activity": [],
        "bench": bench,
        "hosts": hosts,
    }


def _share(handle: str, profile: dict, models: list[str]) -> dict:
    from profiles import site_origin

    origin = site_origin()
    counts: dict[str, int] = {}
    for m in models:
        counts[m] = counts.get(m, 0) + 1
    ranked = sorted(counts, key=lambda m: (-counts[m], m))
    return {
        "url": f"{origin}/@{handle}",
        "badge_svg_url": f"{origin}/@{handle}/badge.svg",
        "badge_inline": _badge_inline(profile, ranked),
    }


def sample_profiles(now: float | None = None) -> dict:
    """``{"kestrel": SampleWorld, "fennick": SampleWorld}`` for the admin's sample page."""
    at = float(now if now is not None else time.time())
    return {KESTREL: _kestrel(at), FENNICK: _fennick(at)}
