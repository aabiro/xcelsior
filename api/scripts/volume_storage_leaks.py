#!/usr/bin/env python3
"""List, and on request release, encrypted volumes whose image is already deleted.

Run on the NFS server as root (it reads `losetup` and `/sys`; stdlib only, so
it runs on the host's own Python):

    python3 api/scripts/volume_storage_leaks.py            # list
    python3 api/scripts/volume_storage_leaks.py --release  # deferred close

Before 2026-12-09 a volume's teardown unmounted lazily, closed its mapping
with the error discarded, and unlinked the image regardless. When the
filesystem was still referenced the close failed, and the mapping and its loop
device kept the deleted image's blocks allocated with nothing left to retry
(four deleted volumes, about 28 GB on prod). Teardown now closes deferred.

A leak here is a loop device under the export base whose backing image is
already unlinked. Its volume is deleted: the image has no name, and the
deletion destroyed its key. `--release` asks the kernel to remove each mapping
(`cryptsetup close --deferred`): at once when nothing holds it, otherwise when
the last reference goes. The loop device is autoclear, so the blocks are freed
with it. Releasing finishes a deletion the customer already asked for; nothing
readable is lost, but it cannot be undone.

The reference that held them on prod was the NFS server's filehandle cache: a
host that had mounted the volume left a cached filehandle on the detached
mount, and it did not expire on its own. `--release` therefore flushes the
export caches (`exportfs -f`) after the close; they refill from mountd on the
next request for a live volume.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

EXPORT_BASE = os.environ.get("XCELSIOR_NFS_EXPORT_BASE", "/exports/volumes")
DELETED = " (deleted)"


@dataclass(frozen=True)
class Leak:
    loop: str
    image: str
    mapping: str | None
    open_count: int | None
    filesystem_alive: bool


def leaked_loops(losetup: dict, export_base: str = EXPORT_BASE) -> list[tuple[str, str]]:
    """(loop device, image) for each loop on a deleted image under the export base."""
    prefix = export_base.rstrip("/") + "/"
    found = []
    for device in losetup.get("loopdevices") or []:
        backing = str(device.get("back-file") or "")
        if backing.startswith(prefix) and backing.endswith(DELETED):
            found.append((str(device["name"]), backing[: -len(DELETED)]))
    return found


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def describe(loop: str, image: str) -> Leak:
    name = os.path.basename(loop)
    holders = (
        sorted(os.listdir(f"/sys/block/{name}/holders"))
        if os.path.isdir(f"/sys/block/{name}/holders")
        else []
    )
    if not holders:
        return Leak(loop, image, None, None, False)
    dm = holders[0]
    mapping = _read(f"/sys/block/{dm}/dm/name")
    open_count = None
    if mapping:
        info = subprocess.run(
            ["dmsetup", "info", "-c", "--noheadings", "-o", "open", mapping],
            capture_output=True,
            text=True,
            check=False,
        )
        if info.returncode == 0 and info.stdout.strip().isdigit():
            open_count = int(info.stdout.strip())
    return Leak(loop, image, mapping, open_count, os.path.isdir(f"/sys/fs/ext4/{dm}"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--release",
        action="store_true",
        help="close each leaked mapping, deferred (finishes the deletion; cannot be undone)",
    )
    args = parser.parse_args(argv)

    listing = subprocess.run(
        ["losetup", "-J", "-O", "NAME,BACK-FILE"], capture_output=True, text=True, check=True
    )
    leaks = [
        describe(loop, image) for loop, image in leaked_loops(json.loads(listing.stdout or "{}"))
    ]
    if not leaks:
        print("no leaked volume storage")
        return 0
    for leak in leaks:
        state = "held" if leak.open_count else "free to close" if leak.mapping else "no mapping"
        print(
            f"{leak.loop}  {os.path.basename(leak.image)}  mapping={leak.mapping or '-'}  "
            f"open={leak.open_count if leak.open_count is not None else '-'}  "
            f"filesystem={'alive' if leak.filesystem_alive else 'gone'}  {state}"
        )
    if not args.release:
        print(f"{len(leaks)} leaked; --release closes them (deferred)")
        return 1
    failed = 0
    closes = {}
    for leak in leaks:
        if not leak.mapping:
            continue
        closes[leak.mapping] = subprocess.run(
            ["cryptsetup", "close", "--deferred", leak.mapping],
            capture_output=True,
            text=True,
            check=False,
        )
    # Drop the NFS server's cached filehandles on the detached mounts, the
    # reference that kept them alive; a deferred close then completes.
    subprocess.run(["exportfs", "-f"], capture_output=True, text=True, check=False)
    for _ in range(10):  # the kernel removes them within a few seconds
        if not any(os.path.exists(f"/dev/mapper/{m}") for m in closes):
            break
        time.sleep(1)
    for mapping, done in closes.items():
        gone = not os.path.exists(f"/dev/mapper/{mapping}")
        print(
            f"{mapping}: "
            + (
                "removed"
                if gone
                else (
                    "removal deferred until released"
                    if done.returncode == 0
                    else f"close failed: {done.stderr.strip()}"
                )
            )
        )
        failed += done.returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
