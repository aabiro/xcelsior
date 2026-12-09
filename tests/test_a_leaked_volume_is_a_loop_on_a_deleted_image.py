"""The leak finder names only loop devices on an unlinked volume image.

`api/scripts/volume_storage_leaks.py` runs as root on the NFS server and, with
`--release`, closes what it names, which finishes a deletion. So it must name
a deleted volume image under the export base and nothing else: not a live
volume, not a snap, not an image elsewhere that happens to be deleted.
"""

from __future__ import annotations

from pathlib import Path

from scripts import volume_storage_leaks as leaks

SCRIPT = Path(leaks.__file__)

# `losetup -J -O NAME,BACK-FILE` as prod printed it on 2026-12-09.
LISTING = {
    "loopdevices": [
        {"name": "/dev/loop1", "back-file": "/var/lib/snapd/snaps/flyway_4.snap"},
        {"name": "/dev/loop8", "back-file": "/exports/volumes/vol-88294dfff849.img (deleted)"},
        {"name": "/dev/loop3", "back-file": "/exports/volumes/vol-02ca52e5d40d.img"},
        {"name": "/dev/loop9", "back-file": "/srv/elsewhere/vol-1.img (deleted)"},
        {"name": "/dev/loop5", "back-file": "/exports/volumes/vol-5c893dcdcbd3.img (deleted)"},
    ]
}


def test_only_deleted_images_under_the_export_base_are_leaks():
    assert leaks.leaked_loops(LISTING, "/exports/volumes") == [
        ("/dev/loop8", "/exports/volumes/vol-88294dfff849.img"),
        ("/dev/loop5", "/exports/volumes/vol-5c893dcdcbd3.img"),
    ]


def test_a_live_volume_is_never_a_leak():
    live = {"loopdevices": [LISTING["loopdevices"][2]]}
    assert leaks.leaked_loops(live, "/exports/volumes") == []


def test_an_empty_listing_has_no_leaks():
    assert leaks.leaked_loops({}, "/exports/volumes") == []
    assert leaks.leaked_loops({"loopdevices": None}, "/exports/volumes") == []


def test_a_sibling_directory_with_the_same_prefix_is_not_the_export_base():
    other = {
        "loopdevices": [{"name": "/dev/loop2", "back-file": "/exports/volumes-old/x.img (deleted)"}]
    }
    assert leaks.leaked_loops(other, "/exports/volumes") == []


def test_listing_is_the_default_and_release_is_asked_for():
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'action="store_true"' in source
    assert '"cryptsetup", "close", "--deferred"' in source


def test_release_flushes_the_nfs_servers_cached_filehandles_after_the_close(monkeypatch):
    """The reference that held the leaks on prod was a cached NFS filehandle on
    the detached mount; the deferred close completes only once it is flushed."""
    import json as _json
    import subprocess as _subprocess

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = _json.dumps(LISTING) if cmd[0] == "losetup" else ""
        return _subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(leaks.subprocess, "run", fake_run)
    monkeypatch.setattr(
        leaks,
        "describe",
        lambda loop, image: leaks.Leak(loop, image, "xcelsior-vol-x", 1, True),
    )
    monkeypatch.setattr(leaks.os.path, "exists", lambda path: False)
    monkeypatch.setattr(leaks.time, "sleep", lambda s: None)

    assert leaks.main(["--release"]) == 0
    close = calls.index(["cryptsetup", "close", "--deferred", "xcelsior-vol-x"])
    flush = calls.index(["exportfs", "-f"])
    assert close < flush
