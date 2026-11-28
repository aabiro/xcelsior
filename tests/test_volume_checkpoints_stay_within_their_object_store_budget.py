"""Volume checkpoints read and store only what the operator's budgets allow.

Object stores bill, or cap, both what a bucket holds and what is read back out
of it. The checkpoint tool therefore checks the bucket's stored bytes before
each upload and records every read in `volume_checkpoint_reads` before it
starts: the read-back that verifies an upload, a fetch, and a restore, which
reserves all its volumes at once. Nothing is copied until both budgets are set.

The round trip below runs the real archive, layout check, upload, read-back,
download and publish code against an in-memory bucket.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import tarfile
import uuid

import psycopg
import pytest

from scripts.migrate_nfs_to_object import (
    READ_BUDGET,
    STORAGE_BUDGET,
    _check_archive,
    reserve_read,
    restore_export,
    stage_volume,
)
from workers.object_storage import ObjectStorageError, ObjectStoreBackend

VOLUME = "vol-" + "0" * 12


class _Body:
    def __init__(self, data: bytes):
        self.data = data

    def iter_chunks(self, chunk_size: int):
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start : start + chunk_size]

    def close(self) -> None:
        pass


class _Bucket:
    """The S3 calls the backend makes, held in memory."""

    def __init__(self, held: int = 0):
        self.objects: dict[str, tuple[bytes, dict]] = {}
        self.held = held
        self.uploads = 0
        self.reads = 0

    def upload_file(self, path, bucket, key, ExtraArgs):
        self.uploads += 1
        self.objects[key] = (Path(path).read_bytes(), ExtraArgs["Metadata"])

    def head_object(self, Bucket, Key):
        data, metadata = self.objects[Key]
        return {"ContentLength": len(data), "Metadata": metadata}

    def get_object(self, Bucket, Key):
        self.reads += 1
        data, metadata = self.objects[Key]
        return {"Body": _Body(data), "ContentLength": len(data), "Metadata": metadata}

    def get_paginator(self, name):
        bucket = self

        class Pages:
            def paginate(self, **_):
                if name == "list_object_versions":
                    sizes = [{"Size": len(data)} for data, _ in bucket.objects.values()]
                    return [{"Versions": [{"Size": bucket.held}, *sizes]}]
                return [{}]

        return Pages()


@pytest.fixture
def budgets(monkeypatch):
    monkeypatch.setenv(STORAGE_BUDGET, str(10**9))
    monkeypatch.setenv(READ_BUDGET, str(10**9))


def _tar(path: Path, members: list[tarfile.TarInfo]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for member in members:
            data = b"x" * member.size if member.isfile() else None
            archive.addfile(member, io.BytesIO(data) if data else None)
    return path


def _member(name: str, kind=tarfile.REGTYPE, mode=0o644, **extra) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.mode = kind, mode
    info.size = 1 if kind == tarfile.REGTYPE else 0
    for key, value in extra.items():
        setattr(info, key, value)
    return info


def test_a_volume_archive_with_its_own_layout_passes(tmp_path):
    archive = _tar(
        tmp_path / "ok.tar.gz",
        [
            _member(VOLUME, tarfile.DIRTYPE, 0o755),
            _member(f"{VOLUME}/data"),
            _member(f"{VOLUME}/again", tarfile.LNKTYPE, linkname=f"{VOLUME}/data"),
            _member(f"_snapshots/{VOLUME}", tarfile.DIRTYPE, 0o755),
        ],
    )
    _check_archive(archive, VOLUME, encrypted=False)


@pytest.mark.parametrize(
    "extra",
    [
        _member(f"{VOLUME}/../escape"),
        _member("vol-111111111111/data"),
        _member(f"{VOLUME}/setuid", mode=0o4755),
        _member(f"{VOLUME}/device", tarfile.CHRTYPE),
        _member(f"{VOLUME}/link", tarfile.LNKTYPE, linkname="/etc/passwd"),
    ],
    ids=["traversal", "other-volume", "setuid", "device", "outside-link"],
)
def test_a_volume_archive_with_anything_else_is_refused(tmp_path, extra):
    archive = _tar(
        tmp_path / "bad.tar.gz",
        [_member(VOLUME, tarfile.DIRTYPE, 0o755), _member(f"{VOLUME}/data"), extra],
    )
    with pytest.raises(ObjectStorageError):
        _check_archive(archive, VOLUME, encrypted=False)


def test_nothing_is_read_until_the_read_budget_is_set(monkeypatch):
    monkeypatch.delenv(READ_BUDGET, raising=False)
    with pytest.raises(ObjectStorageError, match=READ_BUDGET):
        reserve_read(None, "any-bucket", 1)


@pytest.mark.needs_db
def test_a_read_past_the_daily_budget_is_refused_before_it_starts(monkeypatch):
    monkeypatch.setenv(READ_BUDGET, "100")
    bucket = "budget-" + uuid.uuid4().hex[:10]
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True) as conn:
        try:
            # A read from yesterday no longer counts against today.
            conn.execute(
                "INSERT INTO volume_checkpoint_reads (bucket, size_bytes, reserved_at)"
                " VALUES (%s, 90, now() - interval '25 hours')",
                (bucket,),
            )
            reserve_read(conn, bucket, 60)
            with pytest.raises(ObjectStorageError, match="60 of 100"):
                reserve_read(conn, bucket, 50)
            reserve_read(conn, bucket, 40)
            recent = conn.execute(
                "SELECT size_bytes FROM volume_checkpoint_reads"
                " WHERE bucket = %s AND reserved_at > now() - interval '1 hour'"
                " ORDER BY size_bytes",
                (bucket,),
            ).fetchall()
        finally:
            conn.execute("DELETE FROM volume_checkpoint_reads WHERE bucket = %s", (bucket,))
    assert recent == [(40,), (60,)]


@pytest.fixture
def nfs_volume(tmp_path):
    """A detached, unencrypted NFS volume with a file and a snapshot on disk."""
    volume_id = "vol-" + uuid.uuid4().hex[:12]
    export = tmp_path / "export"
    (export / volume_id / "models").mkdir(parents=True)
    (export / volume_id / "models" / "weights.bin").write_bytes(os.urandom(4096))
    (export / "_snapshots" / volume_id / "snap-1").mkdir(parents=True)
    (export / "_snapshots" / volume_id / "snap-1" / "note").write_text("before\n")
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True) as conn:
        conn.execute(
            "INSERT INTO volumes (volume_id, owner_id, name, size_gb, created_at, encrypted,"
            " storage_type, status) VALUES (%s, 'ckpt-owner', 'ckpt', 1, 0, false, 'nfs',"
            " 'available')",
            (volume_id,),
        )
    try:
        yield volume_id, export
    finally:
        with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True) as conn:
            conn.execute("DELETE FROM volumes WHERE volume_id = %s", (volume_id,))


@pytest.mark.needs_db
def test_staging_stops_before_the_upload_when_the_bucket_is_full(
    nfs_volume, budgets, monkeypatch, tmp_path
):
    volume_id, export = nfs_volume
    bucket = _Bucket(held=10**9)
    store = ObjectStoreBackend(bucket, "full-" + uuid.uuid4().hex[:8])
    (tmp_path / "scratch").mkdir()
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True) as conn:
        with pytest.raises(ObjectStorageError, match=STORAGE_BUDGET):
            stage_volume(conn, store, export, volume_id, tmp_path / "scratch")
        recorded = conn.execute(
            "SELECT count(*) FROM volume_object_checkpoints WHERE volume_id = %s", (volume_id,)
        ).fetchone()[0]
    assert bucket.uploads == 0 and recorded == 0


@pytest.mark.needs_db
def test_a_staged_checkpoint_restores_to_a_new_export(nfs_volume, budgets, tmp_path):
    volume_id, export = nfs_volume
    bucket = _Bucket()
    store = ObjectStoreBackend(bucket, "ckpt-" + uuid.uuid4().hex[:8])
    (tmp_path / "scratch").mkdir()
    restored = tmp_path / "restored"
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True) as conn:
        try:
            stored = stage_volume(conn, store, export, volume_id, tmp_path / "scratch")
            restore_export(conn, store, [volume_id], tmp_path / "scratch", restored)
            reads = conn.execute(
                "SELECT size_bytes FROM volume_checkpoint_reads WHERE bucket = %s",
                (store.bucket,),
            ).fetchall()
        finally:
            conn.execute("DELETE FROM volume_checkpoint_reads WHERE bucket = %s", (store.bucket,))

    for relative in (f"{volume_id}/models/weights.bin", f"_snapshots/{volume_id}/snap-1/note"):
        assert (restored / relative).read_bytes() == (export / relative).read_bytes()
    # One reserved read to verify the upload, one to restore it, and no others.
    assert reads == [(stored.size_bytes,), (stored.size_bytes,)]
    assert bucket.reads == 2
    with pytest.raises(ObjectStorageError, match="must not exist"):
        with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True) as conn:
            restore_export(conn, store, [volume_id], tmp_path / "scratch", restored)
