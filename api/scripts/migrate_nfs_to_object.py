"""Stage verified NFS volume checkpoints and restore them to a fresh export."""

import argparse
import ctypes
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from botocore.exceptions import BotoCoreError, ClientError
import psycopg

from workers.object_storage import ObjectStorageError, ObjectStoreBackend, StoredObject

_VOLUME_ID = re.compile(r"vol-[a-f0-9]{12}")

#: The most checkpoint bytes this tool reads back from the bucket in any 24
#: hours (the read-back after each upload, fetches and restores). Egress is what
#: the provider bills or caps, so reads are refused, not attempted, past it.
READ_BUDGET = "XCELSIOR_OBJECT_STORE_DAILY_READ_BYTES"
#: The most the bucket may hold, counting every retained version and unfinished
#: multipart upload, which providers bill as stored data.
STORAGE_BUDGET = "XCELSIOR_OBJECT_STORE_MAX_STORED_BYTES"


def _check_volume_id(volume_id: str) -> None:
    if not _VOLUME_ID.fullmatch(volume_id):
        raise ObjectStorageError("Invalid volume ID")


def _budget(name: str) -> int:
    """A byte budget the operator set; volume copies stay off until both are set."""
    raw = os.environ.get(name, "").strip()
    if not raw.isdigit() or int(raw) <= 0:
        raise ObjectStorageError(f"Set {name} to the byte budget your object store allows")
    return int(raw)


def reserve_read(conn, bucket: str, size_bytes: int) -> None:
    """Record a read before it starts, or refuse it if the day's budget cannot cover it.

    The reservation stays even if the read then fails: a failed download can
    still have been billed. One lock per bucket serialises concurrent runs.
    """
    budget = _budget(READ_BUDGET)
    with conn.transaction():
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))", (f"volume_checkpoint_reads:{bucket}",)
        )
        used = conn.execute(
            "SELECT COALESCE(sum(size_bytes), 0) FROM volume_checkpoint_reads"
            " WHERE bucket = %s AND reserved_at > now() - interval '24 hours'",
            (bucket,),
        ).fetchone()[0]
        if used + size_bytes > budget:
            raise ObjectStorageError(
                f"Reading {size_bytes} bytes would pass {READ_BUDGET}"
                f" ({used} of {budget} bytes read in the last 24 hours)"
            )
        conn.execute(
            "INSERT INTO volume_checkpoint_reads (bucket, size_bytes) VALUES (%s, %s)",
            (bucket, size_bytes),
        )


def _check_storage(store: ObjectStoreBackend, size_bytes: int) -> None:
    budget = _budget(STORAGE_BUDGET)
    held = store.stored_bytes("")
    if held + size_bytes > budget:
        raise ObjectStorageError(
            f"Storing {size_bytes} more bytes would pass {STORAGE_BUDGET}"
            f" ({held} of {budget} bytes held, versions and unfinished uploads included)"
        )


def _source_members(export: Path, volume_id: str, encrypted: bool) -> list[str]:
    member = f"{volume_id}.img" if encrypted else volume_id
    source = export / member
    if source.is_symlink() or not (source.is_file() if encrypted else source.is_dir()):
        raise ObjectStorageError("The expected volume source is missing or unsafe")
    if encrypted:
        attached = subprocess.run(
            ["losetup", "--associated", str(source)], capture_output=True, check=True, text=True
        )
        if attached.stdout.strip():
            raise ObjectStorageError("Close the LUKS mapping and detach the loop device first")
    members = [member]
    snapshots = export / "_snapshots" / volume_id
    if snapshots.is_symlink() or snapshots.parent.is_symlink():
        raise ObjectStorageError("Unexpected symlink in the snapshot location")
    if snapshots.is_dir():
        members.append(f"_snapshots/{volume_id}")
    return members


def _archive(export: Path, members: list[str], output: Path) -> None:
    subprocess.run(
        [
            "tar",
            "--create",
            "--gzip",
            "--sparse",
            "--acls",
            "--xattrs",
            "--numeric-owner",
            "--one-file-system",
            "--file",
            str(output),
            "--directory",
            str(export),
            "--",
            *members,
        ],
        capture_output=True,
        check=True,
    )


def _member_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ObjectStorageError("Unsafe path in the volume archive")
    return path


def _check_archive(archive: Path, volume_id: str, encrypted: bool) -> None:
    """Check the exact export layout before letting GNU tar preserve sparse files and ACLs."""
    live = PurePosixPath(f"{volume_id}.img" if encrypted else volume_id)
    snapshots = PurePosixPath("_snapshots", volume_id)
    members: dict[PurePosixPath, tarfile.TarInfo] = {}
    with tarfile.open(archive, mode="r|gz") as source:
        for member in source:
            path = _member_path(member.name)
            in_live = path == live or (not encrypted and path.is_relative_to(live))
            if path in members or not (in_live or path.is_relative_to(snapshots)):
                raise ObjectStorageError("Unexpected member in the volume archive")
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ObjectStorageError("Unsupported file type in the volume archive")
            if member.isfile() and member.mode & 0o6000:
                raise ObjectStorageError("Setuid or setgid file in the volume archive")
            if member.islnk():
                target = _member_path(member.linkname)
                root = live if in_live else snapshots
                if not target.is_relative_to(root) or target not in members:
                    raise ObjectStorageError("Invalid hard link in the volume archive")
                if not members[target].isfile():
                    raise ObjectStorageError("Hard link must reference an archived regular file")
            members[path] = member

    primary = members.get(live)
    if primary is None or not (primary.isfile() if encrypted else primary.isdir()):
        raise ObjectStorageError("Volume archive is missing its expected payload")
    for path in members:
        for parent in path.parents:
            if parent in (PurePosixPath("."), snapshots.parent):
                continue
            if parent not in members or not members[parent].isdir():
                raise ObjectStorageError("Volume archive has an unsafe parent directory")


def _volume_row(conn, volume_id: str, *, lock: bool = False) -> tuple[bool, str]:
    row = conn.execute(
        "SELECT encrypted, status FROM volumes WHERE volume_id = %s AND storage_type = 'nfs'"
        + (" FOR UPDATE" if lock else ""),
        (volume_id,),
    ).fetchone()
    if row is None:
        raise ObjectStorageError("No matching NFS volume")
    active = conn.execute(
        "SELECT 1 FROM volume_attachments WHERE volume_id = %s AND detached_at = 0 LIMIT 1",
        (volume_id,),
    ).fetchone()
    if row[1] != "available" or active:
        raise ObjectStorageError("The volume must be available and detached")
    return row


def stage_volume(conn, store: ObjectStoreBackend, export: Path, volume_id: str, scratch: Path):
    _check_volume_id(volume_id)
    with conn.transaction():
        encrypted, _ = _volume_row(conn, volume_id)
    members = _source_members(export, volume_id, encrypted)
    archive = scratch / f"{volume_id}.tar.gz"
    _archive(export, members, archive)
    _check_archive(archive, volume_id, encrypted)
    # Both budgets before the upload: an object that cannot be read back is
    # never recorded, so it would only cost storage.
    size = archive.stat().st_size
    _check_storage(store, size)
    reserve_read(conn, store.bucket, size)
    key = f"volumes/{volume_id}/nfs-checkpoints/v1/{uuid4().hex}.tar.gz"
    stored = store.upload(key, archive)
    store.verify(stored)
    with conn.transaction():
        if _volume_row(conn, volume_id, lock=True)[0] != encrypted:
            raise ObjectStorageError("The source changed during staging")
        conn.execute(
            "INSERT INTO volume_object_checkpoints "
            "(volume_id, object_key, bucket, size_bytes, sha256, encrypted) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (volume_id, key, store.bucket, stored.size_bytes, stored.sha256, encrypted),
        )
    return stored


def _latest_checkpoint(
    conn, store: ObjectStoreBackend, volume_id: str
) -> tuple[StoredObject, bool]:
    _check_volume_id(volume_id)
    row = conn.execute(
        "SELECT c.object_key, c.size_bytes, c.sha256, c.encrypted"
        " FROM volume_object_checkpoints c JOIN volumes v USING (volume_id)"
        " WHERE c.volume_id = %s AND c.bucket = %s AND v.status != 'deleted'"
        " AND c.encrypted = v.encrypted ORDER BY c.created_at DESC, c.object_key DESC LIMIT 1",
        (volume_id, store.bucket),
    ).fetchone()
    if row is None:
        raise ObjectStorageError("No verified object copy for that volume and bucket")
    expected = StoredObject(*row[:3])
    if not re.fullmatch(
        rf"volumes/{volume_id}/nfs-checkpoints/v1/[a-f0-9]{{32}}\.tar\.gz", expected.key
    ):
        raise ObjectStorageError("Invalid stored checkpoint key")
    return expected, row[3]


def _download_checkpoint(store: ObjectStoreBackend, expected: StoredObject, target: Path) -> None:
    """One read, checked against the catalog's length and SHA-256 as it streams."""
    store.download_verified(expected, target)


def fetch_volume(
    conn, store: ObjectStoreBackend, volume_id: str, destination_dir: Path
) -> StoredObject:
    expected, _ = _latest_checkpoint(conn, store, volume_id)
    reserve_read(conn, store.bucket, expected.size_bytes)
    with TemporaryDirectory(dir=destination_dir) as staging:
        target = Path(destination_dir) / f"{volume_id}.tar.gz"
        temporary = Path(staging) / target.name
        _download_checkpoint(store, expected, temporary)
        os.link(temporary, target)
    return expected


def _extract(archive: Path, staging: Path) -> None:
    subprocess.run(
        [
            "tar",
            "--extract",
            "--gzip",
            "--acls",
            "--xattrs",
            "--xattrs-include=user.*",
            "--numeric-owner",
            "--same-permissions",
            "--file",
            str(archive),
            "--directory",
            str(staging),
        ],
        capture_output=True,
        check=True,
    )


def _publish_export(staging: Path, destination: Path) -> None:
    """Publish the entire tree on Linux and refuse to replace any existing path."""
    subprocess.run(["sync", "-f", str(staging)], capture_output=True, check=True)
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    at_fdcwd = -100
    rename_noreplace = 1
    if rename(at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(destination), rename_noreplace):
        raise OSError(ctypes.get_errno(), "Cannot publish the restored export", destination)
    fd = os.open(destination.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def restore_export(
    conn, store: ObjectStoreBackend, volume_ids: list[str], scratch: Path, destination: Path
) -> list[StoredObject]:
    if not volume_ids:
        raise ObjectStorageError("Select at least one volume to restore")
    if destination.exists() or destination.is_symlink():
        raise ObjectStorageError("The replacement export path must not exist")
    checkpoints = [
        (volume_id, *_latest_checkpoint(conn, store, volume_id))
        for volume_id in sorted(set(volume_ids))
    ]
    # The whole restore or none of it: a budget that ran out half way would
    # leave a partial export after paying for the reads.
    reserve_read(conn, store.bucket, sum(expected.size_bytes for _, expected, _ in checkpoints))
    with TemporaryDirectory(dir=destination.parent, prefix=".xcelsior-restore-") as parent:
        staging = Path(parent) / "export"
        staging.mkdir(mode=0o700)
        for volume_id, expected, encrypted in checkpoints:
            with TemporaryDirectory(dir=scratch) as archive_dir:
                archive = Path(archive_dir) / "checkpoint.tar.gz"
                _download_checkpoint(store, expected, archive)
                _check_archive(archive, volume_id, encrypted)
                _extract(archive, staging)
            if encrypted:
                live = staging / f"{volume_id}.img"
                subprocess.run(
                    ["cryptsetup", "isLuks", "--type", "luks2", str(live)],
                    capture_output=True,
                    check=True,
                )
        _publish_export(staging, destination)
    return [expected for _, expected, _ in checkpoints]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--export", type=Path)
    operation.add_argument("--fetch-volume", help="Download one verified archive into --scratch")
    operation.add_argument("--restore-export", type=Path, help="Publish to a new export path")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--volume", action="append", default=[])
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--source-quiesced", action="store_true")
    args = parser.parse_args()
    if args.export and args.apply and not args.source_quiesced:
        parser.error("--export with --apply requires --source-quiesced after writes are frozen")
    if not args.export and args.source_quiesced:
        parser.error("--source-quiesced applies only to --export")
    if args.fetch_volume and (args.apply or args.volume):
        parser.error("--fetch-volume takes only --scratch")
    if args.restore_export and (not args.volume or not args.apply):
        parser.error("--restore-export requires --apply and at least one --volume")
    os.umask(0o077)
    try:
        scratch = args.scratch.resolve(strict=True)
        if not scratch.is_dir():
            raise ObjectStorageError("Use a local scratch directory")
        with psycopg.connect(os.environ["XCELSIOR_VOLUME_MIGRATION_DSN"], autocommit=True) as conn:
            if args.fetch_volume:
                # One attempt per read: a retried GET is a second, unreserved read.
                store = ObjectStoreBackend.from_env(single_attempt=True)
                fetch_volume(conn, store, args.fetch_volume, scratch)
                print(f"Verified archive at {scratch / (args.fetch_volume + '.tar.gz')}")
                return 0
            if args.restore_export:
                requested = args.restore_export.absolute()
                destination = requested.parent.resolve(strict=True) / requested.name
                store = ObjectStoreBackend.from_env(single_attempt=True)
                restored = restore_export(conn, store, args.volume, scratch, destination)
                print(f"Verified {len(restored)} volume(s) and published {destination}")
                return 0
            export = args.export.resolve(strict=True)
            if not export.is_dir() or scratch.is_relative_to(export):
                raise ObjectStorageError("Use a separate local scratch directory")
            volume_ids = sorted(set(args.volume)) or [
                row[0]
                for row in conn.execute(
                    "SELECT volume_id FROM volumes WHERE storage_type = 'nfs' AND status != 'deleted'"
                    " ORDER BY volume_id"
                )
            ]
            if not args.apply:
                print(
                    f"{len(volume_ids)} volume(s) selected. Add --apply --source-quiesced to stage."
                )
                return 0
            store = ObjectStoreBackend.from_env()
            for volume_id in volume_ids:
                with TemporaryDirectory(dir=scratch) as directory:
                    stored = stage_volume(conn, store, export, volume_id, Path(directory))
                    print(f"{volume_id}: verified and recorded {stored.key}")
    except (
        BotoCoreError,
        ClientError,
        KeyError,
        ObjectStorageError,
        OSError,
        psycopg.Error,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as exc:
        reason = str(exc) if isinstance(exc, ObjectStorageError) else type(exc).__name__
        print(f"Volume checkpoint operation failed ({reason})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
