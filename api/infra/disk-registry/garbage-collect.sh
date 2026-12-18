#!/bin/sh
# Free the space of disks the API has deleted from the registry.
#
# The API deletes a disk's manifest once no instance holds it
# (control_plane/disk_store.py, purge_released); the blobs stay until this runs.
# A collection racing a push can delete a blob the push is about to name, so
# the registry is read-only meanwhile: restores keep working, and a push fails
# and the agent tries it again (for about 31 minutes, then the instance keeps
# the disk it had). Run it when stops are few, from this directory:
#
#   ./garbage-collect.sh --dry-run   # what it would delete
#   ./garbage-collect.sh
set -eu
cd "$(dirname "$0")"

dry_run=""
case "${1:-}" in
  "") ;;
  --dry-run) dry_run="--dry-run" ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
started=$(date +%s)

writable() {
  DISK_REGISTRY_READONLY=false docker compose up -d --no-deps registry
  echo "$(stamp) registry writable again ($(($(date +%s) - started))s)"
}

if [ -z "$dry_run" ]; then
  echo "$(stamp) registry read-only"
  DISK_REGISTRY_READONLY=true docker compose up -d --no-deps registry
  trap writable EXIT
fi

echo "$(stamp) collecting${dry_run:+ (dry run)}"
# Without --delete-untagged: every disk the API records is tagged, and a
# disk pushed as an index must keep the untagged manifests it names.
docker compose run --rm --no-deps -T registry \
  garbage-collect $dry_run /etc/distribution/config.yml
echo "$(stamp) collected in $(($(date +%s) - started))s"
