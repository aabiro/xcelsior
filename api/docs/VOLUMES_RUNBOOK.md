# Persistent Volumes — Operations Runbook

*Companion to [`VOLUMES_COMPLETION_PLAN.md`](./VOLUMES_COMPLETION_PLAN.md)*

---

## Architecture (30-second version)

1. **API** (`volumes.VolumeEngine`) provisions storage on the **NFS server** via SSH (`XCELSIOR_NFS_SERVER`).
2. **Metadata** lives in PostgreSQL (`volumes`, `volume_attachments`, `volume_snapshots`).
3. On **instance start**, the **scheduler** NFS-mounts `{EXPORT_BASE}/{volume_id}` on the GPU host, then bind-mounts into the container.
4. **Billing** (`billing.py` bg tick) charges `owner_id` wallet per GB-month (`pricing_configs.volume_storage_rate_micros`, migration 224; 30000 micros, $0.03, when it was added).
5. **Encrypted volumes** use LUKS2 loopback images; keys are Fernet-encrypted in DB only — never written to NFS.

---

## Environment variables

| Variable | Purpose |
|----------|---------|
| `XCELSIOR_NFS_SERVER` | Mesh IP workers mount (prod: `<prod-mesh-ip>` VPS) |
| `XCELSIOR_NFS_SSH_HOST` | SSH target for API provision/destroy (`127.0.0.1` when colocated on VPS) |
| `XCELSIOR_NFS_SSH_USER` | SSH user for remote provision (`root` on colocated VPS) |
| `XCELSIOR_NFS_SSH_CMD_WRAP` | Optional remote command wrapper (legacy Mac only) |
| `XCELSIOR_NFS_EXPORT_BASE` | Export path prefix (must match server export), e.g. `/exports/volumes` |
| `XCELSIOR_NFS_PATH` | Legacy per-job shared NFS path (models/datasets) |
| `XCELSIOR_NFS_MOUNT` | Default mount point on workers for legacy NFS |
| `XCELSIOR_NFS_MOUNT_OPTS` | Override mount options; VPS uses kernel NFS on `:2049` (default opts OK) |
| `XCELSIOR_NFS_REQUIRED` | If `true`, `/readyz` fails when NFS unreachable |
| `XCELSIOR_MAX_VOLUME_GB` | Per-volume size cap (default 2000) |
| `XCELSIOR_MAX_TOTAL_STORAGE_GB` | Per-owner total cap (default 2000) |
| `XCELSIOR_MAX_VOLUMES_PER_OWNER` | Max volume count per owner (default 50) |
| `XCELSIOR_HOT_MOUNT_TIMEOUT_SEC` | Hot-attach poll timeout in API (default 45) |

**Critical:** `XCELSIOR_NFS_EXPORT_BASE` on API must match the path exported by the NFS server. Mismatch → provision succeeds on wrong path or mount fails on workers.

### Stage off-host volume checkpoints

NFS serves the current live mounts. The staging command archives a detached
volume and its snapshots on the export host. For encrypted volumes it copies
the closed sparse LUKS image, preserving encryption and requiring no volume
key. S3 object credentials stay on the trusted maintenance host. See the
[operator runbook](../runbooks/operations.md#off-host-backups-and-secrets)
for bucket and credential configuration.

Set `XCELSIOR_VOLUME_MIGRATION_DSN` to the operator database connection and
apply the checkpoint-catalog migration. Run a preview on the export host.
Before applying the copy, drain attachments and freeze all volume writers,
including snapshot operations, model promotion, and new launches. Unmount
each encrypted filesystem and close its LUKS and loop mappings. Use a
private scratch directory outside the export with sufficient free space.

```bash
.venv/bin/python -m api.scripts.migrate_nfs_to_object \
  --export /exports/volumes --scratch /var/backups/xcelsior
.venv/bin/python -m api.scripts.migrate_nfs_to_object \
  --export /exports/volumes --scratch /var/backups/xcelsior --apply --source-quiesced
```

The tool reads and writes only within two byte budgets, and refuses to copy
anything until both are set in its environment:

| Variable | Purpose |
|---|---|
| `XCELSIOR_OBJECT_STORE_MAX_STORED_BYTES` | The most the bucket may hold, counting retained versions and unfinished multipart uploads. Checked before each upload. |
| `XCELSIOR_OBJECT_STORE_DAILY_READ_BYTES` | The most checkpoint bytes read back from the bucket in any 24 hours: the read-back after each upload, fetches and restores. |

Each read is recorded in `volume_checkpoint_reads` before it starts, so
concurrent runs share one budget and a read that fails part way still
counts. A restore reserves all of its volumes at once, or none. Set both
below the provider's own caps.

Use `--volume <id>` for a canary. The tool records a checkpoint only after
reading every uploaded byte back and checking the SHA-256 digest. If the
tool exits early, previous checkpoints remain usable. Start recovery by
fetching a checkpoint into an empty scratch directory on a trusted recovery
host with access to the database and bucket.

```bash
.venv/bin/python -m api.scripts.migrate_nfs_to_object \
  --fetch-volume "$volume_id" --scratch /var/backups/xcelsior
```

Inspect the verified archive and restore it to an isolated recovery export.
To rebuild an export from the latest checkpoints, name each volume and a path
that does not exist yet. The tool checks every archive's layout before
extracting it and publishes the finished tree in one rename:

```bash
.venv/bin/python -m api.scripts.migrate_nfs_to_object \
  --restore-export /exports/volumes-restored --volume "$volume_id" \
  --scratch /var/backups/xcelsior --apply
```

For a LUKS volume, restore the matching database and Fernet key, then use
the volume reopen procedure. Test the recovered files and snapshots from a
separate worker before bringing the export online for tenants.

The cutover requires an authoritative writer fence, successful detach
checkpoints, and worker cache recovery from object storage. Keep the live
export until dual-write has run for 48 hours and the cross-worker tests pass.

---

## Health checks

```bash
# Liveness (no NFS)
curl -s https://xcelsior.ca/healthz

# Readiness (Postgres + optional NFS)
curl -s https://xcelsior.ca/readyz | jq .

# Admin NFS config
curl -s -H "Authorization: Bearer $ADMIN_TOKEN" https://xcelsior.ca/api/nfs/config | jq .

# VPS export disk usage
df -h /exports/volumes
```

**Disk quota monitoring:** `df -h /exports/volumes` on VPS; alert at 80%/90% used. Legacy Mac check: `scripts/check_mac_nfs_disk.sh`.

**Log grep patterns:**

| Pattern | Meaning |
|---------|---------|
| `metadata-only` | `XCELSIOR_NFS_SERVER` unset — volumes are DB-only |
| `NFS storage created for volume` | Provision OK |
| `NFS volume provision failed` | SSH or remote command failed |
| `Managed volume .* mount failed` | Worker could not NFS-mount at instance start |
| `LUKS luksFormat failed` | Encrypted provision failed (sudo/disk) |

---

## Incident: volumes stuck in `error`

**Symptoms:** User sees `error` badge; Retry button in UI.

**Steps:**

1. Get `volume_id` from user or DB:
   ```sql
   SELECT volume_id, owner_id, name, size_gb, encrypted, status, created_at
   FROM volumes WHERE status = 'error' ORDER BY created_at DESC LIMIT 20;
   ```
2. Check API logs for that `volume_id` at create time.
3. Verify NFS from API host:
   ```bash
   ssh -i /path/to/key user@$XCELSIOR_NFS_SERVER "test -d $XCELSIOR_NFS_EXPORT_BASE && echo OK"
   ```
4. If SSH fails → fix mesh connectivity / authorized_keys.
5. If LUKS fails → check `sudo cryptsetup` on NFS server.
6. User clicks **Retry** or ops calls `POST /api/v2/volumes/{id}/retry` as team member/admin.

---

## Hot-attach vs launch-time attach

| Path | Behavior |
|------|----------|
| **Launch with `volume_ids`** | Worker NFS-mounts at job start and bind-mounts into container (`/workspace` by default). Verified on ASUS `aaryn-tuf-rtx2060`. |
| **`POST /api/v2/volumes/{id}/attach`** | Hot-attach: enqueues `mount_volume` on the instance host; worker NFS-mounts at `/mnt/xcelsior-volumes/{volume_id}` and `nsenter` bind-mounts into the running container. Poll timeout `XCELSIOR_HOT_MOUNT_TIMEOUT_SEC` (default 45s). |
| **Detach** | `POST .../detach` enqueues `unmount_volume`; worker unbinds and lazy-unmounts host NFS. Terminate also runs `detach_all_for_instance`. |

---

## Incident: instance started but volume empty / not mounted

**Symptoms:** Job running; `/workspace` empty; logs show `mount failed on host`.

**Steps:**

1. Confirm `volume_ids` on job row / instance detail API.
2. SSH to GPU host (mesh):
   ```bash
   mount | grep xcelsior-volumes
   ls -la /mnt/xcelsior-volumes/
   ```
3. Manual mount test (VPS — kernel NFS on `:2049`):
   ```bash
   mkdir -p /mnt/xcelsior-volumes/vol-XXXXXXXXXXXX
   mount -t nfs4 -o hard,timeo=600,retrans=3,rsize=1048576,wsize=1048576,noatime,nosuid,nodev,_netdev,tcp,nfsvers=4 \
     $XCELSIOR_NFS_SERVER:$XCELSIOR_NFS_EXPORT_BASE/vol-XXXXXXXXXXXX \
     /mnt/xcelsior-volumes/vol-XXXXXXXXXXXX
   ```
4. If mount fails → NFS export permissions, `rpcbind`, firewall, wrong export path.
5. Restart instance after fixing host-side NFS client.

---

## Incident: NFS server reboot (encrypted volumes)

Encrypted volumes need LUKS reopened after NFS host reboot.

**API method:** `VolumeEngine.reopen_luks_volume(volume_id)` — retrieves key from DB, `luksOpen`, mount.

**Ops:** Batch reopen all encrypted volumes:

```bash
docker compose exec -T api-blue python scripts/volumes_reopen_luks.py
docker compose exec -T api-blue python scripts/volumes_reopen_luks.py --volume-id vol-XXXXXXXXXXXX
docker compose exec -T api-blue python scripts/volumes_reopen_luks.py --dry-run
```

---

## Incident: orphan attachments

**Symptoms:** Volume shows `attached` but instance terminated.

**Automated:** `bg-worker` calls `reconcile_orphan_attachments()` during billing tick.

**Manual:**
```sql
SELECT * FROM volume_attachments WHERE detached_at = 0;
-- Compare instance_id to jobs table terminal states
```

---

## Incident: worker orphan mounts

**Worker agent** runs `cleanup_orphaned_volume_mounts()` periodically.

**Manual on host:**
```bash
umount -l /mnt/xcelsior-volumes/vol-*   # careful — verify not in use
```

---

## Team billing

- `volumes.owner_id` = `billing_customer_id` (team wallet when in team workspace).
- Verify:
  ```sql
  SELECT v.volume_id, v.owner_id, t.billing_customer_id, t.name
  FROM volumes v
  LEFT JOIN teams t ON t.billing_customer_id = v.owner_id
  WHERE v.status != 'deleted' LIMIT 20;
  ```
- Viewer 403 on create/mutate is expected.

---

## Safe delete procedure

1. Detach from all instances (UI or `POST .../detach`).
2. Confirm `status = available`.
3. `DELETE /api/v2/volumes/{id}` — destroys NFS storage + DB row (soft delete).
4. Encrypted: confirm LUKS image removed on NFS server.

**Never** manually `rm -rf` on NFS without updating DB — causes billing/orphan drift.

---

## Disk capacity & per-owner caps

| Limit | Env var | Default | Notes |
|-------|---------|---------|-------|
| Per-volume size | `XCELSIOR_MAX_VOLUME_GB` | 2000 | UI create modal caps at 2000 GB |
| Total GB per owner | `XCELSIOR_MAX_TOTAL_STORAGE_GB` | 2000 | Team wallet shares one cap |
| Volume count per owner | `XCELSIOR_MAX_VOLUMES_PER_OWNER` | 50 | Abuse guard for many 1 GB volumes |

**VPS export disk:** `bash scripts/check_nfs_disk.sh` (warn 80%, crit 90%). Legacy Mac: `check_mac_nfs_disk.sh`.

**Suggested cron** (on VPS or monitoring host):

```cron
# Daily 06:00 — VPS NFS disk check
0 6 * * * /opt/xcelsior/scripts/check_nfs_disk.sh >> /var/log/xcelsior-nfs-disk.log 2>&1
```

---

## Log grep patterns (ops)

| Symptom | Grep (API / worker logs) |
|---------|--------------------------|
| Provision failure | `NFS volume provision failed` / `LUKS luksFormat failed` |
| Hot-attach | `Hot-attached volume` / `Hot mount timed out` / `mount_volume` |
| Hot-detach | `Hot-unmount enqueued` / `unmount_volume` |
| Billing tick | `AUTO-BILLING:.*volumes` |
| Orphan reconcile | `Orphan volume reconciliation` |
| Worker NFS skip | `Managed volume.*mount failed` |

---

## Staging smoke

```bash
# Fund audit wallet for launch smoke (idempotent):
docker compose exec -T api-blue python scripts/fund_audit_wallet.py

# NFS CRUD only (no wallet/GPU):
python3 scripts/volumes_e2e_smoke.py --base-url https://xcelsior.ca --infra-only

# LUKS encrypted volume provision + delete:
python3 scripts/volumes_e2e_smoke.py --infra-only --encrypted

# VPS NFS mount smoke (simulates GPU worker mesh mount):
python3 scripts/volumes_e2e_smoke.py --infra-only --worker-mount

# Optional second GPU worker mount (SKIP if host not registered):
python3 scripts/volumes_e2e_smoke.py --infra-only --worker-mount --worker-host <laptop-mesh-ip>
python3 scripts/volumes_worker_mount_smoke.py --host $AARYNFANS_PROD_HOST

# Volume snapshots on NFS _snapshots/ (detached volume):
python3 scripts/volumes_e2e_smoke.py --infra-only --snapshots

# Persist across stop/start (requires admitted GPU worker, e.g. ASUS aaryn-tuf-rtx2060):
python3 scripts/volumes_e2e_smoke.py --infra-only --persist

# Hot-attach to running instance (requires GPU worker + mesh SSH for verify):
python3 scripts/volumes_e2e_smoke.py --hot-attach

# Volume billing tick audit (prod):
docker compose exec -T api-blue python scripts/volumes_billing_audit.py

# LUKS reopen after NFS host reboot:
docker compose exec -T api-blue python scripts/volumes_reopen_luks.py --dry-run

# Interim prod GPU worker (until tower-server returns): ASUS RTX 2060 at <laptop-mesh-ip>
# Worker env: XCELSIOR_NFS_SERVER=<prod-mesh-ip> — see ~/.xcelsior/worker.env on the host.

# Full path including instance launch (requires funded wallet):
python3 scripts/volumes_e2e_smoke.py --base-url https://xcelsior.ca

# Combined PayPal + NFS infra:
python3 scripts/ops_infra_smoke.py
```

---

## Contacts & escalation

| Level | Action |
|-------|--------|
| L1 | User Retry; check `/readyz` NFS section |
| L2 | SSH to NFS + worker; verify exports and mounts |
| L3 | Eng on-call — `volumes.py` provision path, scheduler mount path |

---

*Last updated: 2026-06-07*
