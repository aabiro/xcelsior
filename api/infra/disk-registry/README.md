# Disk registry

When an instance stops, the worker agent commits its container and pushes the
result, its disk, to this registry. The next start pulls the disk on whichever
matching host takes the run, so files written in the container survive a stop.
`control_plane/disk_store.py` holds the rules and `workers/worker_agent.py` does
the pushing and pulling. With the feature off, a stop keeps the container on its
host, as it always did.

```
host agent ──push/pull (token per instance)──▶ TLS proxy ─▶ registry:3.0.0 ─S3─▶ Garage ─▶ large disk
                                                                                   └─▶ optional off-site copy
API ── signs the tokens (ES256), reads manifests, deletes released disks ──▶ registry
```

- **registry:3.0.0** (CNCF Distribution) serves the OCI registry API. It accepts
  only tokens the API signed for one instance's repository (`disks/<40 hex>`).
  It has no users or passwords of its own.
- **Garage** (`dxflrs/garage:v2.6.0`) is the S3 store: one node, one copy, on
  the machine with the large disk. To use another S3 store, set
  `DISK_REGISTRY_S3_ENDPOINT` and `_REGION` and leave Garage out.
- Nothing here is published beyond loopback. Hosts reach the registry through a
  TLS reverse proxy (`nginx-disk-registry.conf.template`).

The two services can run together on the machine with the disk, or apart. In the
split layout, Garage runs on the disk machine (`docker compose up -d garage`,
with `GARAGE_S3_BIND` set to a private-network address). The registry runs next
to an existing TLS proxy (`docker compose up -d registry`, with
`DISK_REGISTRY_S3_ENDPOINT=http://<that address>:3900`). Registry-to-Garage
traffic is plain S3 over HTTP, signed with the Garage key, so it should cross
only an encrypted private network such as a WireGuard mesh.

These templates were checked on 2026-12-18 with Docker 29.1.3. Garage stored a
real disk pushed with an API-signed token, and the same token code restored it.
Read-only mode refused a push and still served the restore. A manifest delete
followed by `garbage-collect.sh` freed the blobs. The proxy settings carried a
50 MB layer, and `nginx -t` accepted the template. A push through a real TLS
certificate on the proxy has not been tried.

## Order of turning it on

1. Every host runs worker agent **2.6.3** or later. An older agent ignores the
   store, and placement keeps instances that hold a disk off hosts that do not
   report `disk_restore`.
2. The API runs migrations through 219 (`instance_disks`, `disk_stores`).
3. The registry is running and hosts reach it at its TLS name (below).
4. The token key is on the API's data volume and its certificate is on the
   registry.
5. Set the `XCELSIOR_DISK_REGISTRY*` variables in the API's `.env` (see
   `.env.example` at the repository root) and recreate `api`, `bg-worker` and
   `scheduler-worker`.

To turn it off, unset `XCELSIOR_DISK_REGISTRY` and recreate those containers.
Stops then keep containers on their hosts again. An instance that already holds
a stored disk is refused a start (`disk_registry_unavailable`) until the
registry is back, so it never starts from its image while its disk stays held.
Keep the registry and its data until every held disk is released.

## Set up Garage and the registry

On the machine that keeps the disks, from a copy of this directory:

```sh
cp .env.example .env && chmod 600 .env
# Fill in .env: three secrets (openssl rand -hex 32), GARAGE_META_DIR and GARAGE_DATA_DIR.
# The registry's S3 key does not exist until Garage makes it below, and
# compose requires the variables to be set before it starts anything:
# put any placeholder in DISK_REGISTRY_S3_ACCESS_KEY and _SECRET_KEY for
# now, and replace it with the real key before the registry starts.
docker compose up -d garage
g() { docker compose exec -T garage /garage "$@"; }
g status                                       # one node, "NO ROLE ASSIGNED"
g layout assign -z dc1 -c <capacity, e.g. 18T> "$(g node id -q | cut -c1-16)"
g layout apply --version 1
g bucket create xcelsior-disks
g key create xcelsior-disk-registry           # prints the key ID and secret once
g bucket allow --read --write --owner xcelsior-disks --key xcelsior-disk-registry
```

Put the key ID and secret in `.env` (`DISK_REGISTRY_S3_ACCESS_KEY`,
`_SECRET_KEY`). Copy the API's `token.crt` next to the compose file (next
section). Then:

```sh
docker compose up -d registry
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:5000/v2/   # 401: token auth is on
```

Garage uses sqlite for metadata and snapshots it every 6 hours. On a single
node nothing else can rebuild metadata that an unclean shutdown corrupted.

In the split layout each machine starts only its own service, but compose
checks every required variable in the file: put a placeholder in the other
machine's secrets (the Garage ones on the registry's machine, the registry's
S3 key on Garage's) so `docker compose up -d <service>` starts.

## Browse the store

`webui.compose.yml` adds a web console for Garage
(`khairul169/garage-webui`): the cluster's health and capacity, buckets with
their size and object count, access keys, and a file browser for each bucket,
like a cloud provider's object storage page. It runs beside Garage and holds
its admin token, so it is opt-in and signs in with one user:

```sh
htpasswd -nbBC 10 <user> <password>    # into .env as GARAGE_WEBUI_AUTH='<user>:<hash>'
docker compose -f docker-compose.yml -f webui.compose.yml up -d webui
```

`GARAGE_WEBUI_BIND` keeps it on loopback, or on a private-network address so
the owner can reach it over the mesh. Never publish it. In the `xcelsior-disks`
bucket the registry keeps everything under `registry/docker/registry/v2/`:
`repositories/disks/<id>/` per stored disk and the shared `blobs/`. Browse it,
but change it only through the registry and the API (deleting a blob by hand
breaks every disk that names it).

## The token key

Inside the API container, onto the data volume that `api`, `bg-worker` and
`scheduler-worker` all mount:

```sh
docker exec xcelsior-api-1 python api/scripts/disk_registry_token_keys.py /data/disk-registry
docker exec xcelsior-api-1 cat /data/disk-registry/token.crt > token.crt   # to the registry
```

The script refuses to overwrite either file and prints the certificate's
fingerprint. Copy **only** `token.crt` to the registry. `token.key` never leaves
the API's volume. Then set
`XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE=/data/disk-registry/token.key` and
`XCELSIOR_DISK_REGISTRY_TOKEN_CERT_FILE=/data/disk-registry/token.crt`.

To rotate, make a new pair in another directory. Put both certificates in the
registry's `token.crt` (concatenated), switch the API to the new key, and drop
the old certificate once the longest token has expired (six hours).

## Reach it from hosts

Hosts push and pull over TLS at `XCELSIOR_DISK_REGISTRY` (`host[:port]`). The API
reaches the same registry at `XCELSIOR_DISK_REGISTRY_URL`, which defaults to
`https://` plus that name. Choosing where TLS ends, the DNS name, and any
firewall or mesh rule that lets hosts reach it is a network-policy decision for
the owner. Concrete names and addresses belong in the private operations notes,
not in this repository.

`nginx-disk-registry.conf.template` is the proxy: a finite body cap far
above any real disk layer, no request buffering, and long timeouts. Do not
put the registry behind a proxy or CDN that caps a request body below that.
A disk layer is one request, and CDN plans commonly cap a request at 100 to
500 MB. Every byte of every stored disk crosses this proxy, so count its
traffic allowance before routing it through a metered server.

## Freeing space

The API deletes a disk's manifest once no instance holds it: after termination,
a replacing stop, a running restart, or the 7-day zero-balance hold. The blobs
stay until a garbage collection:

```sh
./garbage-collect.sh --dry-run
./garbage-collect.sh
```

The registry is read-only while it collects. Restores keep working, and pushes
fail and are retried by the agent for about 31 minutes. If that time runs out,
the instance keeps the disk it already had and the newer run's changes are not
stored. Run it when few instances are stopping, and use the dry run to see how
long it takes. It runs without `--delete-untagged`: every disk the API records
is tagged, and an index-pushed disk needs the untagged manifests it names.

## Off-site copy (optional)

Garage keeps one copy. An off-site copy is a sync of the `xcelsior-disks` bucket
from Garage's S3 port (`127.0.0.1:3900`) to another S3-compatible store, for
example with `rclone sync`. A copy of the bucket is the whole registry. To
recover, point `DISK_REGISTRY_S3_ENDPOINT` at the copy or sync it back. A paid
store such as Backblaze B2 bills for what it holds and for some operations.
That is the owner's decision, and nothing here turns it on.

## What a disk is, and its limits

- `docker commit` captures the container's writable layer. It does not capture
  anonymous Docker volumes, such as `VOLUME` paths declared by an image.
  Xcelsior volumes attached to the instance keep their data as they always did.
- The billed size is the stored image's config and layers, base image included.
- The stopped container stays on its host until the push is recorded. If the
  store fails, the instance keeps the disk it started from, or starts from its
  image if it had none.
