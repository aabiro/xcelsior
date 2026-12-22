/**
 * volumes — a customer's storage volume is really made, and really removed.
 *
 * Every other check reads, or asks for a quote; this one writes. It creates a
 * 1 GB encrypted volume on the test account (the storage server makes a real
 * LUKS image), reads it back available and listed, deletes it, and reads it
 * back gone. A broken storage server, a full disk or a lost key fails it here
 * before a customer's launch with a volume does.
 *
 * Cost: 1 GB for about a minute at the volume rate (a few cents per GB-month,
 * the pricing config's volume_storage_rate_micros), under a millionth of a
 * dollar. A volume a run left behind (the run died between create and delete)
 * is removed by the next run: every synthetic-canary-* volume on the account
 * older than ten minutes is deleted first, and more than two of them is a
 * failure of its own, since deletes are then not working.
 */
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

const PREFIX = "synthetic-canary-";

type Volume = { volume_id: string; name: string; status: string; size_gb: number; created_at?: number };

test("a storage volume is created, listed and removed", async ({ session }) => {
  test.setTimeout(180_000);
  // The janitor: what an earlier run left behind.
  const before = await json<{ volumes: Volume[] }>(await session.api.get("/api/v2/volumes"), 200, "the volume list");
  const stale = before.volumes.filter(
    (v) => v.name.startsWith(PREFIX) && (v.created_at ?? 0) * 1000 < Date.now() - 10 * 60_000,
  );
  const unremoved: string[] = [];
  for (const v of stale) {
    const res = await session.api.delete(`/api/v2/volumes/${v.volume_id}`);
    if (res.status() !== 200) unremoved.push(`${v.name} (${v.status}) → ${res.status()}`);
  }
  expectNone(unremoved, "volumes an earlier run left behind could not be removed");
  expect(stale.length, `${stale.length} volumes earlier runs left behind: their deletes did not take`).toBeLessThanOrEqual(2);

  const name = `${PREFIX}${Date.now()}`;
  const created = await json<{ volume: Volume }>(
    await session.api.post("/api/v2/volumes", { data: { name, size_gb: 1, encrypted: true }, timeout: 60_000 }),
    200,
    "creating a 1 GB volume",
  );
  const id = created.volume.volume_id;
  let removed = false;
  try {
    expect(created.volume.status, `the new volume is ${created.volume.status}: the storage server did not make it`).toBe("available");
    const read = await json<{ volume: Volume }>(await session.api.get(`/api/v2/volumes/${id}`), 200, "reading the new volume back");
    expect(read.volume.status, "the new volume read back").toBe("available");
    expect(read.volume.size_gb, "the new volume's size").toBe(1);
    const listed = await json<{ volumes: Volume[] }>(await session.api.get("/api/v2/volumes"), 200, "the volume list");
    expect(
      listed.volumes.some((v) => v.volume_id === id),
      "the new volume is not in the customer's list (they pay for what they cannot see)",
    ).toBe(true);

    await json(await session.api.delete(`/api/v2/volumes/${id}`, { timeout: 60_000 }), 200, "deleting the volume");
    removed = true;
    const gone = await session.api.get(`/api/v2/volumes/${id}`);
    expect(gone.status(), "the deleted volume still reads back: it is still billed").toBe(404);
  } finally {
    if (!removed) await session.api.delete(`/api/v2/volumes/${id}`);
  }
});
