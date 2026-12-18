import { describe, it, expect } from "vitest";
import en from "@/lib/i18n/en";
import fr from "@/lib/i18n/fr";
import type { StoredDisk } from "@/lib/api";
import { diskSize, diskStartRefusal, lifecycleDescription, storedDiskLine } from "@/lib/stored-disk";

function translator(dictionary: Record<string, string>) {
  return (key: string, vars?: Record<string, string | number>) => {
    const text = dictionary[key];
    if (text === undefined) throw new Error(`missing translation ${key}`);
    return text.replace(/\{(\w+)\}/g, (_m, name) => String(vars?.[name] ?? `{${name}}`));
  };
}
const t = translator(en as Record<string, string>);

function stored(extra: Partial<Extract<StoredDisk, { state: "stored" }>> = {}): StoredDisk {
  return {
    state: "stored",
    size_bytes: 12_345_000_000,
    rate_micros_per_gb_month: 25_000,
    monthly_micros: 308_625,
    locked: true,
    lock_until: "2026-12-25T12:00:00+00:00",
    last_store_failed: false,
    ...extra,
  };
}

describe("a stopped instance says what became of its disk", () => {
  it("gives the size in decimal GB, as it is billed", () => {
    expect(diskSize(12_345_000_000)).toBe("12.3 GB");
    expect(diskSize(0)).toBe("0.0 GB");
  });

  it("says the disk is still being stored", () => {
    expect(storedDiskLine({ state: "storing" }, true, t, "en")).toBe(en["dash.instances.disk_storing"]);
  });

  it("gives the size, the locked rate, the monthly cost and the day the lock ends", () => {
    const line = storedDiskLine(stored(), true, t, "en");
    expect(line).toContain("12.3 GB");
    expect(line).toContain("$0.0250 per GB-month");
    expect(line).toContain("about $0.3086 a month");
    expect(line).toContain("Dec 25, 2026");
    expect(line).not.toContain("{");
  });

  it("gives today's rate once the lock has ended", () => {
    const line = storedDiskLine(stored({ locked: false, rate_micros_per_gb_month: 30_000 }), true, t, "en");
    expect(line).toContain("today's rate, $0.0300 per GB-month");
    expect(line).not.toContain("Dec 25");
  });

  it("says when the last run's disk could not be stored", () => {
    const line = storedDiskLine(stored({ last_store_failed: true }), true, t, "en");
    expect(line.endsWith(en["dash.instances.disk_last_store_failed"])).toBe(true);
  });

  it("says no disk is stored, or keeps the old line when disks are not stored", () => {
    expect(storedDiskLine(null, true, t, "en")).toBe(en["dash.instances.disk_none"]);
    expect(storedDiskLine(undefined, false, t, "en")).toBe(en["dash.instances.stopped_storage"]);
  });

  it("writes the French line with the French date", () => {
    const line = storedDiskLine(stored(), true, translator(fr as Record<string, string>), "fr");
    expect(line).toContain("12.3 GB");
    expect(line).toContain("2026");
    expect(line).not.toContain("{");
  });

  it("tells a stop whether the disk is kept", () => {
    const off = { stopped: false, disk: null };
    expect(lifecycleDescription("stop", { ...off, keepsDisk: true }, t)).toBe(en["dash.instances.confirm_stop_keeps_disk"]);
    expect(lifecycleDescription("stop", { ...off, keepsDisk: false }, t)).toBe(en["dash.instances.confirm_stop"]);
  });

  it("tells a start whether it begins from the stored disk or the image", () => {
    const base = { stopped: true, keepsDisk: true };
    expect(lifecycleDescription("start", { ...base, disk: stored() }, t)).toBe(en["dash.instances.confirm_start_from_disk"]);
    expect(lifecycleDescription("start", { ...base, disk: { state: "storing" } }, t)).toBe(
      en["dash.instances.confirm_start_fresh"],
    );
    expect(lifecycleDescription("start", { ...base, disk: null }, t)).toBe(en["dash.instances.confirm_start_fresh"]);
  });

  it("tells a restart of a running instance that it gets a fresh container, and a stopped one that it starts", () => {
    expect(lifecycleDescription("restart", { stopped: false, keepsDisk: true, disk: null }, t)).toBe(
      en["dash.instances.confirm_restart_running"],
    );
    expect(lifecycleDescription("restart", { stopped: true, keepsDisk: true, disk: stored() }, t)).toBe(
      en["dash.instances.confirm_start_from_disk"],
    );
  });

  it("explains a start refused because of the disk, and nothing else", () => {
    // The API's 409 carries the reason as its error message (api.py http_exception_handler).
    expect(t(diskStartRefusal("disk_being_stored")!)).toBe(en["dash.instances.disk_storing_wait"]);
    expect(t(diskStartRefusal("disk_registry_unavailable")!)).toBe(en["dash.instances.disk_registry_unavailable"]);
    expect(diskStartRefusal("spend_cap_reached")).toBeNull();
  });
});
