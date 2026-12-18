/**
 * What a renter reads about a stopped instance's disk (`control_plane/disk_store.py`).
 *
 * When the platform stores disks (`stop_keeps_disk`), a stop pushes the
 * container's disk off its host and the next start restores it on any
 * matching machine. It is billed per GB-month: the stop's rate for 7 days,
 * then that day's rate. Without disk storage a start begins again from the
 * image, as it always did.
 */
import type { StoredDisk } from "@/lib/api";
import { formatMicros } from "@/lib/format-units";

type Translate = (key: string, params?: Record<string, string | number>) => string;

/** A disk's size in decimal GB, as it is billed: 12_345_000_000 → "12.3 GB". */
export function diskSize(bytes: number): string {
  return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
}

function day(iso: string, locale: string): string {
  return new Date(iso).toLocaleDateString(locale === "fr" ? "fr-CA" : "en-CA", {
    dateStyle: "medium",
  });
}

/** The line under a stopped instance's status. */
export function storedDiskLine(
  disk: StoredDisk | null | undefined,
  keepsDisk: boolean,
  t: Translate,
  locale: string,
): string {
  if (disk?.state === "storing") return t("dash.instances.disk_storing");
  if (disk?.state === "stored") {
    const params = {
      size: diskSize(disk.size_bytes),
      rate: formatMicros(disk.rate_micros_per_gb_month),
      monthly: formatMicros(disk.monthly_micros),
      date: day(disk.lock_until, locale),
    };
    const line = t(disk.locked ? "dash.instances.disk_stored_locked" : "dash.instances.disk_stored_today", params);
    return disk.last_store_failed ? `${line} ${t("dash.instances.disk_last_store_failed")}` : line;
  }
  return t(keepsDisk ? "dash.instances.disk_none" : "dash.instances.stopped_storage");
}

/** The confirm dialog's description for stop, start and restart. */
export function lifecycleDescription(
  action: "stop" | "start" | "restart",
  { stopped, keepsDisk, disk }: { stopped: boolean; keepsDisk: boolean; disk: StoredDisk | null | undefined },
  t: Translate,
): string {
  if (action === "stop") {
    return t(keepsDisk ? "dash.instances.confirm_stop_keeps_disk" : "dash.instances.confirm_stop");
  }
  if (action === "restart" && !stopped) return t("dash.instances.confirm_restart_running");
  return t(disk?.state === "stored" ? "dash.instances.confirm_start_from_disk" : "dash.instances.confirm_start_fresh");
}

/**
 * The message for a start refused because of the disk, or null. The API's 409
 * carries the reason as its error message: the disk is still being stored, or
 * there is no disk registry to restore it from right now.
 */
export function diskStartRefusal(message: string): string | null {
  if (/disk_being_stored/.test(message)) return "dash.instances.disk_storing_wait";
  if (/disk_registry_unavailable/.test(message)) return "dash.instances.disk_registry_unavailable";
  return null;
}
