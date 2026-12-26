"use client";

import { useSyncExternalStore } from "react";
import { Radio } from "lucide-react";
import * as api from "@/lib/api";
import { useLocale } from "@/lib/locale";
import { Measured } from "@/components/admin/investor-figures";

export const POLL_MS = 10_000;

/**
 * `refused` is nginx's whitelist saying this address may not see the count
 * (api/nginx/xcelsior.conf). It is not a failure, so nothing is drawn for it.
 */
type People = { state: "loading" | "unavailable" | "refused" } | { state: "ok"; count: number };

const LOADING: People = { state: "loading" };
let people: People = LOADING;
let timer: number | undefined;
const listeners = new Set<() => void>();

function set(next: People) {
  if (!listeners.size) return;
  people = next;
  listeners.forEach((listener) => listener());
}

async function read() {
  if (document.visibilityState !== "visible") return;
  try {
    const res = await api.fetchAdminOnline();
    set(res.status === "ok" && res.online !== null
      ? { state: "ok", count: res.online }
      : { state: "unavailable" });
  } catch (error) {
    set({ state: (error as { status?: number } | null)?.status === 403 ? "refused" : "unavailable" });
  }
}

/** The top bar and the overview share one clock, so they never disagree. */
function subscribe(listener: () => void) {
  listeners.add(listener);
  if (listeners.size === 1) {
    void read();
    timer = window.setInterval(read, POLL_MS);
    document.addEventListener("visibilitychange", read);
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size) return;
    window.clearInterval(timer);
    document.removeEventListener("visibilitychange", read);
    people = LOADING;
  };
}

const usePeopleOnline = () => useSyncExternalStore(subscribe, () => people, () => LOADING);

/** The count in the dashboard's top bar. A phone has no room for it there. */
export function PeopleOnlineChip() {
  const { t } = useLocale();
  const now = usePeopleOnline();
  if (now.state !== "ok") return null;
  const label = `${t("dash.people_online")}: ${now.count}`;
  return (
    <div
      role="status"
      aria-label={label}
      title={label}
      data-people-online
      className="hidden h-10 shrink-0 items-center gap-1.5 px-2 text-base font-semibold text-text-primary sm:flex"
    >
      <Radio className="h-4 w-4 text-emerald" aria-hidden="true" />
      <span className="font-mono">{now.count}</span>
    </div>
  );
}

/** People with the site open now. It reads on its own clock, apart from the day window. */
export function PeopleOnline() {
  const now = usePeopleOnline();
  if (now.state === "refused") return null;
  if (now.state === "loading") return <div className="h-28 rounded-xl bg-surface skeleton-pulse" />;
  return (
    <Measured
      seriesId="people-online"
      status={now.state}
      label="People online"
      value={now.state === "ok" ? String(now.count) : ""}
      note="Everyone with the site open right now, signed in or not. You and other admins are not counted."
      icon={Radio}
      glow="emerald"
    />
  );
}
