"use client";

import { useEffect, useState } from "react";
import { Radio } from "lucide-react";
import * as api from "@/lib/api";
import { Measured } from "@/components/admin/investor-figures";

export const POLL_MS = 10_000;

/** People with the site open now. It reads on its own clock, apart from the day window. */
export function PeopleOnline() {
  const [people, setPeople] = useState<number | null | undefined>(undefined);

  useEffect(() => {
    let active = true;
    const read = () => {
      if (document.visibilityState !== "visible") return;
      api.fetchAdminOnline()
        .then((res) => { if (active) setPeople(res.status === "ok" ? res.online : null); })
        .catch(() => { if (active) setPeople(null); });
    };
    read();
    const timer = window.setInterval(read, POLL_MS);
    document.addEventListener("visibilitychange", read);
    return () => {
      active = false;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", read);
    };
  }, []);

  if (people === undefined) return <div className="h-28 rounded-xl bg-surface skeleton-pulse" />;
  return (
    <Measured
      seriesId="people-online"
      status={people === null ? "unavailable" : "ok"}
      label="People online"
      value={String(people ?? "")}
      note="Everyone with the site open right now, signed in or not. You and other admins are not counted."
      icon={Radio}
      glow="emerald"
    />
  );
}
