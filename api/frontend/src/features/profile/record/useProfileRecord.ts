"use client";

/**
 * One read of `/api/profiles/{handle}/record` shared by every piece that draws
 * from it (the calendar, the hero's signature art, "what ran here"), so the
 * page asks once per minute at most.
 */
import { useEffect, useState } from "react";
import { profileApi, type ProfileRecord } from "@/lib/profile-api";

const TTL_MS = 60_000;
const cache = new Map<string, { at: number; promise: Promise<ProfileRecord> }>();

function load(handle: string): Promise<ProfileRecord> {
  const hit = cache.get(handle);
  if (hit && Date.now() - hit.at < TTL_MS) return hit.promise;
  const promise = profileApi.record(handle);
  cache.set(handle, { at: Date.now(), promise });
  promise.catch(() => cache.delete(handle));
  return promise;
}

export function useProfileRecord(handle: string): {
  record: ProfileRecord | null;
  failed: boolean;
} {
  const [state, setState] = useState<{ handle: string; record: ProfileRecord | null; failed: boolean }>({
    handle,
    record: null,
    failed: false,
  });
  useEffect(() => {
    let live = true;
    load(handle).then(
      (record) => live && setState({ handle, record, failed: false }),
      () => live && setState({ handle, record: null, failed: true }),
    );
    return () => {
      live = false;
    };
  }, [handle]);
  if (state.handle !== handle) return { record: null, failed: false };
  return { record: state.record, failed: state.failed };
}
