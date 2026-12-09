"use client";

/**
 * One GPU's benchmark, read once per run. The rack's selected card and the
 * GPUs section share the read: the key includes `benched_at`, so a new run is
 * read again and an old one never is.
 */
import { useEffect, useState } from "react";
import { profileApi, type GpuBench } from "@/lib/profile-api";

const cache = new Map<string, Promise<GpuBench>>();

function readBench(handle: string, gpuId: string, benchedAt: string | null): Promise<GpuBench> {
  const key = `${handle}|${gpuId}|${benchedAt ?? ""}`;
  let read = cache.get(key);
  if (!read) {
    read = profileApi.bench(handle, gpuId);
    cache.set(key, read);
    read.catch(() => cache.delete(key));
  }
  return read;
}

export function useBench(
  handle: string,
  gpuId: string | null,
  benchedAt: string | null,
): { bench: GpuBench | null; failed: boolean; loading: boolean } {
  const key = gpuId ? `${handle}|${gpuId}|${benchedAt ?? ""}` : "";
  const [state, setState] = useState<{ key: string; bench: GpuBench | null; failed: boolean }>({
    key: "",
    bench: null,
    failed: false,
  });

  useEffect(() => {
    if (!gpuId) return;
    let live = true;
    readBench(handle, gpuId, benchedAt).then(
      (bench) => live && setState({ key, bench, failed: false }),
      () => live && setState({ key, bench: null, failed: true }),
    );
    return () => {
      live = false;
    };
  }, [handle, gpuId, benchedAt, key]);

  if (!gpuId || state.key !== key) return { bench: null, failed: false, loading: !!gpuId };
  return { bench: state.bench, failed: state.failed, loading: false };
}
