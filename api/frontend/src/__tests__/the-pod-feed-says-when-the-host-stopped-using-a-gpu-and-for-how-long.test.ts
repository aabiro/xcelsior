/**
 * When a host's own processes let go of a GPU, the API sends a `host_done`
 * item, with how long the use lasted when its start was in the window. The
 * feed says so in words, in both languages, and never shows the raw key.
 */
import { describe, expect, it } from "vitest";
import en from "@/lib/i18n/en";
import fr from "@/lib/i18n/fr";
import type { ActivityItem } from "@/lib/profile-api";
import { activityText, activityTone } from "@/features/profile/pod/copy";

function translator(dict: Record<string, string>) {
  return (key: string) => dict[key] ?? key;
}

function item(params: ActivityItem["params"]): ActivityItem {
  return {
    id: "host-1",
    at: "2026-12-09T10:00:00Z",
    gpu_device_id: "gpu-0",
    kind: "host_done",
    params,
    mine: false,
    owner_only: false,
  };
}

describe("the pod feed's host_done item", () => {
  it("says how long the host used the GPU", () => {
    const opts = { isOwner: false, locale: "en" };
    expect(activityText(translator(en), item({ minutes: 42 }), opts)).toBe(
      "The host stopped using it after 42 min",
    );
    expect(activityText(translator(fr), item({ hours: 3 }), { isOwner: false, locale: "fr" })).toMatch(
      /^L'hôte a cessé de l'utiliser après 3/,
    );
  });

  it("says only that it stopped when the start is outside the window", () => {
    expect(activityText(translator(en), item({}), { isOwner: true, locale: "en" })).toBe("The host stopped using it");
    expect(activityText(translator(fr), item({}), { isOwner: true, locale: "fr" })).toBe("L'hôte a cessé de l'utiliser");
  });

  it("marks the GPU free again, in the idle tone", () => {
    expect(activityTone("host_done")).toBe("idle");
  });
});
