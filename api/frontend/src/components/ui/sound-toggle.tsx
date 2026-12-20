"use client";

/**
 * Xcel's sounds on or off, for this device. Turning them on plays the
 * notification chime once, so the person hears what they chose.
 */
import { useCallback, useSyncExternalStore } from "react";
import { Volume2, VolumeX } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { SOUNDS_CHANGE_EVENT, SOUNDS_KEY, previewXcelSound, setSoundsEnabled, soundsEnabled } from "@/lib/xcel-sound";
import { cn } from "@/lib/utils";

function subscribe(onChange: () => void): () => void {
  const onStorage = (e: StorageEvent) => {
    if (e.key === SOUNDS_KEY) onChange();
  };
  window.addEventListener(SOUNDS_CHANGE_EVENT, onChange);
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener(SOUNDS_CHANGE_EVENT, onChange);
    window.removeEventListener("storage", onStorage);
  };
}

export function useSoundsEnabled(): [boolean, (on: boolean) => void] {
  const on = useSyncExternalStore(subscribe, () => soundsEnabled(), () => true);
  const set = useCallback((next: boolean) => {
    setSoundsEnabled(next);
    if (next) void previewXcelSound("notify");
  }, []);
  return [on, set];
}

export function SoundToggle({ className }: { className?: string }) {
  const { t } = useLocale();
  const [on, set] = useSoundsEnabled();
  const Icon = on ? Volume2 : VolumeX;
  return (
    <button
      type="button"
      onClick={() => set(!on)}
      className={cn(
        "inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-text-muted transition-colors hover:bg-surface-hover hover:text-text-primary",
        className,
      )}
      aria-pressed={on}
      title={on ? t("dash.notif.sounds_off_hint") : t("dash.notif.sounds_on_hint")}
      data-testid="sound-toggle"
    >
      <Icon className="h-3.5 w-3.5" aria-hidden />
      {on ? t("dash.notif.sounds_on") : t("dash.notif.sounds_off")}
    </button>
  );
}
