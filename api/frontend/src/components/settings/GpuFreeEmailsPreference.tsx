"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { apiFetch } from "@/lib/api";
import { useLocale } from "@/lib/locale";
import { SettingsToggleRow } from "./settings-layout";

/**
 * The email sent when a GPU the person asked to hear about is free to launch
 * (hosts/gpu_free_emails.py). The notice in the inbox is sent either way.
 *
 * On by default, since the person asked for the notice. It saves the moment it
 * is toggled, like the other email switches, and reads as off while email
 * notifications are off, because none is sent then either.
 */
export function GpuFreeEmailsPreference({ emailOn = true }: { emailOn?: boolean }) {
  const { t } = useLocale();
  const [enabled, setEnabled] = useState(true);
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let live = true;
    apiFetch<{ gpu_free_emails?: boolean }>("/api/users/me/preferences")
      .then((prefs) => {
        if (!live) return;
        setEnabled(prefs.gpu_free_emails !== false);
        setReady(true);
      })
      // Left disabled: a switch for a setting we could not read would
      // invite someone to change what they cannot see.
      .catch(() => {});
    return () => { live = false; };
  }, []);

  const toggle = async () => {
    const next = !enabled;
    setSaving(true);
    try {
      await apiFetch("/api/users/me/preferences", {
        method: "PUT",
        body: JSON.stringify({ gpu_free_emails: next }),
      });
      setEnabled(next);
      toast.success(t(next ? "dash.settings.gpu_free_emails_on" : "dash.settings.gpu_free_emails_off"));
    } catch {
      toast.error(t("dash.settings.gpu_free_emails_failed"));
    } finally {
      setSaving(false);
    }
  };

  return (
    <SettingsToggleRow
      title={t("dash.settings.gpu_free_emails")}
      description={t(emailOn ? "dash.settings.gpu_free_emails_desc" : "dash.settings.gpu_free_emails_needs_email")}
      enabled={emailOn && enabled}
      onToggle={() => void toggle()}
      disabled={!emailOn || !ready || saving}
    />
  );
}
