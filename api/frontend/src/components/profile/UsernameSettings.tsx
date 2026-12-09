"use client";

import { useState } from "react";
import { AtSign } from "lucide-react";
import { toast } from "sonner";
import { Input, Label } from "@/components/ui/input";
import type { User } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { UsernameClaimForm } from "@/components/profile/UsernameClaimForm";
import { numberLocale } from "@/features/profile/format";

/**
 * The handle in Settings > Profile: claim one, or change it once the rename
 * cooldown allows. `can_rename_at` comes from the server, which sends it only
 * while a change has to wait.
 */
export function UsernameSettings({ user, onUpdated }: { user: User; onUpdated: () => Promise<void> }) {
  const { t, locale } = useLocale();
  const [editing, setEditing] = useState(false);
  const handle = user.username ?? null;
  const renameAt = handle && user.can_rename_at ? new Date(user.can_rename_at) : null;
  const renameDate = renameAt
    ? new Intl.DateTimeFormat(numberLocale(locale), { dateStyle: "long" }).format(renameAt)
    : null;

  return (
    <div className="space-y-2">
      <Label htmlFor="settings-username">{t("auth.username.label")}</Label>
      {editing ? (
        <UsernameClaimForm
          inputId="settings-username"
          initial={handle ?? user.username_suggestion ?? ""}
          current={handle}
          submitLabel={t("auth.username.save")}
          busyLabel={t("auth.username.saving")}
          autoFocus
          onCancel={() => setEditing(false)}
          onClaimed={async (next) => {
            toast.success(t("auth.username.claimed", { handle: next }));
            await onUpdated();
            setEditing(false);
          }}
        />
      ) : (
        <div className="flex flex-wrap items-center gap-3">
          <Input
            id="settings-username"
            value={handle ? `@${handle}` : ""}
            placeholder={t("auth.username.none_yet")}
            disabled
            className="max-w-xs opacity-70"
          />
          {renameDate ? null : (
            <button
              type="button"
              onClick={() => setEditing(true)}
              className="inline-flex min-h-11 items-center gap-1.5 text-sm font-medium text-accent-cyan hover:underline sm:min-h-0"
            >
              <AtSign className="h-4 w-4" aria-hidden />
              {handle ? t("auth.username.change") : t("auth.username.claim_short")}
            </button>
          )}
        </div>
      )}
      <p className="text-xs text-text-muted">{t("auth.username.settings_desc")}</p>
      {renameDate ? (
        <p className="text-xs text-text-muted">{t("auth.username.cooldown_until", { date: renameDate })}</p>
      ) : null}
      {handle ? <p className="text-xs text-text-muted">{t("auth.username.redirect_note")}</p> : null}
    </div>
  );
}
