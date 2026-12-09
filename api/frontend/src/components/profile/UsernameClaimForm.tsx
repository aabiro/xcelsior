"use client";

import { useState } from "react";
import { Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { setUsername, usernameRefusalReason } from "@/lib/api";
import { useLocale } from "@/lib/locale";
import { UsernameHint, useUsernameCheck, useUsernameReasonText } from "@/components/profile/username-check";

/**
 * A handle field with its live check and one button that claims it
 * (`PUT /api/auth/me/username`). The button waits for the server's yes; a
 * handle taken between the check and the click is reported, not retried.
 */
export function UsernameClaimForm({
  initial = "",
  current = null,
  submitLabel,
  busyLabel,
  onClaimed,
  onCancel,
  autoFocus = false,
  inputId = "claim-username",
}: {
  initial?: string;
  /** The account's handle now, so re-entering it does not count as a change. */
  current?: string | null;
  submitLabel: string;
  busyLabel: string;
  onClaimed: (handle: string) => void | Promise<void>;
  onCancel?: () => void;
  autoFocus?: boolean;
  inputId?: string;
}) {
  const { t } = useLocale();
  const reasonText = useUsernameReasonText();
  const [value, setValue] = useState(initial);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const check = useUsernameCheck(value);
  const ready = check.status === "available" && check.result.canonical !== current;
  const hintId = `${inputId}-hint`;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!ready || saving) return;
    setSaving(true);
    setError("");
    try {
      const res = await setUsername(value.trim());
      await onClaimed(res.username);
    } catch (err) {
      const reason = usernameRefusalReason(err);
      setError(reason ? reasonText(reason) : err instanceof Error ? err.message : t("auth.username.save_failed"));
    } finally {
      setSaving(false);
    }
  }

  return (
    <form onSubmit={submit} noValidate className="space-y-2">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
        <div className="relative min-w-0 flex-1">
          <span
            aria-hidden
            className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-sm text-text-muted"
          >
            @
          </span>
          <Input
            id={inputId}
            name="username"
            aria-label={t("auth.username.label")}
            aria-describedby={hintId}
            aria-invalid={check.status === "unavailable"}
            value={value}
            onChange={(e) => {
              setValue(e.target.value);
              setError("");
            }}
            placeholder={t("auth.username.placeholder")}
            autoComplete="username"
            autoCapitalize="none"
            autoCorrect="off"
            spellCheck={false}
            maxLength={64}
            autoFocus={autoFocus}
            className="pl-7"
          />
        </div>
        <div className="flex gap-2">
          <Button type="submit" size="sm" disabled={!ready || saving}>
            {saving ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {busyLabel}
              </>
            ) : (
              submitLabel
            )}
          </Button>
          {onCancel ? (
            <Button type="button" size="sm" variant="ghost" onClick={onCancel}>
              {t("auth.username.cancel")}
            </Button>
          ) : null}
        </div>
      </div>
      {check.status === "idle" ? (
        <p id={hintId} className="text-xs text-text-muted">
          {t("auth.username.help")}
        </p>
      ) : (
        <UsernameHint id={hintId} state={check} onPick={setValue} />
      )}
      {error ? (
        <p role="alert" className="text-xs text-accent-red">
          {error}
        </p>
      ) : null}
    </form>
  );
}
