"use client";

import { useCallback, useEffect, useState } from "react";
import { Loader2, MonitorCheck } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { StaggerItem } from "@/components/ui/motion";
import { useLocale } from "@/lib/locale";
import {
  fetchTrustedBrowsers,
  removeAllTrustedBrowsers,
  removeTrustedBrowser,
  type TrustedBrowser,
} from "@/lib/trusted-browsers";
import { SettingsSection } from "./settings-layout";

/**
 * Settings > Security: the browsers this account trusts.
 *
 * A trusted browser still signs in after a stranger has used up the account's
 * password attempts ("Trust this browser" on the sign-in page). Each row shows
 * the browser and system its User-Agent named and when it was last used, with
 * Remove; Remove all clears every one, this browser included. A password
 * reset or change already removes all but the browser that made it.
 */
export function TrustedBrowsersCard() {
  const { t, locale } = useLocale();
  const [browsers, setBrowsers] = useState<TrustedBrowser[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);
  const [confirmAll, setConfirmAll] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await fetchTrustedBrowsers();
      setBrowsers(res.browsers || []);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const lastUsed = (value: string | null) =>
    value ? new Date(value).toLocaleString(locale === "fr" ? "fr-CA" : "en-CA") : "--";

  async function remove(id: string) {
    setRemoving(id);
    try {
      await removeTrustedBrowser(id);
      setBrowsers((current) => (current || []).filter((b) => b.id !== id));
      toast.success(t("dash.settings.trusted_removed"));
    } catch {
      toast.error(t("dash.settings.trusted_remove_failed"));
    } finally {
      setRemoving(null);
    }
  }

  async function removeAll() {
    setConfirmAll(false);
    setRemoving("all");
    try {
      await removeAllTrustedBrowsers();
      setBrowsers([]);
      toast.success(t("dash.settings.trusted_removed_all"));
    } catch {
      toast.error(t("dash.settings.trusted_remove_failed"));
    } finally {
      setRemoving(null);
    }
  }

  const removeAllButton =
    browsers && browsers.length > 1 ? (
      <Button
        variant="outline"
        size="sm"
        className="text-accent-red border-accent-red/30 hover:bg-accent-red/10"
        onClick={() => setConfirmAll(true)}
        disabled={removing !== null}
      >
        {removing === "all" ? <Loader2 className="h-3 w-3 animate-spin" /> : t("dash.settings.trusted_remove_all")}
      </Button>
    ) : null;

  return (
    <StaggerItem>
      <SettingsSection
        icon={MonitorCheck}
        title={t("dash.settings.trusted_title")}
        description={t("dash.settings.trusted_desc")}
        accent="emerald"
        action={removeAllButton}
      >
        <div className="space-y-3" data-testid="trusted-browsers">
          {browsers === null && !failed ? (
            <div className="flex items-center justify-center py-6">
              <Loader2 className="h-5 w-5 animate-spin text-text-muted" />
            </div>
          ) : failed ? (
            <p className="text-sm text-text-muted">{t("dash.settings.trusted_load_failed")}</p>
          ) : browsers && browsers.length === 0 ? (
            <p className="text-sm text-text-muted">{t("dash.settings.trusted_none")}</p>
          ) : (
            (browsers || []).map((b) => (
              <div
                key={b.id}
                className="flex items-center justify-between rounded-lg border border-border/60 bg-navy-light/30 p-3 transition-colors hover:bg-surface-hover"
              >
                <div className="space-y-0.5 min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <p className="text-sm font-medium truncate">{b.label || t("dash.settings.trusted_unknown")}</p>
                    {b.current && (
                      <span className="shrink-0 rounded-full bg-emerald/15 px-2 py-0.5 text-[10px] font-medium text-emerald ring-1 ring-emerald/20">
                        {t("dash.settings.trusted_current")}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-text-muted">
                    {t("dash.settings.trusted_last_used")} {lastUsed(b.last_used_at)}
                  </p>
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  className="ml-3 shrink-0 text-accent-red border-accent-red/30 hover:bg-accent-red/10"
                  onClick={() => void remove(b.id)}
                  disabled={removing !== null}
                >
                  {removing === b.id ? <Loader2 className="h-3 w-3 animate-spin" /> : t("dash.settings.trusted_remove")}
                </Button>
              </div>
            ))
          )}
        </div>
      </SettingsSection>
      <ConfirmDialog
        open={confirmAll}
        title={t("dash.settings.trusted_remove_all_title")}
        description={t("dash.settings.trusted_remove_all_desc")}
        confirmLabel={t("dash.settings.trusted_remove_all")}
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={() => void removeAll()}
        onCancel={() => setConfirmAll(false)}
      />
    </StaggerItem>
  );
}
