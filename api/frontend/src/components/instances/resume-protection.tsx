"use client";

import { ShieldAlert, ShieldCheck } from "lucide-react";
import { Card } from "@/components/ui/card";
import type { Instance } from "@/lib/api";
import { useLocale } from "@/lib/locale";

/**
 * Whether a restart of the host would save this job and continue it there, and
 * how long the machine has to come back.
 *
 * Shown only when it says something: a protected job, or one that was meant to
 * be and is not (a failed save or restore, an unsupported shape). "Off" on a
 * host that never offered Automatic Resume is left out.
 */
export function ResumeProtection({ instance }: { instance: Instance }) {
  const { t } = useLocale();
  const protection = instance.resume_protection;
  if (!protection || (!protection.protected && protection.reason === "off")) return null;
  const key = `dash.instances.resume_${protection.reason}`;
  // The protected sentence names the restart window, a number only the API knows.
  const minutes = protection.restart_window_minutes;
  const vars = minutes === undefined ? undefined : { minutes };
  const text = protection.reason === "protected" && !vars ? key : t(key, vars);
  const Icon = protection.protected ? ShieldCheck : ShieldAlert;
  return (
    <Card className="flex items-start gap-3" data-testid="resume-protection">
      <Icon
        className={`h-4 w-4 mt-0.5 shrink-0 ${protection.protected ? "text-emerald" : "text-accent-gold"}`}
        aria-hidden
      />
      <div className="text-sm">
        <p className="font-semibold text-text-secondary">{t("dash.instances.resume_title")}</p>
        <p className="text-text-muted mt-0.5">{text === key ? protection.message : text}</p>
      </div>
    </Card>
  );
}
