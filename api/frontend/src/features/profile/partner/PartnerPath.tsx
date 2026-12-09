"use client";

/**
 * A partner's path, under the hero's tagline (Partner.dc.html): LISTED,
 * VERIFIED BY JOBS, CORE, joined by gradient lines. Every step comes from the
 * profile read. A reached step carries its glowing dot and the day it was
 * reached; a step not reached yet is drawn hollow and carries no date.
 */
import type { PartnerSection, PartnerStage } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { fmtMonthDay, type UiLocale } from "../record/kit";

/** Each stage's label, written out so the i18n check sees every key. */
const LABEL: Record<PartnerStage, string> = {
  listed: "profile.partner.path_listed",
  verified: "profile.partner.path_verified",
  core: "profile.partner.path_core",
};

/** When the partner reached `stage` (UTC ISO 8601), or null while it has not. */
export function reachedAt(partner: PartnerSection | null | undefined, stage: PartnerStage): string | null {
  return partner?.path.find((step) => step.stage === stage)?.reached_at ?? null;
}

/** The partner is on core now: an operator placed it there and has not taken it off. */
export function isOnCore(partner: PartnerSection | null | undefined): boolean {
  return reachedAt(partner, "core") !== null;
}

export function PartnerPath({ partner }: { partner: PartnerSection }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  if (!partner.path.length) return null;
  return (
    <ol className="pgx-mono pgx-pt-path" aria-label={t("profile.partner.path_aria")} data-testid="partner-path">
      {partner.path.map((step, i) => {
        const at = step.reached_at;
        return (
          <li key={step.stage} className={`pgx-pt-step${at ? "" : " is-ahead"}`} data-stage={step.stage} data-reached={at ? "true" : "false"}>
            {i ? <span className="pgx-pt-step-line" aria-hidden="true" /> : null}
            <span className="pgx-pt-step-in">
              <span className="pgx-pt-step-dot" aria-hidden="true" />
              <span className="pgx-pt-step-t">{t(LABEL[step.stage])}</span>
              {at ? (
                <time className="pgx-pt-step-d" dateTime={at}>
                  {fmtMonthDay(at, locale)}
                </time>
              ) : (
                <span className="pgx-sr">{t("profile.partner.path_ahead")}</span>
              )}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
