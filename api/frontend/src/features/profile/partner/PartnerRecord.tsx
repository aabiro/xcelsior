"use client";

/**
 * 04 Record on a partner profile: hours served on each of the last 90 days
 * (paused days in amber), the team with public profiles, and what reviews
 * praise. Counts only, never an average.
 */
import { useEffect, useId, useState } from "react";
import Link from "next/link";
import { profileApi, type PublicProfile, type ReviewsPage } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { fmtMonthDay, fmtNumber, grad, rgba, type UiLocale } from "../record/kit";
import { formatPct } from "../format";
import { useProfileRecord } from "../record/useProfileRecord";
import { Avatar } from "../reviews/Avatar";
import { PRAISE, REVIEW_TAGS } from "../reviews/praise";

export const RECORD_DAYS = 90;

/** A day's bar, as the partner design draws it: full at 100%, 30 px lower per point lost. */
export function uptimeBarHeight(pct: number): number {
  return Math.max(4, Math.round(48 - (100 - pct) * 30));
}

/** The last 90 days, from the first day anything was observed; a later unobserved day stays a gap. */
export function recordDays<T extends { uptime_pct: number | null }>(days: T[]): T[] {
  const last = days.slice(-RECORD_DAYS);
  const first = last.findIndex((d) => d.uptime_pct != null);
  return first < 0 ? [] : last.slice(first);
}

export function PartnerRecord({ profile, code = "04" }: { profile: PublicProfile; code?: string }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const { record, failed } = useProfileRecord(profile.handle);
  const [reviews, setReviews] = useState<ReviewsPage | null>(null);

  useEffect(() => {
    let live = true;
    profileApi.reviews(profile.handle).then(
      (p) => live && setReviews(p),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [profile.handle]);

  const days = record ? recordDays(record.days) : [];
  const served = days.reduce((s, d) => s + (d.paused ? 0 : d.hours), 0);
  const obs = profile.partner?.observed;
  const caption = [
    obs?.uptime_30d_pct != null ? t("profile.partner.cap_uptime", { pct: fmtNumber(obs.uptime_30d_pct, locale, 2) }) : null,
    obs?.job_success_pct != null ? t("profile.partner.cap_success", { pct: fmtNumber(obs.job_success_pct, locale, 1) }) : null,
    t("profile.partner.cap_hours", { hours: fmtNumber(Math.round(served), locale), days: days.length }),
  ]
    .filter(Boolean)
    .join(" · ");
  const date = (day: string) => fmtMonthDay(`${day}T00:00:00Z`, locale);

  const team = profile.partner?.team ?? [];
  const praise = reviews
    ? REVIEW_TAGS.map((tag) => ({ tag, n: reviews.praise[tag] ?? 0 }))
        .filter((p) => p.n > 0)
        .sort((a, b) => b.n - a.n)
    : [];

  return (
    <section id="record" aria-labelledby={`pgx-pt-rec-${uid}`}>
      <div id={`pgx-pt-rec-${uid}`} className="pgx-mono pgx-sl">
        <b>[ {code} ]</b>
        <i />
        {t("profile.record.label")}
      </div>
      {failed ? (
        <p className="pgx-mono pgx-pt-barcap" role="status">
          {t("profile.record.failed")}
        </p>
      ) : days.length ? (
        <>
          <div className="pgx-pt-bars" role="img" aria-label={caption} data-testid="partner-record">
            {days.map((d) => {
              // Each bar is that day's uptime; a day nothing observed is a gap, not 0 or 100.
              const u = d.uptime_pct;
              return (
                <span
                  key={d.day}
                  className={`pgx-pt-bar${u == null ? " is-gap" : u < 100 ? " is-short" : ""}`}
                  style={{ height: u == null ? 2 : uptimeBarHeight(u) }}
                  data-uptime={u ?? undefined}
                  title={
                    u == null
                      ? t("profile.partner.bar_gap", { date: date(d.day) })
                      : t("profile.partner.bar_tip", { date: date(d.day), pct: formatPct(u, locale, Number(u.toFixed(1)) === u ? 1 : 2) })
                  }
                />
              );
            })}
          </div>
          <div className="pgx-mono pgx-pt-barcap">
            <span>{date(days[0].day)}</span>
            <span>{caption}</span>
            <span>{date(days[days.length - 1].day)}</span>
          </div>
        </>
      ) : record ? (
        <p className="pgx-mono pgx-pt-barcap">{t("profile.record.empty")}</p>
      ) : null}

      {team.length || praise.length ? (
        <div className="pgx-pt-two" style={{ marginTop: 56, alignItems: "center" }}>
          <div className="pgx-pt-tp">
            {team.length ? (
              <>
                <span className="pgx-mono pgx-pt-tp-head">{profile.is_owner ? t("profile.partner.team_owner") : t("profile.partner.team")}</span>
                {team.map((m) => (
                  <Link key={m.handle} href={`/@${m.handle}`} className="pgx-lift pgx-pt-member" title={m.display_name || `@${m.handle}`}>
                    <Avatar
                      name={m.display_name || m.handle}
                      seed={m.handle}
                      src={m.avatar_url}
                      size={46}
                      style={{ boxShadow: "0 8px 18px rgba(0,0,0,0.25), inset 0 1px 0 rgba(255,255,255,0.35)" }}
                    />
                    <span className="pgx-mono pgx-pt-member-r">{m.role || `@${m.handle}`}</span>
                  </Link>
                ))}
              </>
            ) : null}
          </div>
          <div className="pgx-pt-tp" data-testid="partner-praise">
            {praise.length && reviews ? (
              <>
                <span className="pgx-mono pgx-pt-tp-head">
                  {reviews.count === 1 ? t("profile.partner.praise_head_one") : t("profile.partner.praise_head", { n: fmtNumber(reviews.count, locale) })}
                </span>
                {praise.map(({ tag, n }) => {
                  const p = PRAISE[tag];
                  const Icon = p.icon;
                  return (
                    <span key={tag} className="pgx-lift pgx-pt-praise" data-tag={tag}>
                      <span className="pgx-pt-praise-icon" style={{ background: grad(p.c[0], p.c[1]), boxShadow: `0 8px 18px ${rgba(p.c[1], 0.4)}, inset 0 1px 0 rgba(255,255,255,0.35)` }}>
                        <Icon size={16} strokeWidth={2.2} aria-hidden="true" />
                      </span>
                      <span style={{ display: "flex", flexDirection: "column" }}>
                        <span style={{ fontSize: 14, fontWeight: 700 }}>{t(`profile.reviews.praise_${tag}`)}</span>
                        <span className="pgx-mono" style={{ fontSize: 10, letterSpacing: "0.1em", color: "var(--pg-text-4)" }}>
                          × {fmtNumber(n, locale)}
                        </span>
                      </span>
                    </span>
                  );
                })}
              </>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
