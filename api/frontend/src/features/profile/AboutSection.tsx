"use client";

/**
 * 01 About: what the person wrote, and the facts the platform holds about
 * them: where, since when, the SLA they host under, and what is verified.
 */
import { useMemo, type CSSProperties, type ReactNode } from "react";
import { BadgeCheck, Calendar, Check, MapPin, ShieldCheck } from "lucide-react";
import { useLocale } from "@/lib/locale";
import type { PublicProfile } from "@/lib/profile-api";
import { subdivisionName, useSubdivisionNames } from "@/features/serverless/region-names";
import SectionLabel from "@/features/profile/SectionLabel";
import BadgeArt from "@/features/profile/BadgeArt";
import { badgeVisual } from "@/features/profile/badge-catalog";
import { countryLabel, formatCount, formatDay } from "@/features/profile/format";
import { badgeName, pctText, tf, type Translate } from "@/features/profile/text";

const SLA_TIERS = new Set(["community", "secure", "dedicated"]);

/**
 * Where a person is, country first, by name. The region inside the country
 * (ISO 3166-2: a state, province, prefecture, county...) is named from the
 * location catalog when a signed-in viewer can read it, otherwise by the ISO
 * name the profile carries; its code is never shown.
 */
export function usePlace(location: PublicProfile["facts"]["location"], signedIn: boolean, locale: string): string {
  const country = location?.country ?? "";
  const subdivision = location?.subdivision ?? "";
  const codes = useMemo(
    () => (country && subdivision && signedIn ? [`${country}-${subdivision}`] : []),
    [country, subdivision, signedIn],
  );
  const names = useSubdivisionNames(codes);
  if (!country) return "";
  const sub = codes.length ? subdivisionName(codes[0], names) : "";
  const localized = sub && sub.toUpperCase() !== subdivision.toUpperCase() ? sub : "";
  // The catalog's name is in the page's language; the profile's own ISO name
  // stands in when the catalog cannot be read (a signed-out visitor).
  const named = localized || location?.subdivision_name || "";
  return [countryLabel(country, locale), named].filter(Boolean).join(" · ");
}

function Medal({ c1, c2, children, size = 17 }: { c1: string; c2: string; children: (size: number) => ReactNode; size?: number }) {
  const style = { "--pf-m1": c1, "--pf-m2": c2, "--pf-msh": `${c2}66` } as CSSProperties;
  return (
    <span className="pf-medal" style={style} aria-hidden="true">
      {children(size)}
    </span>
  );
}

interface Fact {
  key: string;
  label: string;
  value: string;
  sub?: string;
  c: [string, string];
  icon: (size: number) => ReactNode;
}

export default function AboutSection({ profile, code, owner }: { profile: PublicProfile; code: string; owner: boolean }) {
  const { t: rawT, displayLocale: locale } = useLocale();
  const t = rawT as Translate;
  const f = profile.facts;
  const place = usePlace(f.location, profile.viewer.signed_in, locale);

  const facts: Fact[] = [];
  if (place) {
    facts.push({
      key: "location",
      label: t("profile.fact.location"),
      value: place,
      c: ["#ffb4a0", "#ff6f91"],
      icon: (s) => <MapPin size={s} strokeWidth={2.1} />,
    });
  }
  facts.push({
    key: "joined",
    label: t("profile.fact.joined"),
    value: formatDay(f.joined_at, locale),
    sub: f.founding ? t("profile.fact.founding") : undefined,
    c: ["#fff1b8", "#ff9f43"],
    icon: (s) => <Calendar size={s} strokeWidth={2.1} />,
  });
  if (profile.host && f.sla_tier && SLA_TIERS.has(f.sla_tier)) {
    const tier = t(`profile.sla.${f.sla_tier}`);
    facts.push({
      key: "sla",
      label: t("profile.fact.sla"),
      value: f.sla_target_pct !== null ? tf(t, "profile.fact.sla_value", { tier, pct: pctText(t, f.sla_target_pct, locale) }) : tier,
      sub: t("profile.fact.sla_credits"),
      c: ["#6ee7b7", "#0e9f96"],
      icon: (s) => <ShieldCheck size={s} strokeWidth={2.1} />,
    });
  }
  const verified =
    f.identity_verified && f.payouts_verified
      ? t("profile.fact.identity_payouts")
      : f.identity_verified
        ? t("profile.fact.identity")
        : f.payouts_verified
          ? t("profile.fact.payouts")
          : t("profile.fact.none_yet");
  facts.push({
    key: "verified",
    label: t("profile.fact.verified"),
    value: verified,
    sub:
      profile.host && f.gpus_total > 0
        ? tf(t, "profile.fact.gpus_of", { n: formatCount(f.gpus_verified, locale), total: formatCount(f.gpus_total, locale) })
        : undefined,
    c: ["#7ff0ff", "#6d5dfc"],
    icon: (s) => (f.identity_verified || f.payouts_verified ? <Check size={s} strokeWidth={2.4} /> : <BadgeCheck size={s} strokeWidth={2.1} />),
  });

  const about = profile.about.trim();

  return (
    <section aria-labelledby="profile-about">
      <SectionLabel code={code} id="profile-about">
        {t("profile.section.about")}
      </SectionLabel>
      <div className="pf-about">
        {about ? (
          <p className="pf-about__text">{about}</p>
        ) : owner ? (
          <p className="pf-about__text pf-about__text--empty">{t("profile.about.empty_owner")}</p>
        ) : (
          <span />
        )}
        <dl className="pf-facts">
          {facts.map((fact) => (
            <div key={fact.key} className="pf-fact pf-lift" data-testid={`fact-${fact.key}`}>
              <Medal c1={fact.c[0]} c2={fact.c[1]}>
                {fact.icon}
              </Medal>
              <dt className="pf-mono">{fact.label}</dt>
              <dd>
                {fact.value}
                {fact.sub ? <span> {fact.sub}</span> : null}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}

/** A member's earned badges, for a profile with no road to show them on. */
export function BadgeStrip({ profile, code }: { profile: PublicProfile; code: string }) {
  const { t: rawT } = useLocale();
  const t = rawT as Translate;
  const earned = profile.badges.filter((b) => b.status === "earned" && badgeVisual(b.key));
  if (!earned.length) return null;
  return (
    <section aria-labelledby="profile-badges">
      <SectionLabel code={code} id="profile-badges">
        {t("profile.section.badges")}
      </SectionLabel>
      <ul className="pf-badge-strip" style={{ listStyle: "none", padding: 0 }}>
        {earned.map((b) => (
          <li key={b.key} className="pf-badge-strip__item pf-lift">
            <BadgeArt badgeKey={b.key} size={64} />
            {badgeName(t, b.key)}
          </li>
        ))}
      </ul>
    </section>
  );
}

export { AboutSection };
