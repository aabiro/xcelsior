"use client";

/**
 * 01 About: what the person wrote, and the facts the platform holds about
 * them: where, since when, the SLA they host under, and what is verified. A
 * fact the person does not have yet is dimmed and says so in red, so it reads
 * as missing rather than as a plain value (owner, 2026-12-10). The owner edits
 * the text right here, from the pencil beside it.
 */
import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import Link from "next/link";
import { ArrowRight, BadgeCheck, Calendar, Check, MapPin, PenLine, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import { useLocale } from "@/lib/locale";
import { profileApi, type PublicProfile } from "@/lib/profile-api";
import { subdivisionName, useSubdivisionNames } from "@/features/serverless/region-names";
import SectionLabel from "@/features/profile/SectionLabel";
import BadgeArt from "@/features/profile/BadgeArt";
import { badgeVisual } from "@/features/profile/badge-catalog";
import { ABOUT_MAX, countryLabel, formatCount, formatDay } from "@/features/profile/format";
import { badgeName, pctText, tf, type Translate } from "@/features/profile/text";

const SLA_TIERS = new Set(["community", "secure", "dedicated"]);
/** Where a host finishes payout setup, which is what verifies who they are. */
const VERIFY_PATH = "/dashboard/earnings";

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
  /** Not held yet: dimmed, its value in red. */
  missing?: boolean;
  /** The owner's way to get it. */
  action?: { href: string; label: string };
  c: [string, string];
  icon: (size: number) => ReactNode;
}

/** The About text, edited where it shows: a pencil, then a text box with Save and Cancel. */
function AboutText({
  about,
  owner,
  onSaved,
  t,
}: {
  about: string;
  owner: boolean;
  onSaved?: (about: string) => void;
  t: Translate;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(about);
  const [busy, setBusy] = useState(false);
  const box = useRef<HTMLTextAreaElement>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const text = about.trim();
  const left = ABOUT_MAX - draft.trim().length;

  useEffect(() => {
    if (editing) box.current?.focus();
  }, [editing]);

  const start = () => {
    setDraft(about);
    setEditing(true);
  };
  const stop = () => {
    setEditing(false);
    requestAnimationFrame(() => opener.current?.focus());
  };
  const save = async () => {
    const next = draft.trim();
    if (next.length > ABOUT_MAX || busy) return;
    if (next === text) {
      stop();
      return;
    }
    setBusy(true);
    try {
      const me = await profileApi.update({ about: next });
      onSaved?.(me.profile?.about ?? next);
      toast.success(t("profile.studio.saved"), { id: "profile-save" });
      stop();
    } catch {
      toast.error(t("profile.studio.save_failed"), { id: "profile-save" });
    } finally {
      setBusy(false);
    }
  };
  const keys = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      stop();
    } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      void save();
    }
  };

  if (!owner || !onSaved) {
    return text ? <p className="pf-about__text">{text}</p> : <span />;
  }
  if (editing) {
    return (
      <div className="pf-about__edit">
        <label htmlFor="pf-about-text" className="pf-label pf-mono">
          {t("profile.studio.about")}
          {left <= Math.round(ABOUT_MAX * 0.15) ? (
            <span className={`pf-label__count${left < 0 ? " pf-label__count--over" : ""}`} aria-live="polite">
              {left < 0 ? tf(t, "profile.studio.too_long", { n: -left }) : tf(t, "profile.studio.chars_left", { n: left })}
            </span>
          ) : null}
        </label>
        <textarea
          ref={box}
          id="pf-about-text"
          className="pf-input pf-about__input"
          rows={4}
          value={draft}
          placeholder={t("profile.about.empty_owner")}
          aria-invalid={left < 0 || undefined}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={keys}
          data-testid="about-input"
        />
        <div className="pf-about__acts">
          <button type="button" className="pf-btn pf-btn--ghost" onClick={stop} disabled={busy}>
            {t("profile.about.cancel")}
          </button>
          <button type="button" className="pf-btn pf-btn--pri" onClick={() => void save()} disabled={busy || left < 0} data-testid="about-save">
            <Check size={15} strokeWidth={2.4} aria-hidden="true" />
            {t("profile.about.save")}
          </button>
        </div>
      </div>
    );
  }
  return (
    <p className={`pf-about__text${text ? "" : " pf-about__text--empty"}`}>
      {text || t("profile.about.empty_owner")}
      <button
        ref={opener}
        type="button"
        className="pf-about__pen pf-tipw"
        onClick={start}
        aria-label={t("profile.about.edit")}
        data-testid="about-edit"
      >
        <PenLine size={16} aria-hidden="true" />
        <span className="pf-tip" role="tooltip">
          {t("profile.about.edit")}
        </span>
      </button>
    </p>
  );
}

export default function AboutSection({
  profile,
  code,
  owner,
  onAboutSaved,
}: {
  profile: PublicProfile;
  code: string;
  owner: boolean;
  /** The owner saved a new About text. */
  onAboutSaved?: (about: string) => void;
}) {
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
  const unverified = !f.identity_verified && !f.payouts_verified;
  facts.push({
    key: "verified",
    label: t("profile.fact.verified"),
    value: verified,
    missing: unverified,
    // A host's identity is checked when they set up payouts; the owner gets the way there.
    action: owner && profile.host && !f.identity_verified ? { href: VERIFY_PATH, label: t("profile.fact.verify_action") } : undefined,
    sub:
      profile.host && f.gpus_total > 0
        ? tf(t, "profile.fact.gpus_of", { n: formatCount(f.gpus_verified, locale), total: formatCount(f.gpus_total, locale) })
        : undefined,
    c: ["#7ff0ff", "#6d5dfc"],
    icon: (s) => (f.identity_verified || f.payouts_verified ? <Check size={s} strokeWidth={2.4} /> : <BadgeCheck size={s} strokeWidth={2.1} />),
  });

  return (
    <section aria-labelledby="profile-about">
      <SectionLabel code={code} id="profile-about">
        {t("profile.section.about")}
      </SectionLabel>
      <div className="pf-about">
        <AboutText about={profile.about} owner={owner} onSaved={onAboutSaved} t={t} />
        <dl className="pf-facts">
          {facts.map((fact) => (
            <div
              key={fact.key}
              className={`pf-fact pf-lift${fact.missing ? " is-missing" : ""}`}
              data-testid={`fact-${fact.key}`}
            >
              <Medal c1={fact.c[0]} c2={fact.c[1]}>
                {fact.icon}
              </Medal>
              <dt className="pf-mono">{fact.label}</dt>
              <dd>
                <span className="pf-fact__v">{fact.value}</span>
                {fact.sub ? <span> {fact.sub}</span> : null}
                {fact.action ? (
                  <Link href={fact.action.href} className="pf-fact__go pf-mono">
                    {fact.action.label}
                    <ArrowRight size={13} aria-hidden="true" />
                  </Link>
                ) : null}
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
