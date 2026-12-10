"use client";

/**
 * A public profile at /@handle: the hero, then the sections that apply to
 * this person, numbered in the order they appear. A host gets the road, the
 * record, its protection and its reviews; a member gets what they wrote and
 * the badges they hold; a partner gets its own layout (the facility and its
 * fleet). Nothing is invented for a section without data.
 *
 * The owner sees it as themselves (with Edit profile) or as a visitor would.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from "react";
import Link from "next/link";
import { Lock } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { useTheme } from "@/lib/theme";
import type { PublicProfile } from "@/lib/profile-api";
import ProfileHero from "@/features/profile/ProfileHero";
import AboutSection, { BadgeStrip } from "@/features/profile/AboutSection";
import JourneySection from "@/features/profile/JourneySection";
import ShareModal, { CopyButton } from "@/features/profile/ShareModal";
import UnlockOverlay from "@/features/profile/UnlockOverlay";
import { RecordSection, useProfileRecord } from "@/features/profile/record";
import { ProtectionSection } from "@/features/profile/protection";
import { ReviewsSection } from "@/features/profile/reviews";
import { PartnerProfile } from "@/features/profile/partner";
import { PROFILE_LAUNCH_EVENT } from "@/features/profile/partner/launch";
import PodSection from "@/features/profile/pod/PodSection";
import GpusSection from "@/features/profile/gpus/GpusSection";
import { ProfileTour, TourButton } from "@/features/profile/tour";
import MessageComposer from "@/features/messages/MessageComposer";
import { BACKDROPS } from "@/features/profile/badge-catalog";
import { badgeImageSrc, badgeMarkdown } from "@/features/profile/format";
import { useInView, useMounted, useReducedMotion } from "@/features/profile/motion";
import { tf, type Translate } from "@/features/profile/text";
import "./profile.css";

const HOSTING_PATH = "/dashboard/hosting";
const CHECKS_URL = "https://docs.xcelsior.ca/hosts#admission-gating";
const NO_MONTHS: { month: string; hours: number }[] = [];
/** The partner board's backdrop: a facility's full spectrum under a vignette (Partner.dc.html). */
const PARTNER_BACKDROP =
  "radial-gradient(circle at 50% 45%, transparent 18%, #05080f 80%), conic-gradient(from 200deg at 30% 35%, #38dbff, #9b6dff, #ff8f8f, #fde68a, #34d399, #38dbff)";

type SectionKey = "about" | "journey" | "gpus" | "badges" | "record" | "protection" | "reviews";

/** The sections this profile shows, in page order, each with its number. */
export function profileSections(
  profile: Pick<PublicProfile, "host" | "ladder" | "protection" | "badges"> & Partial<Pick<PublicProfile, "is_owner" | "road_ahead">>,
): { key: SectionKey; code: string }[] {
  const keys: SectionKey[] = ["about"];
  if (profile.host) {
    if (profile.ladder) keys.push("journey");
    keys.push("gpus", "record");
    if (profile.protection) keys.push("protection");
    keys.push("reviews");
  } else if (profile.is_owner && profile.road_ahead) {
    // An owner with no machine sees the road it would climb, all locked, and nothing empty.
    keys.push("journey");
  } else if (profile.badges.some((b) => b.status === "earned")) {
    keys.push("badges");
  }
  return keys.map((key, i) => ({ key, code: String(i + 1).padStart(2, "0") }));
}

/** The road for an owner with no machine: the ladder's own tiers from `road_ahead`, nothing reached. */
export function roadAheadView(profile: PublicProfile): PublicProfile {
  if (profile.ladder || !profile.road_ahead) return profile;
  return { ...profile, ladder: { current: "operator", steps: profile.road_ahead.steps } };
}

/** What a visitor sees of the owner's profile: the owner's controls and private figures gone. */
export function visitorView(profile: PublicProfile): PublicProfile {
  return {
    ...profile,
    is_owner: false,
    viewer: { signed_in: true, can_message: false, can_star: false, blocked: false },
    stats:
      profile.stats && !profile.show_earnings
        ? { ...profile.stats, earned_micros: null, earned_7d_micros: null }
        : profile.stats,
  };
}

function Reveal({ motion, children, delay = 0 }: { motion: boolean; children: ReactNode; delay?: number }) {
  const [ref, seen] = useInView<HTMLDivElement>(0.12);
  return (
    <div
      ref={ref}
      className={`pf-rv${motion ? " is-armed" : ""}${seen ? " is-seen" : ""}`}
      style={delay ? { animationDelay: `${delay}ms` } : undefined}
    >
      {children}
    </div>
  );
}

/** Hours by month for the card's signature, from the record the record section also reads. */
function WithMonths({ handle, children }: { handle: string; children: (months: { month: string; hours: number }[]) => ReactNode }) {
  const { record } = useProfileRecord(handle);
  return <>{children(record?.months ?? NO_MONTHS)}</>;
}

/** The backdrop drifts slower than the page and the glows a little against it. */
function useParallax(
  motion: boolean,
  backdrop: RefObject<HTMLDivElement | null>,
  glow1: RefObject<HTMLDivElement | null>,
  glow2: RefObject<HTMLDivElement | null>,
) {
  useEffect(() => {
    if (!motion) return;
    const layers: [RefObject<HTMLDivElement | null>, number][] = [
      [backdrop, 0.3],
      [glow1, -0.08],
      [glow2, -0.14],
    ];
    let raf = 0;
    const apply = () => {
      raf = 0;
      const y = window.scrollY;
      for (const [ref, k] of layers) {
        if (ref.current) ref.current.style.transform = `translate3d(0, ${(y * k).toFixed(1)}px, 0)`;
      }
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(apply);
    };
    apply();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      cancelAnimationFrame(raf);
      for (const [ref] of layers) if (ref.current) ref.current.style.transform = "";
    };
  }, [motion, backdrop, glow1, glow2]);
}

function Footer({ profile, owner, t }: { profile: PublicProfile; owner: boolean; t: Translate }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);
  if (owner) {
    const markdown = badgeMarkdown(profile);
    return (
      <footer className="pf-foot-you">
        <span className="pf-foot-you__label pf-mono">{t("profile.footer.readme")}</span>
        {profile.is_public ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={badgeImageSrc(profile)} alt={tf(t, "profile.share.badge_alt", { handle: profile.handle })} />
        ) : null}
        <CopyButton
          copied={copied}
          label={t("profile.share.copy_markdown")}
          testId="footer-copy-markdown"
          onCopy={async () => {
            try {
              await navigator.clipboard.writeText(markdown);
              setCopied(true);
              if (timer.current) clearTimeout(timer.current);
              timer.current = setTimeout(() => setCopied(false), 2000);
            } catch {
              setCopied(false);
            }
          }}
        />
      </footer>
    );
  }
  return (
    <footer className="pf-foot-visit">
      <span className="pf-foot-visit__glow" aria-hidden="true" />
      <h2>
        {t("profile.footer.host_on")} <span className="pf-gt pf-clip">Xcelsior.</span>
      </h2>
      <div className="pf-foot-visit__actions">
        <Link href={HOSTING_PATH} className="pf-btn pf-btn--pri">
          {t("profile.footer.start")}
        </Link>
        <a href={CHECKS_URL} className="pf-btn pf-btn--sec" rel="noopener noreferrer">
          {t("profile.footer.checks")}
        </a>
      </div>
    </footer>
  );
}

export default function ProfilePage({ initial }: { initial: PublicProfile }) {
  const { t: rawT } = useLocale();
  const t = rawT as Translate;
  const { theme } = useTheme();
  const mounted = useMounted();
  const reduced = useReducedMotion();
  const motion = mounted && !reduced;
  const [profile, setProfile] = useState(initial);
  const [view, setView] = useState<"you" | "public">("you");
  const [sharing, setSharing] = useState(false);
  const isOwner = profile.is_owner;
  const preview = isOwner && view === "public";
  const shown = useMemo(() => (preview ? visitorView(profile) : profile), [preview, profile]);
  const owner = isOwner && !preview;
  // A partner's page is its own layout: the facility, the fleet, the record.
  const partner = shown.kind === "partner";
  const sections = profileSections(shown);
  const code = (key: SectionKey) => sections.find((s) => s.key === key)?.code ?? "";
  const has = (key: SectionKey) => sections.some((s) => s.key === key);
  const backdropLayer = useRef<HTMLDivElement>(null);
  const glowLayer1 = useRef<HTMLDivElement>(null);
  const glowLayer2 = useRef<HTMLDivElement>(null);
  useParallax(motion, backdropLayer, glowLayer1, glowLayer2);
  const openShare = useCallback(() => setSharing(true), []);
  const closeShare = useCallback(() => setSharing(false), []);
  const backdrop = BACKDROPS[profile.backdrop] ?? BACKDROPS.grid;
  const backdropBg = partner ? PARTNER_BACKDROP : backdrop.bg;
  // A host's rack is on the page; the hero's Launch hands over to it (the pod section takes the event).
  const podOnPage = !!shown.host;
  const handle = shown.handle;
  const launch = useCallback(() => {
    window.dispatchEvent(new CustomEvent(PROFILE_LAUNCH_EVENT, { detail: { handle }, cancelable: true }));
  }, [handle]);

  const hero = (months: { month: string; hours: number }[]) => (
    <ProfileHero
      profile={shown}
      owner={owner}
      preview={preview}
      months={months}
      onProfileChange={setProfile}
      onShare={openShare}
      renderComposer={(close) => <MessageComposer handle={shown.handle} displayName={shown.display_name} onClose={close} />}
      onLaunch={podOnPage ? launch : undefined}
      podOnPage={podOnPage}
    />
  );

  return (
    <div className={`profile-page${motion ? " is-motion" : ""}${partner ? " is-partner" : ""}`} data-theme={theme}>
      <div ref={backdropLayer} className="pf-layer pf-layer--backdrop" style={{ background: backdropBg } as CSSProperties} aria-hidden="true" />
      <div ref={glowLayer1} className="pf-layer pf-layer--glow-1" aria-hidden="true" />
      <div ref={glowLayer2} className="pf-layer pf-layer--glow-2" aria-hidden="true" />

      {isOwner ? (
        <div className="pf-top">
          {!profile.is_public ? (
            <span className="pf-private pf-tipw pf-mono" tabIndex={0}>
              <Lock size={12} strokeWidth={2.4} aria-hidden="true" />
              {t("profile.private.badge")}
              <span className="pf-tip pf-tip--wrap" role="tooltip">
                {t("profile.private.tip")}
              </span>
            </span>
          ) : null}
          {owner && !partner ? <TourButton handle={profile.handle} /> : null}
          <div className="pf-seg pf-mono" role="group" aria-label={t("profile.view.label")}>
            <button type="button" aria-pressed={view === "you"} onClick={() => setView("you")}>
              {t("profile.view.you")}
            </button>
            <button type="button" aria-pressed={view === "public"} onClick={() => setView("public")} data-testid="view-public">
              {t("profile.view.public")}
            </button>
          </div>
        </div>
      ) : null}

      {partner ? (
        // The partner board sits in the same 1200px column as the member page.
        <div className="pf-main">
          <PartnerProfile profile={shown} />
        </div>
      ) : (
        <div className="pf-main">
          {profile.host ? <WithMonths handle={profile.handle}>{hero}</WithMonths> : hero(NO_MONTHS)}

          <Reveal motion={motion}>
            <AboutSection profile={shown} code={code("about")} owner={owner} />
          </Reveal>

          {has("journey") ? (
            <Reveal motion={motion}>
              {shown.host ? (
                <JourneySection profile={shown} code={code("journey")} owner={owner}>
                  <PodSection profile={shown} />
                </JourneySection>
              ) : (
                <JourneySection profile={roadAheadView(shown)} code={code("journey")} owner={owner} />
              )}
            </Reveal>
          ) : podOnPage ? (
            // A host not yet admitted has no road to walk, but its rack still shows its cards being checked.
            <Reveal motion={motion}>
              <PodSection profile={shown} />
            </Reveal>
          ) : null}

          {has("gpus") ? (
            <Reveal motion={motion}>
              <GpusSection profile={shown} code={code("gpus")} />
            </Reveal>
          ) : null}

          {has("badges") ? (
            <Reveal motion={motion}>
              <BadgeStrip profile={shown} code={code("badges")} />
            </Reveal>
          ) : null}

          {has("record") ? <RecordSection profile={shown} code={code("record")} /> : null}
          {has("protection") ? <ProtectionSection profile={shown} code={code("protection")} /> : null}
          {has("reviews") ? <ReviewsSection profile={shown} code={code("reviews")} /> : null}

          <Reveal motion={motion}>
            <Footer profile={shown} owner={owner} t={t} />
          </Reveal>
        </div>
      )}

      {sharing ? <ShareModal profile={profile} onClose={closeShare} /> : null}
      <UnlockOverlay profile={profile} owner={owner} onShare={openShare} />
      {/* The owner's first-visit tour; never for a visitor, in the visitor preview, or on a partner's page. */}
      {isOwner && !partner ? <ProfileTour handle={profile.handle} host={!!profile.host} enabled={owner} /> : null}
    </div>
  );
}

export { ProfilePage };
