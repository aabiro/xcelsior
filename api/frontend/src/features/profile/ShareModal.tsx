"use client";

/**
 * Share profile. The sheet opens on the profile's crest under slowly turning
 * rays (the unlock moment's light, Unlock.dc.html), its name and tier; then
 * the link, the owner's README badge and its markdown, and the card that
 * shows wherever the link is posted. A copy button says so for two seconds
 * and never changes size.
 */
import { useEffect, useId, useRef, useState, type CSSProperties } from "react";
import { Check, Copy, Share2, X } from "lucide-react";
import { toast } from "sonner";
import { useLocale } from "@/lib/locale";
import { SITE_ASSETS } from "@/lib/brand-assets";
import type { PublicProfile } from "@/lib/profile-api";
import RankArt from "@/features/profile/RankArt";
import { RANKS, rgba } from "@/features/profile/badge-catalog";
import { badgeImageSrc, badgeMarkdown, profileUrl } from "@/features/profile/format";
import { tf, tierName, type Translate } from "@/features/profile/text";

export interface ShareModalProps {
  profile: Pick<PublicProfile, "handle" | "share" | "is_public"> &
    Partial<Pick<PublicProfile, "is_owner" | "display_name" | "tier" | "avatar_url">>;
  onClose: () => void;
}

/** The brand's light, for a profile with no tier yet. */
const BRAND = { g1: "#7ff0ff", g2: "#9b6dff", g3: "#38dbff" };

/** The og:image the page published, read once the sheet opens. */
function readShareImage(): string | null {
  try {
    const meta = document.querySelector<HTMLMetaElement>('meta[property="og:image"]');
    return meta?.content || null;
  } catch {
    return null;
  }
}

function canShareNatively(): boolean {
  try {
    return typeof navigator !== "undefined" && typeof navigator.share === "function";
  } catch {
    return false;
  }
}

function useCopy(t: Translate) {
  const [copied, setCopied] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);
  const copy = async (which: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(which);
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => setCopied(null), 2000);
    } catch {
      toast.error(t("profile.share.copy_failed"));
    }
  };
  return { copied, copy };
}

/** Copy, then "Copied" for two seconds: the button is as wide as its longer label, so it never jumps. */
export function CopyButton({ copied, label, onCopy, testId }: { copied: boolean; label: string; onCopy: () => void; testId?: string }) {
  const { t } = useLocale();
  const done = t("profile.share.copied");
  return (
    <button type="button" className={`pf-btn pf-btn--sec pf-copy${copied ? " is-copied" : ""}`} onClick={onCopy} data-testid={testId}>
      {copied ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
      <span className="pf-copy__l" data-a={label} data-b={done}>
        <span aria-live="polite">{copied ? done : label}</span>
      </span>
    </button>
  );
}

export default function ShareModal({ profile, onClose }: ShareModalProps) {
  const { t: rawT } = useLocale();
  const t = rawT as Translate;
  const titleId = useId();
  const sheet = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const [image] = useState(readShareImage);
  const [native] = useState(canShareNatively);
  const { copied, copy } = useCopy(t);
  const url = profile.share.url || profileUrl(profile.handle);
  const markdown = badgeMarkdown(profile);
  const name = profile.display_name || profile.handle;
  const tier = profile.tier ?? null;
  const light = tier ? RANKS[tier] : BRAND;
  const stage = {
    "--pf-s-ray": rgba(light.g2, 0.16),
    "--pf-s-ray2": rgba(light.g1, 0.1),
    "--pf-s-glow": rgba(light.g2, 0.42),
    "--pf-s-glow2": rgba(light.g3, 0.12),
    "--pf-s-ring": rgba(light.g1, 0.75),
  } as CSSProperties;
  // The latest onClose, so the focus handling below runs once per opening.
  const close = useRef(onClose);
  useEffect(() => {
    close.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close.current();
        return;
      }
      if (e.key !== "Tab" || !sheet.current) return;
      const items = sheet.current.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input, textarea, [tabindex]:not([tabindex="-1"])',
      );
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  const shareNatively = async () => {
    try {
      await navigator.share({ title: name, url });
    } catch {
      // Dismissed, or the device refused: the link is right above to copy.
    }
  };

  return (
    <div className="pf-scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={sheet} className="pf-sheet pf-sheet--share pf-fa" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <div className="pf-share-stage" style={stage} data-testid="share-stage">
          <span className="pf-share-stage__rays" aria-hidden="true" />
          <span className="pf-share-stage__glow" aria-hidden="true" />
          <span className="pf-share-stage__ring" aria-hidden="true" />
          <div className="pf-share-stage__emblem" aria-hidden="true">
            {tier ? (
              <RankArt tier={tier} emblem size={132} />
            ) : profile.avatar_url ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img className="pf-share-stage__avatar" src={profile.avatar_url} alt="" />
            ) : (
              // eslint-disable-next-line @next/next/no-img-element
              <img className="pf-share-stage__mark" src={SITE_ASSETS.iconWhite} alt="" />
            )}
          </div>
          <h2 id={titleId} className="pf-share-stage__kicker pf-mono">
            {t("profile.share.title")}
          </h2>
          <p className="pf-share-stage__name">{name}</p>
          <p className="pf-share-stage__sub pf-mono">
            {tier ? (
              <>
                <span className={`pf-clip pf-tier-text--${tier}`}>{tierName(t, tier)}</span>
                {" · "}
              </>
            ) : null}
            @{profile.handle}
          </p>
          <button
            ref={closeRef}
            type="button"
            className="pf-btn pf-btn--ghost pf-btn--icon pf-share-stage__close"
            aria-label={t("profile.share.close")}
            onClick={onClose}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        {!profile.is_public ? (
          <p className="pf-note pf-sheet__section" role="note">
            {t("profile.share.private")}
          </p>
        ) : null}

        <div className="pf-sheet__section">
          <label htmlFor={`${titleId}-link`} className="pf-label pf-mono">
            {t("profile.share.link")}
          </label>
          <div className="pf-copyrow">
            <input
              id={`${titleId}-link`}
              className="pf-input pf-input--mono"
              readOnly
              value={url}
              onFocus={(e) => e.currentTarget.select()}
            />
            <CopyButton copied={copied === "link"} label={t("profile.share.copy")} onCopy={() => copy("link", url)} testId="copy-link" />
            {native ? (
              <button
                type="button"
                className="pf-btn pf-btn--sec pf-btn--icon"
                aria-label={t("profile.share.native")}
                onClick={() => void shareNatively()}
                data-testid="share-native"
              >
                <Share2 size={16} aria-hidden="true" />
              </button>
            ) : null}
          </div>
        </div>

        {profile.is_owner ? (
          <div className="pf-sheet__section" data-testid="share-badge">
            <div className="pf-label pf-mono">{t("profile.share.badge")}</div>
            <p className="pf-note">{t("profile.share.badge_tip")}</p>
            {profile.is_public ? (
              <a className="pf-badge-preview" href={url} target="_blank" rel="noopener noreferrer">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={badgeImageSrc(profile)} alt={tf(t, "profile.share.badge_alt", { handle: profile.handle })} />
              </a>
            ) : null}
            <div className="pf-copyrow pf-copyrow--snippet">
              <code className="pf-snippet" data-testid="badge-markdown">
                {markdown}
              </code>
              <CopyButton
                copied={copied === "markdown"}
                label={t("profile.share.copy_markdown")}
                onCopy={() => copy("markdown", markdown)}
                testId="copy-markdown"
              />
            </div>
          </div>
        ) : null}

        {profile.is_public && image ? (
          <div className="pf-sheet__section">
            <div className="pf-label pf-mono">{t("profile.share.card")}</div>
            <p className="pf-note">{t("profile.share.card_tip")}</p>
            <div className="pf-share-preview">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={image} width={1200} height={630} alt={tf(t, "profile.share.card_alt", { handle: profile.handle })} />
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}

export { ShareModal };
