"use client";

/**
 * Share profile: the link, the README badge and its markdown, and the card
 * that shows wherever the link is posted. Copying says so for two seconds.
 */
import { useEffect, useId, useRef, useState } from "react";
import { Check, Copy, X } from "lucide-react";
import { toast } from "sonner";
import { useLocale } from "@/lib/locale";
import type { PublicProfile } from "@/lib/profile-api";
import { badgeMarkdown, profilePath, profileUrl } from "@/features/profile/format";
import { tf, type Translate } from "@/features/profile/text";

export interface ShareModalProps {
  profile: Pick<PublicProfile, "handle" | "share" | "is_public">;
  onClose: () => void;
}

/** The og:image the page published, read once the sheet opens. */
function readShareImage(): string | null {
  try {
    const meta = document.querySelector<HTMLMetaElement>('meta[property="og:image"]');
    return meta?.content || null;
  } catch {
    return null;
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

export function CopyButton({ copied, label, onCopy, testId }: { copied: boolean; label: string; onCopy: () => void; testId?: string }) {
  const { t } = useLocale();
  return (
    <button type="button" className="pf-btn pf-btn--sec" onClick={onCopy} data-testid={testId}>
      {copied ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
      <span aria-live="polite">{copied ? t("profile.share.copied") : label}</span>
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
  const { copied, copy } = useCopy(t);
  const url = profile.share.url || profileUrl(profile.handle);
  const markdown = badgeMarkdown(profile);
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

  return (
    <div className="pf-scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={sheet} className="pf-sheet pf-fa" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <div className="pf-sheet__head">
          <h2 id={titleId} className="pf-sheet__title">
            {t("profile.share.title")}
          </h2>
          <button
            ref={closeRef}
            type="button"
            className="pf-btn pf-btn--ghost pf-btn--icon"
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
          </div>
        </div>

        <div className="pf-sheet__section">
          <div className="pf-label pf-mono">{t("profile.share.badge")}</div>
          {profile.is_public ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              className="pf-badge-preview"
              src={`${profilePath(profile.handle)}/badge.svg`}
              alt={tf(t, "profile.share.badge_alt", { handle: profile.handle })}
            />
          ) : null}
          <code className="pf-snippet" data-testid="badge-markdown" style={{ marginTop: 12 }}>
            {markdown}
          </code>
          <div style={{ marginTop: 12 }}>
            <CopyButton
              copied={copied === "markdown"}
              label={t("profile.share.copy_markdown")}
              onCopy={() => copy("markdown", markdown)}
              testId="copy-markdown"
            />
          </div>
        </div>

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
