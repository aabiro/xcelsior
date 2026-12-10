"use client";

/**
 * Everyone who rented here. People with a public profile are named and link
 * to it, most runs first; the rest are only counted.
 */
import { useEffect, useId, useRef } from "react";
import { createPortal } from "react-dom";
import Link from "next/link";
import type { Regulars } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { useTheme } from "@/lib/theme";
import { fmtMonthYear, type UiLocale } from "../record/kit";
import { Avatar } from "./Avatar";

export function RegularsModal({
  regulars,
  line,
  onClose,
}: {
  regulars: Regulars;
  line: string;
  onClose: () => void;
}) {
  const { t, displayLocale } = useLocale();
  const { theme } = useTheme();
  const locale = displayLocale as UiLocale;
  const titleId = useId();
  const panel = useRef<HTMLDivElement>(null);
  const closeBtn = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    closeBtn.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key !== "Tab" || !panel.current) return;
      const items = Array.from(panel.current.querySelectorAll<HTMLElement>("a[href], button:not([disabled])"));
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
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
      if (previous?.isConnected) previous.focus();
    };
  }, [onClose]);

  return createPortal(
    <div className="pgx" data-theme={theme}>
      <div className="pgx-modal-overlay" onClick={onClose}>
        <div
          ref={panel}
          className="pgx-modal"
          role="dialog"
          aria-modal="true"
          aria-labelledby={titleId}
          tabIndex={-1}
          onClick={(e) => e.stopPropagation()}
        >
          <div className="pgx-modal-head">
            <span style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <h3 id={titleId} className="pgx-modal-title">
                {t("profile.reviews.renters_head")}
              </h3>
              <span className="pgx-mono pgx-rv-sub">{line}</span>
            </span>
            <button ref={closeBtn} type="button" onClick={onClose} className="pgx-chip">
              {t("profile.reviews.close")}
            </button>
          </div>
          {regulars.people.length ? (
            <div className="pgx-regs-grid">
              {regulars.people.map((p) => (
                <Link key={p.handle} href={`/@${p.handle}`} className="pgx-reg">
                  <Avatar name={p.display_name || p.handle} seed={p.handle} src={p.avatar_url} />
                  <span className="pgx-reg-name">@{p.handle}</span>
                  <span className="pgx-mono pgx-reg-meta">
                    {t(p.runs === 1 ? "profile.reviews.regular_meta_one" : "profile.reviews.regular_meta", {
                      runs: p.runs,
                      since: fmtMonthYear(p.since, locale),
                    })}
                  </span>
                </Link>
              ))}
            </div>
          ) : null}
          {regulars.others > 0 ? (
            <div className="pgx-mono pgx-modal-foot" data-testid="renters-others">
              {regulars.people.length
                ? t("profile.reviews.renters_more", { n: regulars.others })
                : t("profile.reviews.renters_unnamed", { n: regulars.others })}
            </div>
          ) : null}
        </div>
      </div>
    </div>,
    document.body,
  );
}
