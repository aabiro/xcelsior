"use client";

import { useState } from "react";
import Link from "next/link";
import { Pencil, Reply, Star } from "lucide-react";
import { toast } from "sonner";
import { profileApi, type Review } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { fmtMonthDay, jobLength, type UiLocale } from "../record/kit";
import { Avatar } from "./Avatar";
import { REPLY_MAX } from "./limits";

export function errorText(e: unknown, fallback: string): string {
  return e instanceof Error && e.message ? e.message : fallback;
}

/** "26 h" / "45 min", for the meta line and the eligibility line. */
export function useJobLength() {
  const { t } = useLocale();
  return (seconds: number) => {
    const { unit, n } = jobLength(seconds);
    return unit === "h" ? t("profile.reviews.len_h", { n }) : t("profile.reviews.len_min", { n });
  };
}

export function Stars({ n, size = 14, label }: { n: number; size?: number; label: string }) {
  return (
    <span className="pgx-review-stars" role="img" aria-label={label}>
      {[0, 1, 2, 3, 4].map((i) => (
        <Star
          key={i}
          size={size}
          strokeWidth={1.8}
          aria-hidden="true"
          fill={i < n ? "currentColor" : "none"}
          style={{ opacity: i < n ? 1 : 0.35 }}
        />
      ))}
    </span>
  );
}

export function ReviewCard({
  review,
  hostName,
  isOwner,
  isNew,
  onReplied,
}: {
  review: Review;
  hostName: string;
  isOwner: boolean;
  isNew?: boolean;
  onReplied: (review: Review) => void;
}) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const len = useJobLength();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const a = review.author;
  const name = a.handle ? `@${a.handle}` : a.display_name;

  const startEdit = () => {
    setDraft(review.reply ?? "");
    setEditing(true);
  };
  const save = async () => {
    setSaving(true);
    try {
      const updated = await profileApi.replyToReview(review.id, draft.trim());
      onReplied(updated);
      setEditing(false);
    } catch (e) {
      toast.error(errorText(e, t("profile.reviews.reply_failed")));
    } finally {
      setSaving(false);
    }
  };

  return (
    <article className={`pgx-review${isNew ? " is-new" : ""}`} data-review={review.id}>
      <div className="pgx-review-head">
        <Avatar name={a.display_name || a.handle || "?"} seed={a.handle ?? a.display_name} src={a.avatar_url} />
        <span className="pgx-review-who">
          {a.handle ? (
            <Link href={`/@${a.handle}`} className="pgx-review-name">
              {name}
            </Link>
          ) : (
            <span className="pgx-review-name">{name}</span>
          )}
          <span className="pgx-mono pgx-review-meta">
            {[review.gpu_model, t("profile.reviews.job_len", { len: len(review.job_seconds) }), fmtMonthDay(review.created_at, locale)]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </span>
        <Stars n={review.stars} label={t("profile.reviews.stars_label", { n: review.stars })} />
      </div>
      {review.body ? <p className="pgx-review-body">{review.body}</p> : null}
      {review.tags.length ? (
        <div className="pgx-review-tags">
          {review.tags.map((tag) => (
            <span key={tag} className="pgx-mono pgx-pill pgx-tag" data-tag={tag}>
              {t(`profile.reviews.tag_${tag}`)}
            </span>
          ))}
        </div>
      ) : null}

      {review.reply && !editing ? (
        <div className="pgx-reply">
          <div className="pgx-mono pgx-reply-k">{t("profile.reviews.replied", { name: hostName })}</div>
          <div className="pgx-reply-t">{review.reply}</div>
        </div>
      ) : null}

      {isOwner && editing ? (
        <div className="pgx-reply">
          <label className="pgx-mono pgx-reply-k" htmlFor={`reply-${review.id}`}>
            {review.reply ? t("profile.reviews.edit_reply") : t("profile.reviews.your_reply")}
          </label>
          <textarea
            id={`reply-${review.id}`}
            className="pgx-textarea"
            rows={2}
            maxLength={REPLY_MAX}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={t("profile.reviews.reply_placeholder")}
            style={{ marginTop: 8 }}
          />
          <div className="pgx-rvform-foot">
            <button type="button" className="pgx-linkbtn" onClick={() => setEditing(false)} disabled={saving}>
              {t("profile.reviews.cancel")}
            </button>
            <button
              type="button"
              className="pgx-btn pgx-btn-pri"
              style={{ minHeight: 36 }}
              onClick={save}
              disabled={saving || (!draft.trim() && !review.reply)}
            >
              {draft.trim() || !review.reply ? t("profile.reviews.save_reply") : t("profile.reviews.remove_reply")}
            </button>
          </div>
        </div>
      ) : null}

      {isOwner && !editing ? (
        <div className="pgx-reply-act">
          <button type="button" className="pgx-linkbtn" onClick={startEdit}>
            {review.reply ? <Pencil size={12} aria-hidden="true" /> : <Reply size={12} aria-hidden="true" />}
            {review.reply ? t("profile.reviews.edit_reply") : t("profile.reviews.reply")}
          </button>
        </div>
      ) : null}
    </article>
  );
}
