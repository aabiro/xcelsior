"use client";

/**
 * The review form, shown only to a renter with an eligible ended job here
 * (`eligibility` from the API): one review per job.
 */
import { useState } from "react";
import { Star } from "lucide-react";
import { toast } from "sonner";
import { profileApi, type Review, type ReviewEligibility, type ReviewTag } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { fmtMonthDay, type UiLocale } from "../record/kit";
import { REVIEW_BODY_MAX } from "./limits";
import { REVIEW_TAGS } from "./praise";
import { errorText, useJobLength } from "./ReviewCard";

export function ReviewForm({
  handle,
  eligibility,
  onPosted,
}: {
  handle: string;
  eligibility: ReviewEligibility;
  onPosted: (review: Review) => void;
}) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const len = useJobLength();
  const [stars, setStars] = useState(0);
  const [tags, setTags] = useState<ReviewTag[]>([]);
  const [text, setText] = useState("");
  const [posting, setPosting] = useState(false);

  const post = async () => {
    if (!stars || posting) return;
    setPosting(true);
    try {
      const review = await profileApi.postReview(handle, {
        job_id: eligibility.job_id,
        stars,
        tags: REVIEW_TAGS.filter((x) => tags.includes(x)),
        body: text.trim(),
      });
      onPosted(review);
    } catch (e) {
      toast.error(errorText(e, t("profile.reviews.post_failed")));
    } finally {
      setPosting(false);
    }
  };

  const onStarKey = (e: React.KeyboardEvent, n: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      setStars(Math.min(5, n + 1));
    } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      setStars(Math.max(1, n - 1));
    }
  };

  return (
    <div className="pgx-rvform" data-testid="review-form">
      <div className="pgx-mono pgx-rvform-line">
        {t("profile.reviews.eligible", {
          len: len(eligibility.job_seconds),
          model: eligibility.gpu_model,
          date: fmtMonthDay(eligibility.ended_at, locale),
        })}
      </div>
      <div className="pgx-rvform-row">
        <div role="radiogroup" aria-label={t("profile.reviews.your_rating")} className="pgx-stars-pick">
          {[1, 2, 3, 4, 5].map((n) => {
            const on = stars >= n;
            return (
              <button
                key={n}
                type="button"
                role="radio"
                aria-checked={stars === n}
                aria-label={t("profile.reviews.stars_label", { n })}
                tabIndex={stars === n || (!stars && n === 1) ? 0 : -1}
                onClick={() => setStars(n)}
                onKeyDown={(e) => onStarKey(e, stars || n)}
              >
                <Star size={30} strokeWidth={1.6} aria-hidden="true" fill={on ? "currentColor" : "none"} className={on ? "is-on" : undefined} />
              </button>
            );
          })}
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {REVIEW_TAGS.map((tag) => {
            const on = tags.includes(tag);
            return (
              <button
                key={tag}
                type="button"
                aria-pressed={on}
                className="pgx-chip pgx-tag"
                data-tag={tag}
                onClick={() => setTags(on ? tags.filter((x) => x !== tag) : [...tags, tag])}
              >
                {t(`profile.reviews.tag_${tag}`)}
              </button>
            );
          })}
        </div>
      </div>
      <textarea
        className="pgx-textarea"
        rows={2}
        maxLength={REVIEW_BODY_MAX}
        aria-label={t("profile.reviews.your_review")}
        placeholder={t("profile.reviews.placeholder")}
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <div className="pgx-rvform-foot">
        <button type="button" className="pgx-btn pgx-btn-pri" style={{ minHeight: 40 }} onClick={post} disabled={!stars || posting}>
          {t("profile.reviews.post")}
        </button>
      </div>
    </div>
  );
}
