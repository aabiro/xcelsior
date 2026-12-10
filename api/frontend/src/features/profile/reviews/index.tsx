"use client";

/**
 * 06 Reviews: how many reviews, praise counted by tag, the regulars, what ran
 * here by job length, and the list with host replies. There is no aggregate
 * score anywhere: praise is counted, never averaged (owner ruling 2026-12-09).
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { profileApi, type PublicProfile, type Regulars, type Review, type ReviewsPage } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { fmtNumber, grad, neighbourGradients, rgba, useReducedMotion, useSeen, type UiLocale } from "../record/kit";
import { useProfileRecord } from "../record/useProfileRecord";
import { Avatar } from "./Avatar";
import { PRAISE, REVIEW_TAGS } from "./praise";
import { RegularsModal } from "./RegularsModal";
import { ReviewCard, Stars, errorText } from "./ReviewCard";
import { ReviewForm } from "./ReviewForm";
import "../record/pgx.css";
import "./reviews.css";

export { PRAISE, REVIEW_TAGS } from "./praise";
export { Avatar } from "./Avatar";

const PILE = 6;
const RAN = [
  ["under_1h", "profile.reviews.ran_under_1h"],
  ["h1_to_8", "profile.reviews.ran_1_to_8"],
  ["h8_to_24", "profile.reviews.ran_8_to_24"],
  ["multi_day", "profile.reviews.ran_multi_day"],
] as const;

function WhatRanHere({ handle }: { handle: string }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const { record } = useProfileRecord(handle);
  const box = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const { armed, seen } = useSeen(box);
  const lengths = record?.job_lengths;
  const total = lengths ? RAN.reduce((s, [k]) => s + lengths[k], 0) : 0;
  return (
    <div ref={box} style={{ display: "flex", flexDirection: "column", gap: 13 }} hidden={!lengths || total === 0}>
      <span className="pgx-mono pgx-rv-kicker">{t("profile.reviews.ran_head")}</span>
      <div className={`pgx-ran${armed && !reduce ? " is-armed" : ""}${seen || reduce ? " is-seen" : ""}`}>
        {lengths
          ? RAN.map(([k, label]) => (
              <div key={k} className="pgx-ran-row" data-bucket={k}>
                <span className="pgx-mono pgx-ran-k">{t(label)}</span>
                <span className="pgx-ran-bar">
                  <span style={{ width: `${total ? Math.round((lengths[k] / total) * 100) : 0}%` }} />
                </span>
                <span className="pgx-ran-v">×{fmtNumber(lengths[k], locale)}</span>
              </div>
            ))
          : null}
      </div>
      <span className="pgx-mono pgx-ran-foot">{t("profile.reviews.ran_foot")}</span>
    </div>
  );
}

export function ReviewsSection({ profile, code = "06" }: { profile: PublicProfile; code?: string }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const handle = profile.handle;
  const [model, setModel] = useState("");
  const key = `${handle}|${model}`;
  const [page, setPage] = useState<ReviewsPage | null>(null);
  const [items, setItems] = useState<Review[]>([]);
  const [loadedKey, setLoadedKey] = useState("");
  const [failedKey, setFailedKey] = useState("");
  const [loadingMore, setLoadingMore] = useState(false);
  const [posted, setPosted] = useState(false);
  const [newId, setNewId] = useState<number | null>(null);
  const [regs, setRegs] = useState<Regulars | null>(null);
  const [regsOpen, setRegsOpen] = useState(false);
  const closeRegs = useCallback(() => setRegsOpen(false), []);

  useEffect(() => {
    let live = true;
    profileApi.reviews(handle, model ? { model } : {}).then(
      (p) => {
        if (!live) return;
        setPage(p);
        setItems(p.items);
        setLoadedKey(`${handle}|${model}`);
      },
      () => live && setFailedKey(`${handle}|${model}`),
    );
    return () => {
      live = false;
    };
  }, [handle, model]);

  useEffect(() => {
    let live = true;
    profileApi.regulars(handle).then(
      (r) => live && setRegs(r),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [handle]);

  const loading = loadedKey !== key && failedKey !== key;
  const count = page?.count ?? 0;
  const isOwner = profile.is_owner;

  const loadMore = async () => {
    if (!page?.next_cursor || loadingMore) return;
    setLoadingMore(true);
    try {
      const next = await profileApi.reviews(handle, { model: model || undefined, cursor: page.next_cursor });
      setItems((prev) => [...prev, ...next.items.filter((r) => !prev.some((x) => x.id === r.id))]);
      setPage((p) => (p ? { ...p, next_cursor: next.next_cursor } : next));
    } catch (e) {
      toast.error(errorText(e, t("profile.reviews.load_failed")));
    } finally {
      setLoadingMore(false);
    }
  };

  const onPosted = (review: Review) => {
    setPosted(true);
    setNewId(review.id);
    setPage((p) =>
      p
        ? {
            ...p,
            count: p.count + 1,
            praise: REVIEW_TAGS.reduce((acc, tag) => ({ ...acc, [tag]: p.praise[tag] + (review.tags.includes(tag) ? 1 : 0) }), p.praise),
            models: p.models.includes(review.gpu_model) ? p.models : [...p.models, review.gpu_model],
            eligibility: null,
          }
        : p,
    );
    if (model) setModel("");
    else setItems((prev) => [review, ...prev.filter((r) => r.id !== review.id)]);
  };

  const onReplied = (updated: Review) => setItems((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));

  const canWrite = !isOwner && !posted && !!page?.eligibility;
  const repeatPct = page && page.renters > 0 ? Math.round((page.repeat_renters / page.renters) * 100) : null;
  const regsLine = regs ? t("profile.reviews.regulars_line", { n: regs.returning, total: regs.renters }) : "";
  const pile = regs ? regs.people.slice(0, PILE) : [];
  const pileMore = regs ? regs.returning - pile.length : 0;
  const pileColours = neighbourGradients(pile.map((p) => p.handle));

  return (
    <section id="reviews" className="pgx pgx-reviews" aria-labelledby="pgx-reviews-label" data-tour="reviews">
      <div id="pgx-reviews-label" className="pgx-mono pgx-sl">
        <b>[ {code} ]</b>
        <i />
        {t("profile.reviews.label")}
      </div>
      <div className="pgx-rv-grid">
        <div className="pgx-rv-left">
          <div className="pgx-rv-head">
            {count > 0 ? (
              <span className="pgx-clip pgx-rv-count" data-testid="review-count">
                {fmtNumber(count, locale)}
              </span>
            ) : null}
            <span style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {count > 0 ? (
                <span className="pgx-mono pgx-rv-k">{t("profile.reviews.count_label")}</span>
              ) : (
                <span className="pgx-clip pgx-rv-none" data-testid="reviews-none">
                  {t("profile.reviews.none_yet")}
                </span>
              )}
              <span className="pgx-mono pgx-rv-sub">
                {count > 0
                  ? repeatPct != null
                    ? t("profile.reviews.repeat", { pct: repeatPct })
                    : ""
                  : t("profile.reviews.none_sub")}
              </span>
            </span>
          </div>

          {page ? (
            // Before the first review the four praise tags still show, at ×0: what a renter can call out.
            <div className={`pgx-praise${count > 0 ? "" : " is-zero"}`} data-testid="praise">
              {REVIEW_TAGS.map((tag) => {
                const p = PRAISE[tag];
                const Icon = p.icon;
                return (
                  <span key={tag} className="pgx-praise-item pgx-lift" data-tag={tag}>
                    <span
                      className="pgx-praise-icon"
                      style={{ background: grad(p.c[0], p.c[1]), boxShadow: `0 8px 20px ${rgba(p.c[1], 0.4)}, inset 0 1px 0 rgba(255,255,255,0.35)` }}
                    >
                      <Icon size={17} strokeWidth={2.2} aria-hidden="true" />
                    </span>
                    <span style={{ display: "flex", flexDirection: "column" }}>
                      <span className="pgx-praise-t">{t(`profile.reviews.praise_${tag}`)}</span>
                      <span className="pgx-mono pgx-praise-n">×{fmtNumber(page.praise[tag] ?? 0, locale)}</span>
                    </span>
                  </span>
                );
              })}
            </div>
          ) : null}

          {regs && regs.returning > 0 ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 13 }}>
              <span className="pgx-mono pgx-rv-kicker">
                {t("profile.reviews.regulars_head")} · {regsLine}
              </span>
              <button type="button" className="pgx-pile" onClick={() => setRegsOpen(true)} aria-label={t("profile.reviews.regulars_open")}>
                {pile.map((p, i) => (
                  <Avatar
                    key={p.handle}
                    name={p.display_name || p.handle}
                    seed={p.handle}
                    src={p.avatar_url}
                    style={{ marginLeft: i ? -12 : 0, background: pileColours[i] }}
                  />
                ))}
                {pileMore > 0 ? (
                  <span className="pgx-avatar pgx-pile-more" style={{ marginLeft: pile.length ? -12 : 0 }} aria-hidden="true">
                    +{fmtNumber(pileMore, locale)}
                  </span>
                ) : null}
              </button>
              <p className="pgx-rv-note">{t("profile.reviews.regulars_note")}</p>
            </div>
          ) : null}

          <WhatRanHere handle={handle} />
        </div>

        <div className="pgx-rv-right">
          {canWrite && page?.eligibility ? <ReviewForm handle={handle} eligibility={page.eligibility} onPosted={onPosted} /> : null}
          {posted && !isOwner ? (
            <div className="pgx-mono pgx-posted" role="status">
              {t("profile.reviews.posted")}
            </div>
          ) : null}

          {page && page.models.length > 1 ? (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }} role="group" aria-label={t("profile.reviews.filter")}>
              {["", ...page.models].map((m) => (
                <button key={m || "all"} type="button" className="pgx-chip is-filter" aria-pressed={model === m} onClick={() => setModel(m)}>
                  {m || t("profile.reviews.all")}
                </button>
              ))}
            </div>
          ) : null}

          {failedKey === key ? (
            <p className="pgx-empty" role="status">
              {t("profile.reviews.load_failed")}
            </p>
          ) : null}

          {items.map((r) => (
            <ReviewCard
              key={r.id}
              review={r}
              hostName={profile.display_name}
              isOwner={isOwner}
              isNew={r.id === newId}
              onReplied={onReplied}
            />
          ))}

          {!loading && failedKey !== key && items.length === 0 && !canWrite ? (
            // The first review's place: the card a review will be, its stars and tags still empty.
            <div className="pgx-review pgx-review-ghost" role="status" data-testid="reviews-empty">
              <div className="pgx-review-head" aria-hidden="true">
                <span className="pgx-avatar pgx-ghost-avatar" />
                <span className="pgx-review-who">
                  <span className="pgx-ghost-bar" />
                  <span className="pgx-ghost-bar is-short" />
                </span>
                <Stars n={0} label="" />
              </div>
              <p className="pgx-review-body pgx-ghost-text">
                {isOwner ? t("profile.reviews.empty_owner") : t("profile.reviews.empty_visitor")}
              </p>
              <div className="pgx-review-tags" aria-hidden="true">
                {REVIEW_TAGS.map((tag) => (
                  <span key={tag} className="pgx-mono pgx-pill pgx-tag" data-tag={tag}>
                    {t(`profile.reviews.tag_${tag}`)}
                  </span>
                ))}
              </div>
            </div>
          ) : null}

          {page?.next_cursor && loadedKey === key ? (
            <button type="button" className="pgx-btn pgx-btn-sec pgx-more" onClick={loadMore} disabled={loadingMore}>
              {t("profile.reviews.load_more")}
            </button>
          ) : null}
        </div>
      </div>

      {regsOpen && regs ? <RegularsModal regulars={regs} line={regsLine} onClose={closeRegs} /> : null}
    </section>
  );
}

export default ReviewsSection;
