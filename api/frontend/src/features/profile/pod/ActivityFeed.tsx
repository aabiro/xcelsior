"use client";

/**
 * The Activity tab: what every card did, newest first, or one card's history
 * when one is selected. Rentals are a time and a length; nothing names a job,
 * an image or a renter. The owner also sees their own rack moves.
 */
import { useEffect, useState } from "react";
import { profileApi, type ActivityItem, type Pod } from "@/lib/profile-api";
import { tf, type Translate } from "../text";
import { activityText, activityTone, activityWhen } from "./copy";
import { POLL_MS } from "./store";

const SHOWN = 8;

export interface ActivityFeedProps {
  pod: Pod;
  handle: string;
  t: Translate;
  locale: string;
  now: number | null;
  isOwner: boolean;
  sel: string | null;
  /** Bumped after the viewer's own change, to read the feed again. */
  tick: number;
  onShowAll: () => void;
}

export default function ActivityFeed({ pod, handle, t, locale, now, isOwner, sel, tick, onShowAll }: ActivityFeedProps) {
  const key = `${handle}|${sel ?? ""}`;
  const [feed, setFeed] = useState<{ key: string; items: ActivityItem[] | null; failed: boolean }>({
    key: "",
    items: null,
    failed: false,
  });
  const [all, setAll] = useState(false);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    let live = true;
    const load = () =>
      profileApi.activity(handle, sel ?? undefined).then(
        (r) => live && setFeed({ key, items: r.items, failed: false }),
        () => live && setFeed((f) => (f.key === key && f.items ? f : { key, items: null, failed: true })),
      );
    load();
    const id = setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, POLL_MS);
    return () => {
      live = false;
      clearInterval(id);
    };
  }, [handle, sel, key, tick, retry]);

  const items = feed.key === key ? feed.items : null;
  const failed = feed.key === key && feed.failed;
  const selected = sel ? pod.gpus[sel] : undefined;
  const shown = items ? (all ? items : items.slice(0, SHOWN)) : [];

  const where = (item: ActivityItem): string => {
    if (!item.gpu_device_id) return isOwner ? t("profile.pod.your_pod") : tf(t, "profile.pod.their_pod", { handle });
    const gpu = pod.gpus[item.gpu_device_id];
    if (!gpu) return t("profile.pod.a_gpu");
    const bay = pod.bays.indexOf(item.gpu_device_id);
    return `${gpu.model} · ${bay >= 0 ? tf(t, "profile.pod.bay", { n: bay + 1 }) : t("profile.pod.tray_slot")}`;
  };

  return (
    <div className="pf-act pf-fa" data-testid="activity">
      <div className="pf-act__top">
        <h3 className="pf-act__title">{selected ? selected.model : t("profile.pod.activity_title")}</h3>
        {sel ? (
          <button type="button" className="pf-chipbtn pf-mono" onClick={onShowAll}>
            {t("profile.pod.show_all")}
          </button>
        ) : null}
      </div>
      {failed ? (
        <p className="pf-act__empty" role="alert">
          {t("profile.pod.activity_failed")}{" "}
          <button type="button" className="pf-link-btn" onClick={() => setRetry((n) => n + 1)}>
            {t("profile.pod.retry")}
          </button>
        </p>
      ) : items === null ? (
        <p className="pf-act__empty pf-mono" aria-busy="true">
          {t("profile.pod.loading")}
        </p>
      ) : items.length === 0 ? (
        <p className="pf-act__empty pf-mono">{t("profile.pod.activity_empty")}</p>
      ) : (
        <ol className="pf-act__list">
          {shown.map((item) => (
            <li key={item.id} className={`pf-act__item pf-st--${activityTone(item.kind)}`}>
              <span className="pf-led" aria-hidden="true" />
              <span className="pf-act__body">
                <span className="pf-act__text">{activityText(t, item, { isOwner, locale })}</span>
                <span className="pf-act__where pf-mono">{where(item)}</span>
              </span>
              <time className="pf-act__when pf-mono" dateTime={item.at}>
                {activityWhen(t, item.at, now)}
              </time>
            </li>
          ))}
        </ol>
      )}
      {items && items.length > SHOWN && !all ? (
        <button type="button" className="pf-chipbtn pf-mono" onClick={() => setAll(true)}>
          {t("profile.pod.show_more")}
        </button>
      ) : null}
      <div className="pf-act__foot pf-mono">{t(isOwner ? "profile.pod.activity_foot_owner" : "profile.pod.activity_foot")}</div>
    </div>
  );
}
