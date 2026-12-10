"use client";

/**
 * 04 Record: a calendar of hours served, 35 weeks by 7 days, revealed column
 * by column the first time it is on screen. A paused day is drawn frozen,
 * never as a missed one.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import type { PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { calendarCells, monthColumns, pauseSummary, WEEKS, type CalendarCell } from "./calendar";
import { fmtMonthDay, fmtMonthShort, fmtNumber, intlLocale, useReducedMotion, useSeen, type UiLocale } from "./kit";
import { useProfileRecord } from "./useProfileRecord";
import "./pgx.css";

export { SignatureArt, RecordSignature, signaturePaths, weeklyHours } from "./SignatureArt";
export { useProfileRecord } from "./useProfileRecord";

function monthLong(month: string, locale: UiLocale): string {
  const d = new Date(`${month}-01T00:00:00Z`);
  return d.toLocaleDateString(intlLocale(locale), { month: "long", timeZone: "UTC" });
}

export function RecordSection({ profile, code = "04" }: { profile: PublicProfile; code?: string }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const { record, failed } = useProfileRecord(profile.handle);
  const cells = useMemo(() => calendarCells(record?.days ?? []), [record]);
  const labels = useMemo(() => {
    const cols = monthColumns(cells);
    // a label that would collide with the next one (a month starting at the window's edge) is dropped
    return cols.filter((c, i) => i === cols.length - 1 || cols[i + 1].week - c.week >= 3);
  }, [cells]);
  const pause = useMemo(() => pauseSummary(cells), [cells]);
  const served = useMemo(() => cells.reduce((s, c) => s + c.hours, 0), [cells]);

  const root = useRef<HTMLElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const { armed, seen } = useSeen(root);
  const [tip, setTip] = useState<{ i: number; x: number; y: number } | null>(null);

  // on a narrow screen the calendar scrolls sideways: start at today, not eight months ago
  useEffect(() => {
    const el = scroller.current;
    if (el && record) el.scrollLeft = el.scrollWidth;
  }, [record]);

  const tipText = (c: CalendarCell) => {
    const date = fmtMonthDay(c.day ? `${c.day}T00:00:00Z` : null, locale);
    if (c.paused) return t("profile.record.tip_paused", { date });
    if (c.hours > 0) return t("profile.record.tip_hours", { hours: fmtNumber(c.hours, locale, c.hours < 10 && c.hours % 1 ? 1 : 0), date });
    return t("profile.record.tip_none", { date });
  };

  const onOver = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-i]");
    if (!el) return;
    const i = Number(el.dataset.i);
    if (!cells[i]?.day) {
      setTip(null);
      return;
    }
    setTip({ i, x: el.offsetLeft + el.offsetWidth / 2, y: el.offsetTop });
  };

  const caption = pause.days
    ? pause.month
      ? t("profile.record.paused_in", { days: pause.days, month: monthLong(pause.month, locale) })
      : t("profile.record.paused_days", { days: pause.days })
    : served > 0
      ? t("profile.record.served", { hours: fmtNumber(Math.round(served), locale), weeks: WEEKS })
      : t("profile.record.empty");

  const summary = t("profile.record.aria", {
    hours: fmtNumber(Math.round(served), locale),
    weeks: WEEKS,
    paused: pause.days,
  });

  const cls = ["pgx", "pgx-rec", armed && !reduce ? "is-armed" : "", seen || reduce ? "is-seen" : ""]
    .filter(Boolean)
    .join(" ");

  return (
    <section ref={root} id="record" className={cls} aria-labelledby="pgx-record-label" data-tour="record">
      <div id="pgx-record-label" className="pgx-mono pgx-sl">
        <b>[ {code} ]</b>
        <i />
        {t("profile.record.label")}
      </div>
      {failed ? (
        <p className="pgx-mono pgx-rec-cap" role="status">
          {t("profile.record.failed")}
        </p>
      ) : (
        <>
          <div ref={scroller} className="pgx-rec-scroll">
            <div className="pgx-rec-inner" onMouseLeave={() => setTip(null)}>
              <div className="pgx-mono pgx-rec-months" aria-hidden="true">
                {labels.map((l) => (
                  <span key={l.month} style={{ gridColumn: `${l.week + 1} / span 4`, gridRow: 1 }}>
                    {fmtMonthShort(l.month, locale)}
                  </span>
                ))}
              </div>
              <div
                className="pgx-rec-grid"
                role="img"
                aria-label={summary}
                aria-busy={!record}
                onMouseOver={onOver}
                data-testid="record-calendar"
              >
                {cells.map((c, i) => (
                  <span
                    key={i}
                    data-i={i}
                    data-l={c.level}
                    data-day={c.day ?? undefined}
                    className={`pgx-cell${c.paused ? " is-paused" : ""}${c.day ? "" : " is-pad"}`}
                    style={{ ["--d" as string]: `${c.week * 16}ms` }}
                  />
                ))}
              </div>
              {tip && cells[tip.i] ? (
                <span className="pgx-rec-tip" style={{ left: tip.x, top: tip.y }} role="tooltip">
                  {tipText(cells[tip.i])}
                </span>
              ) : null}
            </div>
          </div>
          <div className="pgx-mono pgx-rec-cap">{record ? caption : " "}</div>
        </>
      )}
    </section>
  );
}

export default RecordSection;
