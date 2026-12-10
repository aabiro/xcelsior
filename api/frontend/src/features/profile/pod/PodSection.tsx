"use client";

/**
 * The pod rack: a host's separate GPUs shown as one rack, live from the
 * worker. The owner arranges it (drag a card between bays or back to the
 * tray, or use the keyboard: + on an empty bay, Move up, Move down, Take out)
 * and pauses or offers a card. A visitor picks a free card and launches that
 * exact card, or asks to hear when a busy one is free. Two tabs: the pod, and
 * the activity of every card.
 *
 * The hero's "Launch a GPU" and the partner board send `xcelsior:profile-launch`;
 * the rack scrolls into view and opens the launch panel on the card asked for,
 * or on the first free one, or says none is free.
 */
import { useCallback, useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import Link from "next/link";
import { ArrowRight, Plus, Sparkles } from "lucide-react";
import { toast } from "sonner";
import { profileApi, type Pod, type PodGpu, type PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { profilePath } from "../format";
import { useNow, useReducedMotion } from "../motion";
import { agoText, tf, type Translate } from "../text";
import { PROFILE_LAUNCH_EVENT, type ProfileLaunchDetail } from "../partner/launch";
import { PARTNER_LINK } from "../protection";
import ActivityFeed from "./ActivityFeed";
import LaunchPanel from "./LaunchPanel";
import Rack from "./Rack";
import SelectedCard from "./SelectedCard";
import { useRackDrag, type DragFrom, type DropTarget } from "./drag";
import {
  POD_LEVELS,
  firstEmptyBay,
  launchAim,
  legendCounts,
  levelGained,
  moveGpu,
  nextLevel,
  placeGpu,
  sameLayout,
  unrackGpu,
  type Layout,
  type OwnerAction,
  type PodLevel,
} from "./rack";
import { useLivePod } from "./store";
import "./pod.css";

type Tab = "pod" | "activity";

export default function PodSection({ profile }: { profile: PublicProfile }) {
  if (!profile.host) return null;
  return <PodView profile={profile} />;
}

export { PodSection };

function levelName(t: Translate, level: PodLevel): string {
  return level === POD_LEVELS[0] ? t("profile.pod.level_name_1") : tf(t, "profile.pod.level_name", { n: level });
}

function PodView({ profile }: { profile: PublicProfile }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale;
  const handle = profile.handle;
  const isOwner = profile.is_owner;
  const signedIn = profile.viewer.signed_in;
  const loginHref = `/login?redirect=${encodeURIComponent(profilePath(handle))}`;
  const { pod, failed, write, reload } = useLivePod(handle);
  const now = useNow();
  const reduced = useReducedMotion();
  const uid = `pfpod${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const rootRef = useRef<HTMLElement>(null);
  const podRef = useRef<Pod | null>(pod);
  const seq = useRef(0);

  const [selRaw, setSel] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("pod");
  const [menuBay, setMenuBay] = useState(-1);
  const [launchFor, setLaunchFor] = useState<string | null>(null);
  const [launchRunning, setLaunchRunning] = useState(false);
  const [levelToast, setLevelToast] = useState<{ level: PodLevel; at: number } | null>(null);
  const [noneFree, setNoneFree] = useState(false);
  const [pending, setPending] = useState<Record<string, true>>({});
  const [feedTick, setFeedTick] = useState(0);
  const [launched, setLaunched] = useState<Record<string, string>>({});
  const [awaiting, setAwaiting] = useState<{ prefer: string | null } | null>(null);

  // A launch asked for before the pod was read lands on the first render that has the pod.
  if (pod && awaiting) {
    const aim = launchAim(pod, awaiting.prefer, isOwner);
    setAwaiting(null);
    setTab("pod");
    setMenuBay(-1);
    setSel(aim.sel);
    setLaunchFor(aim.launchFor);
    setNoneFree(aim.noneFree);
  }

  useEffect(() => {
    podRef.current = pod;
  }, [pod]);

  useEffect(() => {
    if (!levelToast) return;
    const id = setTimeout(() => setLevelToast(null), 4500);
    return () => clearTimeout(id);
  }, [levelToast]);

  const sel = selRaw && pod?.gpus[selRaw] && (isOwner || pod.bays.includes(selRaw)) ? selRaw : null;
  const launchGpu = !isOwner && launchFor && pod?.gpus[launchFor] ? pod.gpus[launchFor] : null;

  const bumpFeed = useCallback(() => setFeedTick((n) => n + 1), []);
  const settle = useCallback((id: string) => {
    setPending((p) => {
      const rest = { ...p };
      delete rest[id];
      return rest;
    });
  }, []);

  // ── the owner's changes: shown at once, put back if the server refuses ──

  const commitLayout = useCallback(
    (next: Layout) => {
      setMenuBay(-1);
      const before = podRef.current;
      if (!before || sameLayout(next, before)) return;
      const mine = ++seq.current;
      write({ ...before, bays: next.bays, tray: next.tray });
      profileApi.setRack(next.bays).then(
        (server) => {
          if (mine === seq.current) write(server);
          const gained = levelGained(before.count, server.count);
          if (gained) setLevelToast({ level: gained, at: Date.now() });
          bumpFeed();
        },
        () => {
          if (mine === seq.current) write(before);
          toast.error(t("profile.pod.err.rack"));
          void reload();
        },
      );
    },
    [write, reload, bumpFeed, t],
  );

  const setPause = useCallback(
    (id: string, on: boolean) => {
      const before = podRef.current;
      const gpu = before?.gpus[id];
      if (!before || !gpu) return;
      const offered: PodGpu["state"] = !before.host.online ? "off" : before.host.hold ? "hold" : "idle";
      const next: PodGpu = gpu.state === "busy" ? { ...gpu, pause_pending: on } : { ...gpu, state: on ? "paused" : offered };
      const mine = ++seq.current;
      write({ ...before, gpus: { ...before.gpus, [id]: next } });
      setPending((p) => ({ ...p, [id]: true }));
      (on ? profileApi.pauseGpu(id) : profileApi.resumeGpu(id))
        .then(
          (server) => {
            if (mine === seq.current) write(server);
            bumpFeed();
          },
          () => {
            if (mine === seq.current) write(before);
            toast.error(t("profile.pod.err.pause"));
            void reload();
          },
        )
        .finally(() => settle(id));
    },
    [write, reload, bumpFeed, settle, t],
  );

  const onOwner = useCallback(
    (action: OwnerAction, id: string) => {
      const p = podRef.current;
      if (!p) return;
      const layout: Layout = { bays: p.bays, tray: p.tray };
      switch (action) {
        case "move_up":
          return commitLayout(moveGpu(layout, id, -1));
        case "move_down":
          return commitLayout(moveGpu(layout, id, 1));
        case "take_out":
          setSel(null);
          return commitLayout(unrackGpu(layout, id));
        case "rack": {
          const bay = firstEmptyBay(layout.bays);
          if (bay >= 0) commitLayout(placeGpu(layout, id, bay));
          return;
        }
        case "pause":
        case "pause_after":
          return setPause(id, true);
        case "resume":
        case "keep_renting":
          return setPause(id, false);
      }
    },
    [commitLayout, setPause],
  );

  const onDrop = useCallback(
    (id: string, from: DragFrom, to: DropTarget) => {
      const p = podRef.current;
      if (!p) return;
      const layout: Layout = { bays: p.bays, tray: p.tray };
      if (to === "tray") {
        if (from !== "tray") commitLayout(unrackGpu(layout, id));
        return;
      }
      commitLayout(placeGpu(layout, id, to));
    },
    [commitLayout],
  );

  const drag = useRackDrag({ enabled: isOwner && !!pod, onDrop });

  const onNotify = useCallback(
    (id: string) => {
      const before = podRef.current;
      const gpu = before?.gpus[id];
      if (!before || !gpu) return;
      const want = !gpu.notify_requested;
      const mine = ++seq.current;
      write({ ...before, gpus: { ...before.gpus, [id]: { ...gpu, notify_requested: want } } });
      setPending((p) => ({ ...p, [id]: true }));
      (want ? profileApi.notifyWhenFree(handle, id) : profileApi.cancelNotify(handle, id))
        .then(
          (r) => {
            const cur = podRef.current;
            const g = cur?.gpus[id];
            if (mine === seq.current && cur && g && g.notify_requested !== r.notify_requested) {
              write({ ...cur, gpus: { ...cur.gpus, [id]: { ...g, notify_requested: r.notify_requested } } });
            }
          },
          () => {
            if (mine === seq.current) write(before);
            toast.error(t("profile.pod.err.notify"));
            void reload();
          },
        )
        .finally(() => settle(id));
    },
    [handle, write, reload, settle, t],
  );

  // ── selection and launch ──

  const select = useCallback(
    (id: string | null) => {
      setSel(id);
      setMenuBay(-1);
      setNoneFree(false);
      if (!launchRunning) setLaunchFor(null);
    },
    [launchRunning],
  );

  const openLaunch = useCallback((id: string) => {
    setSel(id);
    setMenuBay(-1);
    setNoneFree(false);
    setLaunchFor(id);
  }, []);

  const closeLaunch = useCallback((deselect: boolean) => {
    setLaunchFor(null);
    setLaunchRunning(false);
    if (deselect) setSel(null);
  }, []);

  useEffect(() => {
    const onLaunch = (ev: Event) => {
      const detail = (ev as CustomEvent<Partial<ProfileLaunchDetail> | null | undefined>).detail ?? null;
      if (detail?.handle && detail.handle !== handle) return;
      ev.preventDefault();
      rootRef.current?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
      const prefer = detail?.gpu_device_id ?? null;
      const p = podRef.current;
      if (!p) {
        // Not read yet: the request is kept and lands when the pod arrives (below).
        setAwaiting({ prefer });
        return;
      }
      const aim = launchAim(p, prefer, isOwner);
      setTab("pod");
      setMenuBay(-1);
      setSel(aim.sel);
      setLaunchFor(aim.launchFor);
      setNoneFree(aim.noneFree);
    };
    window.addEventListener(PROFILE_LAUNCH_EVENT, onLaunch);
    return () => window.removeEventListener(PROFILE_LAUNCH_EVENT, onLaunch);
  }, [handle, reduced, isOwner]);

  const onStarted = useCallback(
    (instanceId: string) => {
      if (launchFor) setLaunched((m) => ({ ...m, [launchFor]: instanceId }));
      void reload();
      bumpFeed();
    },
    [launchFor, reload, bumpFeed],
  );

  const onRunning = useCallback(() => {
    void reload();
    bumpFeed();
  }, [reload, bumpFeed]);

  const keys = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key !== "Escape" || e.defaultPrevented) return;
    if (menuBay >= 0) setMenuBay(-1);
    else if (launchFor && !launchRunning) setLaunchFor(null);
    else if (sel) setSel(null);
  };

  const goTab = (next: Tab) => {
    if (!launchRunning) setLaunchFor(null);
    setTab(next);
  };

  // ── render ──

  const ago = pod ? agoText(t, pod.host.last_report_at, now) : null;
  const kicker = !pod
    ? t("profile.pod.loading")
    : !pod.host.online
      ? ago
        ? tf(t, "profile.pod.kicker_off", { ago })
        : t("profile.pod.kicker_off_unknown")
      : isOwner
        ? t("profile.pod.kicker_owner")
        : tf(t, "profile.pod.kicker", { name: profile.display_name || handle });
  // The kicker's light runs only for a live pod: online, with a verified GPU racked.
  const liveOn = !!pod?.host.online && pod.count >= POD_LEVELS[0];

  return (
    <section id="pod" ref={rootRef} className="pf-pod" aria-label={t("profile.pod.section_aria")} onKeyDown={keys}>
      <div className="pf-pod__frame">
        <div className="pf-pod__rig">
          {pod ? (
            <Rack
              pod={pod}
              uid={uid}
              t={t}
              locale={locale}
              now={now}
              isOwner={isOwner}
              displayName={profile.display_name}
              sel={sel}
              launching={!!launchGpu}
              menuBay={menuBay}
              over={drag.over}
              dragId={drag.dragId}
              source={drag.source}
              target={drag.target}
              onSelect={select}
              onLaunch={openLaunch}
              onMenu={setMenuBay}
              onPlace={(id, bay) => {
                const p = podRef.current;
                if (p) commitLayout(placeGpu({ bays: p.bays, tray: p.tray }, id, bay));
              }}
            />
          ) : (
            <RackPlaceholder t={t} failed={failed} onRetry={() => void reload()} />
          )}

          <div className="pf-pod__side">
            <div className="pf-pod__bar">
              <span className="pf-pod__kicker pf-mono">
                <span className={`pf-pod__kled${liveOn ? " is-live pf-blink" : ""}`} aria-hidden="true" />
                {kicker}
              </span>
              <div role="tablist" aria-label={t("profile.pod.tabs_aria")} className="pf-pod__tabs">
                {(["pod", "activity"] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    role="tab"
                    aria-selected={tab === k && !launchGpu}
                    className="pf-mono"
                    onClick={() => goTab(k)}
                  >
                    {t(k === "pod" ? "profile.pod.tab_pod" : "profile.pod.tab_activity")}
                  </button>
                ))}
              </div>
            </div>

            {levelToast ? (
              <div className="pf-pod-toast" role="status" data-testid="level-toast">
                <span className="pf-pod-toast__spark" aria-hidden="true">
                  <Sparkles size={18} strokeWidth={2.4} />
                </span>
                <span className="pf-pod-toast__t">
                  <strong>{t(`profile.pod.toast_${levelToast.level}`)}</strong>
                  <span className="pf-mono">{t(`profile.pod.toast_sub_${levelToast.level}`)}</span>
                </span>
              </div>
            ) : null}

            {pod && launchGpu ? (
              <LaunchPanel
                key={launchGpu.gpu_device_id}
                gpu={launchGpu}
                slot={
                  pod.bays.includes(launchGpu.gpu_device_id)
                    ? tf(t, "profile.pod.bay", { n: pod.bays.indexOf(launchGpu.gpu_device_id) + 1 })
                    : t("profile.pod.tray_slot")
                }
                handle={handle}
                name={profile.display_name || handle}
                t={t}
                locale={locale}
                signedIn={signedIn}
                loginHref={loginHref}
                onClose={() => closeLaunch(false)}
                onDone={() => closeLaunch(true)}
                onRunChange={setLaunchRunning}
                onStarted={onStarted}
                onRunning={onRunning}
              />
            ) : pod && tab === "activity" ? (
              <ActivityFeed
                pod={pod}
                handle={handle}
                t={t}
                locale={locale}
                now={now}
                isOwner={isOwner}
                sel={sel}
                tick={feedTick}
                onShowAll={() => setSel(null)}
              />
            ) : pod ? (
              <PodTab
                key={sel ?? "none"}
                pod={pod}
                profile={profile}
                t={t}
                locale={locale}
                now={now}
                sel={sel}
                noneFree={noneFree}
                levelAt={levelToast?.at ?? 0}
                loginHref={loginHref}
                pending={!!(sel && pending[sel])}
                launchedId={sel ? (launched[sel] ?? null) : null}
                drag={drag}
                onSelect={select}
                onOwner={onOwner}
                onLaunch={openLaunch}
                onNotify={onNotify}
              />
            ) : null}
          </div>
        </div>
      </div>
      {drag.ghost}
    </section>
  );
}

function RackPlaceholder({ t, failed, onRetry }: { t: Translate; failed: boolean; onRetry: () => void }) {
  return (
    <div className="pf-rk" aria-busy={!failed}>
      <span className="pf-rk__cap" aria-hidden="true" />
      <span className="pf-rk__cap pf-rk__cap--low" aria-hidden="true" />
      {failed ? (
        <p className="pf-rk__alert pf-mono" role="alert">
          {t("profile.pod.err.load")}{" "}
          <button type="button" className="pf-link-btn" onClick={onRetry}>
            {t("profile.pod.retry")}
          </button>
        </p>
      ) : null}
      <ol className="pf-rk__bays">
        {[0, 1, 2, 3].map((i) => (
          <li key={i} className="pf-bay is-empty is-ghost" />
        ))}
      </ol>
    </div>
  );
}

interface PodTabProps {
  pod: Pod;
  profile: PublicProfile;
  t: Translate;
  locale: string;
  now: number | null;
  sel: string | null;
  noneFree: boolean;
  levelAt: number;
  loginHref: string;
  pending: boolean;
  launchedId: string | null;
  drag: ReturnType<typeof useRackDrag>;
  onSelect: (id: string | null) => void;
  onOwner: (action: OwnerAction, id: string) => void;
  onLaunch: (id: string) => void;
  onNotify: (id: string) => void;
}

function PodTab(props: PodTabProps) {
  const { pod, profile, t, locale, now, sel, drag } = props;
  const isOwner = profile.is_owner;
  const count = pod.count;
  const live = count >= POD_LEVELS[0];
  const next = nextLevel(count);
  const legend = legendCounts(pod);
  const sub = isOwner
    ? t(live ? "profile.pod.sub_owner" : "profile.pod.sub_owner_empty")
    : tf(t, "profile.pod.sub", { name: profile.display_name || profile.handle });
  const toGo = POD_LEVELS[0] - count;
  const selected = sel ? pod.gpus[sel] : undefined;

  return (
    <div className="pf-podv pf-fa">
      <div>
        <div className="pf-podv__line">
          <h3 key={props.levelAt} className={`pf-podv__title${live ? "" : " is-dim"}${props.levelAt ? " pf-zap" : ""}`}>
            <span className="pf-holo-t">{t("profile.pod.title")}</span>
          </h3>
          <span className={`pf-podv__count pf-mono${live ? " is-on" : ""}`} data-testid="pod-count">
            {live
              ? count === 1
                ? t("profile.pod.count_one")
                : tf(t, "profile.pod.count", { n: count })
              : toGo === 1
                ? t("profile.pod.count_short_one")
                : tf(t, "profile.pod.count_short", { n: toGo })}
          </span>
        </div>
        <p className="pf-podv__sub">{sub}</p>
      </div>

      <div className="pf-legend pf-mono">
        {(["available", "in_use", "not_available"] as const).map((k) => (
          <span key={k} className={`pf-legend__i pf-legend__i--${k}`}>
            <span className="pf-led" aria-hidden="true" />
            {t(`profile.pod.legend_${k}`)} <b>{legend[k]}</b>
          </span>
        ))}
      </div>

      {props.noneFree ? (
        <div className="pf-podv__none" role="status" data-testid="none-free">
          <strong>{t("profile.pod.none_free")}</strong>
          <span className="pf-mono">{t("profile.pod.none_free_sub")}</span>
        </div>
      ) : null}

      {selected ? (
        <SelectedCard
          pod={pod}
          gpu={selected}
          handle={profile.handle}
          t={t}
          locale={locale}
          now={now}
          isOwner={isOwner}
          signedIn={profile.viewer.signed_in}
          loginHref={props.loginHref}
          pending={props.pending}
          launchedId={props.launchedId}
          onClose={() => props.onSelect(null)}
          onOwner={props.onOwner}
          onLaunch={props.onLaunch}
          onNotify={props.onNotify}
        />
      ) : (
        <div className="pf-levels-wrap" data-tour="levels">
          <span className="pf-k pf-mono">
            {next ? tf(t, "profile.pod.meter_next", { n: next - count, level: levelName(t, next) }) : t("profile.pod.meter_full")}
          </span>
          <div className="pf-levels">
            {POD_LEVELS.map((n) => {
              const got = count >= n;
              return (
                <div key={n} className={`pf-lvl pf-lvl--${n}${got ? " is-got" : ""}`} data-testid={`level-${n}`}>
                  <span className="pf-lvl__n">
                    <span className="pf-lvl__num pf-clip">{n}</span>
                    <span className="pf-mono">{t("profile.pod.level_gpus")}</span>
                  </span>
                  <span className="pf-lvl__t">{t(`profile.pod.level_${n}`)}</span>
                  <span className="pf-lvl__bar" aria-hidden="true">
                    <span style={{ width: `${Math.min(100, Math.round((count / n) * 100))}%` }} />
                  </span>
                  <span className="pf-lvl__s pf-mono">
                    {got ? t("profile.pod.level_unlocked") : tf(t, "profile.pod.level_more", { n: n - count })}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {isOwner ? (
        <>
          <div className="pf-trayw" data-tour="tray">
            <span className="pf-k pf-mono">{t(pod.tray.length ? "profile.pod.tray_head" : "profile.pod.tray_head_empty")}</span>
            <div className={`pf-tray${drag.over === "tray" ? " is-over" : ""}`} data-testid="tray" {...drag.target("tray")}>
              {pod.tray.map((id) => {
                const gpu = pod.gpus[id];
                if (!gpu) return null;
                const on = sel === id;
                return (
                  <div
                    key={id}
                    role="button"
                    tabIndex={0}
                    aria-pressed={on}
                    title={t("profile.pod.tray_tip")}
                    className={`pf-tchip pf-st--${gpu.state}${on ? " is-sel" : ""}${drag.dragId === id ? " is-drag" : ""}`}
                    data-testid={`tray-${id}`}
                    onClick={() => props.onSelect(on ? null : id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        props.onSelect(on ? null : id);
                      }
                    }}
                    {...drag.source(id, "tray", gpu.model)}
                  >
                    <svg viewBox="0 0 84 36" width="46" height="20" aria-hidden="true">
                      <rect className="pf-art-body" x="1" y="2" width="82" height="32" rx="7" fill="#09101d" stroke="#7ff0ff" strokeOpacity="0.6" strokeWidth="2" />
                      <circle className="pf-art-fan" cx="23" cy="18" r="11.5" fill="#04070d" stroke="#7ff0ff" strokeOpacity="0.5" strokeWidth="2" />
                      <circle className="pf-art-fan" cx="61" cy="18" r="11.5" fill="#04070d" stroke="#7ff0ff" strokeOpacity="0.5" strokeWidth="2" />
                    </svg>
                    <span className="pf-tchip__t">
                      <span className="pf-tchip__model">{gpu.model}</span>
                      <span className="pf-tchip__sub pf-mono">
                        {gpu.state === "verify"
                          ? tf(t, "profile.pod.tray_sub_verify", { n: gpu.checks_passed ?? 0, total: gpu.checks_total })
                          : tf(t, "profile.pod.gpu_sub", { vram: gpu.vram_gb, host: gpu.host_name })}
                      </span>
                    </span>
                    <span className={`pf-led${gpu.state === "verify" ? " pf-blink2" : ""}`} aria-hidden="true" />
                  </div>
                );
              })}
              {pod.tray.length === 0 ? <span className="pf-tray__empty pf-mono">{t("profile.pod.tray_empty")}</span> : null}
              <a href="#gpus" className="pf-tadd pf-mono">
                <Plus size={14} aria-hidden="true" />
                {t("profile.pod.add_gpu")}
              </a>
            </div>
          </div>
          <Link href={PARTNER_LINK} className="pf-enterprise pf-mono">
            {t("profile.pod.enterprise")}
            <ArrowRight size={14} aria-hidden="true" />
          </Link>
        </>
      ) : null}
    </div>
  );
}
