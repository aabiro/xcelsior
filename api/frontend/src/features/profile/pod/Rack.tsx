"use client";

/**
 * The rack itself: a server rack drawn with one bay per row, each GPU a card
 * with its status LED, its fans (turning while it works, slowly while it
 * waits), its model and its live status. The owner drags cards between bays
 * and the tray, or opens an empty bay's menu; a visitor picks a free card and
 * launches it from the bay.
 */
import { useEffect, useRef, type KeyboardEvent, type RefObject } from "react";
import { ArrowRight, Plus, TriangleAlert } from "lucide-react";
import type { Pod, PodGpu } from "@/lib/profile-api";
import { agoText, tf, type Translate } from "../text";
import { GpuMini } from "../gpus/GpuMini";
import { stateDetail, stateLabel } from "./copy";
import type { DragFrom, DropTarget } from "./drag";
import { BAYS_MAX, POD_LEVELS, fanPath, launchable } from "./rack";

const FAN_A = fanPath(23, 18);
const FAN_B = fanPath(61, 18);
const X_MARK = "M56.5,54 L92.5,54 L122.9,102 L168.5,54 L204.5,54 L138,120 L183.6,186 L147.6,186 L117.2,138 L71.6,186 L35.5,186 L102,120 Z";

type DragProps = Record<string, unknown>;

export interface RackProps {
  pod: Pod;
  uid: string;
  t: Translate;
  locale: string;
  now: number | null;
  isOwner: boolean;
  displayName: string;
  sel: string | null;
  /** A launch panel is open (the bay's own Launch button hides). */
  launching: boolean;
  menuBay: number;
  over: DropTarget | null;
  dragId: string | null;
  source: (id: string, from: DragFrom, label: string) => DragProps;
  target: (to: DropTarget) => DragProps;
  onSelect: (id: string | null) => void;
  onLaunch: (id: string) => void;
  onMenu: (bay: number) => void;
  onPlace: (id: string, bay: number) => void;
}

export function GpuFans({ state, uid }: { state: PodGpu["state"]; uid: string }) {
  const cls = state === "busy" ? "pf-fan" : state === "idle" ? "pf-fan pf-fan--slow" : undefined;
  const colour = state === "off" ? "#3a465c" : "#7ff0ff";
  return (
    <svg viewBox="0 0 84 36" width="84" height="36" aria-hidden="true" className="pf-gc__art">
      <rect className="pf-art-body" x="1" y="2" width="82" height="32" rx="7" fill="#09101d" stroke={`url(#${uid}-edge)`} strokeWidth="1.2" />
      <rect x="16" y="2" width="52" height="1.6" rx="0.8" fill={`url(#${uid}-edge)`} />
      <circle className="pf-art-fan" cx="23" cy="18" r="11.5" fill="#04070d" stroke="#7ff0ff" strokeOpacity="0.45" />
      <circle className="pf-art-fan" cx="61" cy="18" r="11.5" fill="#04070d" stroke="#7ff0ff" strokeOpacity="0.45" />
      <path className={cls} d={FAN_A} fill="none" stroke={colour} strokeWidth="1.5" strokeLinecap="round" />
      <path className={cls} d={FAN_B} fill="none" stroke={colour} strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="23" cy="18" r="2.4" fill={colour} />
      <circle cx="61" cy="18" r="2.4" fill={colour} />
    </svg>
  );
}

export default function Rack(props: RackProps) {
  const { pod, uid, t, locale, now, isOwner, displayName, sel, launching, menuBay, over, dragId, source, target } = props;
  const racked = pod.bays.filter((id): id is string => !!id && !!pod.gpus[id]);
  const free = racked.filter((id) => pod.gpus[id].state === "idle").length;
  const online = pod.host.online;
  // A pod is live, and its lights run, from one verified GPU racked; with none
  // the rack is drawn on standby under a light veil that says what it needs.
  const live = pod.count >= POD_LEVELS[0];
  const standby = online && !live;
  const ago = agoText(t, pod.host.last_report_at, now);
  // The full rack's perk: the frame in holo foil.
  const holo = (pod.perks ?? []).includes("holo_frame");

  let alert: string | null = null;
  if (pod.host.hold) alert = t(isOwner ? "profile.pod.alert_hold_owner" : "profile.pod.alert_hold");
  else if (!online)
    alert = ago
      ? tf(t, isOwner ? "profile.pod.alert_off_owner" : "profile.pod.alert_off", { ago })
      : t(isOwner ? "profile.pod.alert_off_owner_unknown" : "profile.pod.alert_off_unknown");

  const aria = tf(t, isOwner ? "profile.pod.aria_rack_owner" : "profile.pod.aria_rack", {
    name: displayName,
    bays: pod.bays.length,
    gpus: racked.length,
    free,
  });

  return (
    <div className={`pf-rk${holo ? " is-holo" : ""}`} role="group" aria-label={aria} data-testid="rack" data-tour="rack">
      <svg width="0" height="0" aria-hidden="true" className="pf-defs">
        <defs>
          <linearGradient id={`${uid}-edge`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#7ff0ff" />
            <stop offset="0.55" stopColor="#9b6dff" />
            <stop offset="1" stopColor="#ffbf5e" />
          </linearGradient>
          <linearGradient id={`${uid}-x`} x1="120" y1="48" x2="120" y2="192" gradientUnits="userSpaceOnUse">
            <stop offset="0" stopColor="#00d4ff" />
            <stop offset="1" stopColor="#7c3aed" />
          </linearGradient>
        </defs>
      </svg>
      <span className="pf-rk__cap" aria-hidden="true" />
      <span className="pf-rk__cap pf-rk__cap--low" aria-hidden="true" />
      {holo ? <span className="pf-foil pf-rk__foil" aria-hidden="true" data-testid="rack-foil" /> : null}
      <div className="pf-rk__head">
        <span className="pf-rk__by">
          <span className="pf-mono pf-rk__by-k">{t("profile.pod.scheduled_by")}</span>
          <span className="pf-rk__by-v">
            <svg viewBox="35.5 54 169 132" width="17" height="13.3" aria-hidden="true">
              <path d={X_MARK} fill={`url(#${uid}-x)`} />
            </svg>
            Xcelsior
          </span>
        </span>
        <span className={`pf-rk__live ${!online ? "is-off" : live ? "is-live" : "is-standby"}`} data-testid="rack-live">
          <span className="pf-mono">{t(!online ? "profile.pod.offline" : live ? "profile.pod.live" : "profile.pod.not_live")}</span>
          <span className="pf-rk__leds" aria-hidden="true">
            <i className={online && live ? "pf-blink" : undefined} />
            <i className={online && live ? "pf-blink" : undefined} style={{ animationDelay: "400ms" }} />
            <i className={online && live ? "pf-blink" : undefined} style={{ animationDelay: "800ms" }} />
          </span>
        </span>
      </div>
      {alert ? (
        <div className="pf-rk__alert pf-mono" role="status" data-testid="rack-alert">
          <TriangleAlert size={16} aria-hidden="true" />
          {alert}
        </div>
      ) : null}
      <div className={`pf-rk__bayw${standby ? " is-standby" : ""}`}>
        <ol className="pf-rk__bays">
          {pod.bays.map((id, i) => {
            const gpu = id ? pod.gpus[id] : undefined;
            const isOver = over === i;
            if (!gpu) {
              return (
                <li key={`empty-${i}`} className={`pf-bay is-empty${isOver ? " is-over" : ""}${menuBay === i ? " is-menu" : ""}`} {...target(i)}>
                  <EmptyBay {...props} bay={i} />
                </li>
              );
            }
            const on = sel === gpu.gpu_device_id;
            const canLaunch = !isOwner && on && !launching && launchable(gpu);
            const label = stateLabel(t, gpu.state);
            const toggle = () => props.onSelect(on ? null : gpu.gpu_device_id);
            const key = (e: KeyboardEvent<HTMLDivElement>) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                toggle();
              }
            };
            const cls = [
              "pf-gc",
              `pf-st--${gpu.state}`,
              on ? "is-sel" : "",
              sel && !on ? "is-dim" : "",
              canLaunch ? "has-launch" : "",
              dragId === gpu.gpu_device_id ? "is-drag" : "",
              isOwner ? "is-grab" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <li key={gpu.gpu_device_id} className={`pf-bay${isOver ? " is-over" : ""}`} {...target(i)}>
                <div
                  className={cls}
                  role="button"
                  tabIndex={0}
                  aria-pressed={on}
                  aria-label={tf(t, "profile.pod.gpu_aria", { model: gpu.model, n: i + 1, state: label.toLowerCase() })}
                  data-testid={`bay-${i}`}
                  onClick={toggle}
                  onKeyDown={key}
                  {...source(gpu.gpu_device_id, i, gpu.model)}
                >
                  <span className={`pf-led${gpu.state === "verify" ? " pf-blink2" : gpu.state === "busy" ? " pf-pulse" : ""}`} aria-hidden="true" />
                  <span className="pf-gc__slot pf-mono">{tf(t, "profile.pod.bay", { n: i + 1 })}</span>
                  <GpuMini gpu={gpu} />
                  <span className="pf-gc__main">
                    <span className="pf-gc__model">{gpu.model}</span>
                    <span className="pf-gc__sub pf-mono">{tf(t, "profile.pod.gpu_sub", { vram: gpu.vram_gb, host: gpu.host_name })}</span>
                  </span>
                  <span className="pf-gc__st">
                    <span className="pf-gc__stat pf-mono">{label}</span>
                    <span className={`pf-gc__stat2 pf-mono${gpu.state === "idle" ? " is-rate" : ""}`} data-testid={`bay-${i}-detail`}>
                      {stateDetail(t, gpu, { isOwner, now, host: pod.host, locale })}
                    </span>
                  </span>
                </div>
                {canLaunch ? (
                  <button type="button" className="pf-lpill pf-mono" onClick={() => props.onLaunch(gpu.gpu_device_id)}>
                    <ArrowRight size={13} strokeWidth={2.4} aria-hidden="true" />
                    {t("profile.pod.launch_pill")}
                  </button>
                ) : null}
              </li>
            );
          })}
        </ol>
        {standby && menuBay < 0 && !dragId ? (
          // Drawn over the bays and see-through: clicks pass to the bays beneath. It steps
          // aside while a bay's menu is open or a card is being dragged in.
          <div className="pf-rk__veil" data-testid="rack-standby">
            <span className="pf-rk__veil-card">
              <span className="pf-rk__veil-k pf-mono">{t("profile.pod.standby_kicker")}</span>
              <span className="pf-rk__veil-t">
                {t(isOwner ? "profile.pod.standby_owner_0" : "profile.pod.standby_visitor")}
              </span>
            </span>
          </div>
        ) : null}
      </div>
      <div className="pf-rk__foot pf-mono">
        <span>{tf(t, "profile.pod.cap_line", { filled: racked.length, bays: pod.bays.length })}</span>
        {isOwner ? <span>{t(pod.bays.length < BAYS_MAX ? "profile.pod.cap_grows" : "profile.pod.cap_full")}</span> : null}
      </div>
    </div>
  );
}

function EmptyBay(props: RackProps & { bay: number }) {
  const { t, isOwner, bay, menuBay, pod } = props;
  const open = isOwner && menuBay === bay;
  const opener = useRef<HTMLButtonElement>(null);
  const label = tf(t, isOwner ? "profile.pod.bay_add" : "profile.pod.bay_open", { n: bay + 1 });
  const aria = tf(t, isOwner ? "profile.pod.bay_add_aria" : "profile.pod.bay_open_aria", { n: bay + 1 });
  return (
    <>
      <button
        ref={opener}
        type="button"
        className="pf-bay__open pf-mono"
        disabled={!isOwner}
        aria-haspopup={isOwner ? "menu" : undefined}
        aria-expanded={isOwner ? open : undefined}
        aria-label={aria}
        data-testid={`bay-${bay}-open`}
        onClick={() => props.onMenu(open ? -1 : bay)}
      >
        {/* The card that would fit here, faint: a bay waiting to be filled. */}
        <span className="pf-bay__ghost" aria-hidden="true">
          <GpuFans state="off" uid={props.uid} />
        </span>
        {isOwner ? (
          <span className="pf-bay__plus" aria-hidden="true">
            <Plus size={14} strokeWidth={2.4} />
          </span>
        ) : null}
        {label}
      </button>
      {open ? <BayMenu {...props} opener={opener} choices={pod.tray.filter((id) => !!pod.gpus[id])} /> : null}
    </>
  );
}

function BayMenu(props: RackProps & { bay: number; opener: RefObject<HTMLButtonElement | null>; choices: string[] }) {
  const { t, bay, pod, choices, opener, now, locale } = props;
  const menu = useRef<HTMLDivElement>(null);
  const onMenu = props.onMenu;

  useEffect(() => {
    menu.current?.querySelector<HTMLElement>("[role=menuitem], a")?.focus();
    const away = (e: PointerEvent) => {
      const target = e.target as Node;
      if (menu.current?.contains(target) || opener.current?.contains(target)) return;
      onMenu(-1);
    };
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [onMenu, opener]);

  const keys = (e: KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(menu.current?.querySelectorAll<HTMLElement>("[role=menuitem]") ?? []);
    const at = items.indexOf(document.activeElement as HTMLElement);
    if (e.key === "Escape") {
      e.preventDefault();
      onMenu(-1);
      opener.current?.focus();
    } else if (e.key === "ArrowDown" && items.length) {
      e.preventDefault();
      items[(at + 1) % items.length].focus();
    } else if (e.key === "ArrowUp" && items.length) {
      e.preventDefault();
      items[(at - 1 + items.length) % items.length].focus();
    }
  };

  const head = tf(t, "profile.pod.menu_head", { n: bay + 1 });
  return (
    <div ref={menu} className="pf-menu" role="menu" aria-label={head} onKeyDown={keys}>
      <span className="pf-menu__head pf-mono">{head}</span>
      {choices.map((id) => {
        const gpu = pod.gpus[id];
        const sub =
          gpu.state === "verify"
            ? stateDetail(t, gpu, { isOwner: true, now, host: pod.host, locale })
            : tf(t, "profile.pod.gpu_sub", { vram: gpu.vram_gb, host: gpu.host_name });
        return (
          <button key={id} type="button" role="menuitem" className={`pf-mi pf-st--${gpu.state}`} onClick={() => props.onPlace(id, bay)}>
            <span className="pf-led" aria-hidden="true" />
            <span className="pf-mi__model">{gpu.model}</span>
            <span className="pf-mi__sub pf-mono">{sub}</span>
          </button>
        );
      })}
      {choices.length === 0 ? (
        <a href="#gpus" className="pf-mi pf-mi--none" onClick={() => onMenu(-1)}>
          {t("profile.pod.menu_none")}
        </a>
      ) : null}
    </div>
  );
}
