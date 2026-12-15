"use client";

/**
 * 01 Fleet: the partner's machines drawn as racks of nodes, one cell per GPU,
 * from the GPUs `/pod` returns. A renter picks a node to launch on a free GPU
 * or to hear when one frees up; the partner picks one to drain the machine or
 * return it to service (PATCH /api/hosts/{id}/availability, the same call the
 * Hosting page makes).
 */
import { useCallback, useEffect, useId, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Server, X } from "lucide-react";
import { toast } from "sonner";
import { fetchHosts, updateHostAvailability, type Host } from "@/lib/api";
import { profileApi, type PodGpu, type PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { profilePath } from "../format";
import { fmtNumber, grad, rgba, type UiLocale } from "../record/kit";
import { NODE_STEP, NODE_TOP, RACK_W, layout, majorityModel, rackName, railHoles, toneOf, type Fleet, type FleetNode } from "./fleet";
import { requestLaunch } from "./launch";

function shortModel(model: string): string {
  return model.replace(/NVIDIA\s*/i, "").replace(/GeForce\s*/i, "").trim();
}

function nodeLabel(i: number): string {
  return `N${String(i + 1).padStart(2, "0")}`;
}

export function FleetSection({
  profile,
  fleet,
  failed,
  drainingHosts,
  hosts,
  onChanged,
  code = "01",
}: {
  profile: PublicProfile;
  fleet: Fleet | null;
  failed: boolean;
  /** Owner only: ids of machines that are draining. */
  drainingHosts: ReadonlySet<string>;
  /** Owner only: the owner's machines, for drain and return. */
  hosts: Host[] | null;
  onChanged: () => void;
  code?: string;
}) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const router = useRouter();
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const [sel, setSel] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [acting, setActing] = useState(false);
  const isOwner = profile.is_owner;
  const n = fmtNumber;

  const geo = useMemo(() => (fleet ? layout(fleet) : null), [fleet]);
  const node = fleet && sel ? (fleet.nodes.find((x) => x.key === sel) ?? null) : null;

  useEffect(() => {
    if (!node) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSel(null);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [node]);

  const stateOf = useCallback(
    (nd: FleetNode) => {
      const draining = drainingHosts.has(nd.hostId);
      const tones = nd.gpus.map((g) => toneOf(g, draining));
      return {
        draining,
        busy: tones.filter((x) => x === "busy").length,
        free: tones.filter((x) => x === "free").length,
        out: tones.filter((x) => x === "out").length,
        mine: nd.gpus.some((g) => g.mine),
        model: majorityModel(nd.gpus),
      };
    },
    [drainingHosts],
  );

  const gpusText = (nd: FleetNode, model: string | null) =>
    model
      ? t("profile.partner.node_gpus_model", { n: nd.gpus.length, model: shortModel(model) })
      : t("profile.partner.node_gpus", { n: nd.gpus.length });

  const tipOf = (nd: FleetNode) => {
    const s = stateOf(nd);
    const host = nd.parts > 1 ? `${nd.host} (${nd.part}/${nd.parts})` : nd.host;
    if (s.draining) return t("profile.partner.node_tip_drain", { host, gpus: gpusText(nd, s.model) });
    return t("profile.partner.node_tip", { host, gpus: gpusText(nd, s.model), busy: s.busy, free: s.free });
  };

  const setAvailability = async (host: Host, accepting: boolean) => {
    if (host.version === undefined || acting) return;
    setActing(true);
    const name = host.hostname || host.host_id;
    try {
      await updateHostAvailability(host.host_id, accepting, host.version);
      toast.success(t(accepting ? "profile.partner.returned_ok" : "profile.partner.drained_ok", { host: name }));
      onChanged();
    } catch (e) {
      toast.error(e instanceof Error && e.message ? e.message : t("profile.partner.drain_failed", { host: name }));
    } finally {
      setActing(false);
    }
  };

  const setNotify = async (gpus: PodGpu[], on: boolean) => {
    if (acting) return;
    setActing(true);
    try {
      await Promise.all(
        gpus.map((g) => (on ? profileApi.notifyWhenFree(profile.handle, g.gpu_device_id) : profileApi.cancelNotify(profile.handle, g.gpu_device_id))),
      );
      onChanged();
    } catch (e) {
      toast.error(e instanceof Error && e.message ? e.message : t("profile.partner.notify_failed"));
    } finally {
      setActing(false);
    }
  };

  const launch = (gpu: PodGpu) => {
    const href = requestLaunch(gpu, profile.handle);
    if (href) router.push(href);
  };

  const panel = (() => {
    if (!node || !fleet) return null;
    const s = stateOf(node);
    const canPick = !isOwner && !s.mine && s.free > 0;
    // A refresh may remove the selected GPU. Never silently substitute another.
    const choice = canPick
      ? node.gpus.find((g) => (!picked || g.gpu_device_id === picked) && toneOf(g, s.draining) === "free")
      : undefined;
    const host = hosts?.find((h) => h.host_id === node.hostId) ?? null;
    const kicker = t("profile.partner.node_kicker", {
      rack: rackName(node.rack),
      node: nodeLabel(node.slot),
      host: node.host,
      gpus: gpusText(node, s.model),
    });
    let title = "";
    let note = "";
    let actions: React.ReactNode = null;
    if (isOwner) {
      if (s.draining) {
        title = s.busy ? t("profile.partner.drain_title_busy", { n: s.busy }) : t("profile.partner.drain_title_empty");
        note = s.busy ? t("profile.partner.drain_note_busy") : t("profile.partner.drain_note_empty");
      } else {
        title = t("profile.partner.active_title", { busy: s.busy, free: s.free });
        note = t("profile.partner.active_note");
      }
      const canAct = host && host.version !== undefined && (host.status === "draining" || host.status === "active");
      if (canAct) {
        actions = s.draining ? (
          <button type="button" className="pgx-btn pgx-btn-pri" onClick={() => setAvailability(host, true)} disabled={acting}>
            {t("profile.partner.return")}
          </button>
        ) : (
          <button type="button" className="pgx-btn pgx-btn-sec" onClick={() => setAvailability(host, false)} disabled={acting} title={t("profile.partner.drain_whole")}>
            {t("profile.partner.drain")}
          </button>
        );
      } else {
        note = t("profile.partner.manage_note");
        actions = (
          <Link href="/dashboard/hosts" className="pgx-btn pgx-btn-sec">
            {t("profile.partner.manage")}
          </Link>
        );
      }
    } else if (s.mine) {
      title = t("profile.partner.mine_title");
      note = t("profile.partner.mine_note");
      actions = (
        <Link href="/dashboard/instances" className="pgx-btn pgx-btn-pri">
          {t("profile.partner.open_instances")}
        </Link>
      );
    } else if (s.free > 0) {
      title = t("profile.partner.free_title", { free: s.free, n: node.gpus.length });
      note = t(choice ? "profile.partner.free_note" : "profile.partner.pick_again");
      actions = choice ? (
        <button type="button" className="pgx-btn pgx-btn-pri" onClick={() => launch(choice)}>
          {t("profile.partner.launch_on", { model: shortModel(choice.model) })}
        </button>
      ) : null;
    } else if (s.busy === node.gpus.length) {
      const asked = node.gpus.every((g) => g.notify_requested);
      title = t("profile.partner.full_title", { n: node.gpus.length });
      note = asked ? t("profile.partner.notified_note") : t("profile.partner.full_note");
      actions = profile.viewer.signed_in ? (
        <button
          type="button"
          className={`pgx-btn ${asked ? "pgx-btn-pri" : "pgx-btn-sec"}`}
          aria-pressed={asked}
          onClick={() => setNotify(node.gpus, !asked)}
          disabled={acting}
        >
          {asked ? t("profile.partner.notified") : t("profile.partner.notify")}
        </button>
      ) : (
        <Link href={`/login?redirect=${encodeURIComponent(profilePath(profile.handle))}`} className="pgx-btn pgx-btn-sec">
          {t("profile.partner.sign_in_notify")}
        </Link>
      );
    } else {
      title = t("profile.partner.out_title");
      note = t("profile.partner.out_note");
    }
    return (
      <div className={`pgx-pt-node${s.draining ? " is-drain" : ""}`} key={node.key} role="region" aria-label={kicker} data-testid="fleet-node">
        <div style={{ display: "flex", flexDirection: "column", gap: 5, minWidth: 0 }}>
          <span className="pgx-mono pgx-pt-node-k">{kicker}</span>
          <span className="pgx-pt-node-t">{title}</span>
          <span className="pgx-mono pgx-pt-node-n">{note}</span>
        </div>
        <div className="pgx-pt-node-act">
          {actions}
          <button type="button" className="pgx-btn pgx-btn-sec" onClick={() => setSel(null)} aria-label={t("profile.partner.close")} style={{ padding: "0 12px" }}>
            <X size={14} strokeWidth={2.2} aria-hidden="true" />
          </button>
        </div>
        <div className="pgx-pt-node-cells">
          {node.gpus.map((g, index) => {
            const tone = toneOf(g, s.draining);
            const model = shortModel(g.model);
            const status = t(`profile.partner.legend_${tone}`);
            const content = (
              <>
                <span className="pgx-pt-chip" aria-hidden="true" />
                <strong>{index + 1} · {model}</strong>
                <span>{status}</span>
              </>
            );
            return canPick && tone === "free" ? (
              <button
                key={g.gpu_device_id}
                type="button"
                className="pgx-pt-module is-free"
                aria-pressed={g === choice}
                aria-label={t("profile.partner.choose_gpu", { n: index + 1, model })}
                onClick={() => setPicked(g.gpu_device_id)}
              >
                {content}
              </button>
            ) : (
              <div key={g.gpu_device_id} className={`pgx-pt-module is-${tone}`}>{content}</div>
            );
          })}
        </div>
      </div>
    );
  })();

  const total = profile.partner?.observed.gpus ?? 0;
  const counts = fleet?.counts;

  return (
    <section id="fleet" className="pgx-pt-fleet" aria-labelledby={`pgx-fleet-${uid}`}>
      <div id={`pgx-fleet-${uid}`} className="pgx-mono pgx-sl">
        <b>[ {code} ]</b>
        <i />
        {t("profile.partner.fleet")}
      </div>

      <div className="pgx-pt-chain">
        <div className="pgx-pt-link">
          <span className="pgx-pt-chainitem">
            <span className="pgx-pt-chainicon" style={{ background: grad("#38dbff", "#9b6dff"), boxShadow: `0 10px 24px ${rgba("#9b6dff", 0.4)}, inset 0 1px 0 rgba(255,255,255,0.35)` }}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M5 4h4l3 5 3-5h4l-5 8 5 8h-4l-3-5-3 5H5l5-8z" />
              </svg>
            </span>
            <span style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span className="pgx-pt-chaint">Xcelsior</span>
              <span className="pgx-mono pgx-pt-chains">{t("profile.partner.chain_x")}</span>
            </span>
          </span>
        </div>
        <div className="pgx-pt-link">
          <span className="pgx-pt-wire" aria-hidden="true" />
          <span className="pgx-pt-chainitem">
            <span className="pgx-pt-chainicon" style={{ background: grad("#6ee7b7", "#0e9f96"), boxShadow: `0 10px 24px ${rgba("#0e9f96", 0.4)}, inset 0 1px 0 rgba(255,255,255,0.35)` }}>
              <Server size={20} strokeWidth={2} aria-hidden="true" />
            </span>
            <span style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span className="pgx-pt-chaint">{t("profile.partner.chain_gpus", { n: n(counts?.total ?? total, locale) })}</span>
              <span className="pgx-mono pgx-pt-chains">
                {t(counts?.machines === 1 ? "profile.partner.chain_machines_one" : "profile.partner.chain_machines", {
                  n: n(counts?.machines ?? profile.partner?.observed.hosts ?? 0, locale),
                })}
              </span>
            </span>
          </span>
        </div>
      </div>

      <div className="pgx-pt-racks">
        {!fleet ? (
          <p className="pgx-mono pgx-pt-node-n" role="status">
            {failed ? t("profile.partner.fleet_failed") : t("profile.partner.fleet_loading")}
          </p>
        ) : !fleet.nodes.length || !geo ? (
          <p className="pgx-mono pgx-pt-node-n">{t("profile.partner.fleet_empty")}</p>
        ) : (
          <svg
            viewBox={`0 0 ${geo.width} ${geo.height}`}
            width="100%"
            style={{ minWidth: geo.width }}
            role="group"
            aria-label={t("profile.partner.fleet_aria", {
              racks: fleet.racks.length,
              machines: fleet.counts.machines,
              total: fleet.counts.total,
              busy: fleet.counts.busy,
              free: fleet.counts.free,
              out: fleet.counts.out,
            })}
            data-testid="fleet-racks"
          >
            <defs>
              <pattern id={`vent-${uid}`} width="5" height="4" patternUnits="userSpaceOnUse">
                <rect width="3.4" height="2.4" rx="1" fill="currentColor" opacity=".55" />
              </pattern>
              <linearGradient id={`bevel-${uid}`} x2="0" y2="1">
                <stop stopColor="#d5e6ff" stopOpacity=".24" />
                <stop offset=".3" stopColor="#7387ad" stopOpacity=".06" />
                <stop offset=".92" stopColor="#040817" stopOpacity=".16" />
                <stop offset="1" stopColor="#9bb5d6" stopOpacity=".28" />
              </linearGradient>
              <linearGradient id={`rkEdge-${uid}`} x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor="#7ff0ff" />
                <stop offset="0.5" stopColor="#9b6dff" />
                <stop offset="1" stopColor="#ffbf5e" />
              </linearGradient>
              <linearGradient id={`rkRail-${uid}`} x1="0" y1="0" x2="1" y2="0">
                <stop offset="0" stopColor="#16213a" />
                <stop offset="0.5" stopColor="#2c3f66" />
                <stop offset="1" stopColor="#0f1729" />
              </linearGradient>
              <radialGradient id={`rkGlow-${uid}`}>
                <stop offset="0" stopColor="#9b6dff" stopOpacity="0.5" />
                <stop offset="1" stopColor="#9b6dff" stopOpacity="0" />
              </radialGradient>
            </defs>
            {geo.boxes.map(({ rack, x0, y0, rows }) => {
              const bottom = y0 + NODE_TOP + rows * NODE_STEP + 2;
              const railH = NODE_TOP + rows * NODE_STEP - 2;
              const edge = `url(#rkEdge-${uid})`;
              return (
                <g key={rack.index}>
                  {x0 === 0 ? <ellipse cx={geo.width / 2} cy={bottom + 14} rx={geo.width / 2 + 32} ry="16" fill={`url(#rkGlow-${uid})`} /> : null}
                  <rect className="rk-rail" x={x0} y={y0 + 6} width="12" height={railH} rx="3" fill={`url(#rkRail-${uid})`} />
                  <rect className="rk-rail" x={x0 + 254} y={y0 + 6} width="12" height={railH} rx="3" fill={`url(#rkRail-${uid})`} />
                  <path className="rk-hole" d={railHoles(x0, y0, rows)} />
                  <rect x={x0} y={y0} width={RACK_W} height="8" rx="3" fill={edge} />
                  <rect x={x0} y={bottom} width={RACK_W} height="8" rx="3" fill={edge} opacity="0.55" />
                  <rect className="rk-head" x={x0 + 20} y={y0 + 20} width="226" height="44" rx="8" stroke={edge} strokeWidth="1.4" />
                  <text className="rk-label" x={x0 + 34} y={y0 + 38}>
                    {t("profile.partner.rack", { name: rackName(rack.index) }).toUpperCase()}
                  </text>
                  <text className="rk-model" x={x0 + 34} y={y0 + 55}>
                    {rack.model ? shortModel(rack.model) : t("profile.partner.rack_mixed")}
                  </text>
                  <circle className="led" cx={x0 + 220} cy={y0 + 42} r="3" fill="#34d399" />
                  <circle className="led" cx={x0 + 231} cy={y0 + 42} r="3" fill="#34d399" style={{ animationDelay: "500ms" }} />
                  <text className="rk-busy" x={x0 + 236} y={y0 + 55} textAnchor="end">
                    {t("profile.partner.rack_busy", { busy: rack.busy, total: rack.total }).toUpperCase()}
                  </text>
                  {rack.nodes.map((nd) => {
                    const y = y0 + NODE_TOP + nd.slot * NODE_STEP;
                    const s = stateOf(nd);
                    const on = sel === nd.key;
                    const tip = tipOf(nd);
                    const pick = () => {
                      setPicked(null);
                      setSel(on ? null : nd.key);
                    };
                    return (
                      <g
                        key={nd.key}
                        className={`nd${on ? " is-sel" : ""}${s.draining ? " is-drain" : ""}`}
                        role="button"
                        tabIndex={0}
                        aria-label={tip}
                        aria-pressed={on}
                        data-node={nd.key}
                        onClick={pick}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            pick();
                          }
                        }}
                      >
                        <title>{tip}</title>
                        <rect className="nf" x={x0 + 20} y={y} width="226" height="48" rx="7" />
                        <rect x={x0 + 21} y={y + 1} width="224" height="46" rx="6" fill={`url(#bevel-${uid})`} />
                        <path d={`M${x0 + 27} ${y + 6}h33v8h-33z m0 28h33v8h-33z`} fill={`url(#vent-${uid})`} />
                        <circle
                          className="led"
                          cx={x0 + 31}
                          cy={y + 24}
                          r="3"
                          fill={s.draining ? "#ffbf5e" : "#34d399"}
                          style={{ animationDelay: `${(nd.rack * 8 + nd.slot) * 90}ms` }}
                        />
                        <text className="nd-label" x={x0 + 40} y={y + 28}>
                          {nodeLabel(nd.slot)}
                        </text>
                        {nd.gpus.map((g, j) => (
                          <g key={g.gpu_device_id} transform={`translate(${x0 + 66 + j * 22} ${y + 9})`}>
                            <rect className={`gc gc-${toneOf(g, s.draining)}`} width="18" height="30" rx="3" data-state={g.state} />
                            <rect x="3" y="4" width="12" height="17" rx="1" fill={`url(#vent-${uid})`} opacity=".64" />
                            <rect x="3" y="24" width="12" height="2.5" rx="1" fill="#07101c" opacity=".55" />
                          </g>
                        ))}
                      </g>
                    );
                  })}
                </g>
              );
            })}
          </svg>
        )}
      </div>

      {counts ? (
        <div className="pgx-mono pgx-pt-legend">
          <div style={{ display: "flex", flexWrap: "wrap", gap: "14px 28px" }}>
            <span className="pgx-pt-key">
              <span className="pgx-pt-sw is-busy" />
              {t("profile.partner.legend_busy")} <b>{n(counts.busy, locale)}</b>
            </span>
            <span className="pgx-pt-key">
              <span className="pgx-pt-sw is-free" />
              {t("profile.partner.legend_free")} <b>{n(counts.free, locale)}</b>
            </span>
            <span className="pgx-pt-key">
              <span className="pgx-pt-sw is-out" />
              {t("profile.partner.legend_out")} <b>{n(counts.out, locale)}</b>
            </span>
          </div>
          <span>
            {total > counts.total
              ? t("profile.partner.partial", { shown: n(counts.total, locale), total: n(total, locale) })
              : isOwner
                ? t("profile.partner.hint_owner", { n: n(counts.total, locale) })
                : t("profile.partner.hint_visitor", { n: n(counts.total, locale) })}
          </span>
        </div>
      ) : null}

      {panel}
    </section>
  );
}

/** The owner's machines, for drain and return; null for a visitor. */
export function useOwnerHosts(isOwner: boolean, tick: number): Host[] | null {
  const [hosts, setHosts] = useState<Host[] | null>(null);
  useEffect(() => {
    if (!isOwner) return;
    let live = true;
    fetchHosts().then(
      (r) => live && setHosts(r.hosts),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [isOwner, tick]);
  return isOwner ? hosts : null;
}
