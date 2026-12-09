/**
 * Protection: the five layers around a job, outermost first, and how each one
 * reads from `profile.protection`. Only evidence the worker reported is shown;
 * nothing here is a sample value.
 */
import type { Protection, ProtectionLayer } from "@/lib/profile-api";

export const LAYER_KEYS = ["hardware", "stack", "worker", "container", "volumes"] as const;
export type LayerKey = (typeof LAYER_KEYS)[number];

/** Each layer's scale inside the outer shield, from the design. */
export const LAYER_SCALE = [1, 0.845, 0.69, 0.535, 0.38];

/** The design's shield outline at scale k, centred on (180, 205). */
export function shieldPath(k: number): string {
  const f = (n: number) => n.toFixed(1);
  const cx = 180;
  const cy = 205;
  return (
    `M${f(cx)} ${f(cy - 185 * k)}` +
    `L${f(cx + 140 * k)} ${f(cy - 135 * k)}` +
    `V${f(cy - 15 * k)}` +
    `C${f(cx + 140 * k)} ${f(cy + 85 * k)} ${f(cx + 78 * k)} ${f(cy + 145 * k)} ${f(cx)} ${f(cy + 179 * k)}` +
    `C${f(cx - 78 * k)} ${f(cy + 145 * k)} ${f(cx - 140 * k)} ${f(cy + 85 * k)} ${f(cx - 140 * k)} ${f(cy - 15 * k)}` +
    `V${f(cy - 135 * k)}Z`
  );
}

/** One fact of proof, as an i18n key and its values. */
export interface Proof {
  key: string;
  vars?: Record<string, string | number>;
}

export interface LayerView {
  key: LayerKey;
  index: number;
  status: ProtectionLayer["status"];
  checkedAt: string | null;
  proof: Proof[];
  /** What the right-hand state reads when the layer is current. */
  every: "job" | "volume" | null;
}

export interface ProtectionView {
  layers: LayerView[];
  ok: number;
  due: number;
  unknown: number;
  allOk: boolean;
  anyDue: boolean;
  checkedAt: string | null;
}

function proofOf(key: LayerKey, layer: ProtectionLayer | undefined): Proof[] {
  const ev = layer?.evidence ?? {};
  const out: Proof[] = [];
  switch (key) {
    case "hardware":
      if (typeof ev.gpus_matched === "number") out.push({ key: "profile.protection.ev_gpus", vars: { n: ev.gpus_matched } });
      break;
    case "stack":
      // a due stack leads with what is behind and what it needs
      if (layer?.status === "due" && ev.container_toolkit && ev.container_toolkit_required) {
        out.push({ key: "profile.protection.ev_toolkit", vars: { v: ev.container_toolkit } });
        out.push({ key: "profile.protection.ev_needs", vars: { v: ev.container_toolkit_required } });
        break;
      }
      if (ev.runc) out.push({ key: "profile.protection.ev_runc", vars: { v: ev.runc } });
      if (ev.container_toolkit) out.push({ key: "profile.protection.ev_toolkit", vars: { v: ev.container_toolkit } });
      if (ev.driver) out.push({ key: "profile.protection.ev_driver", vars: { v: ev.driver } });
      if (ev.docker) out.push({ key: "profile.protection.ev_docker", vars: { v: ev.docker } });
      break;
    case "worker":
      if (ev.worker_version) out.push({ key: "profile.protection.ev_worker", vars: { v: ev.worker_version } });
      if (ev.signature_valid === true) out.push({ key: "profile.protection.ev_signature_valid" });
      if (ev.signature_valid === false) out.push({ key: "profile.protection.ev_signature_invalid" });
      break;
    // how the worker runs every job and every volume (build_secure_docker_args, worker_luks_volumes)
    // stated only once the worker has checked the layer on this host
    case "container":
      if (layer?.status === "ok") out.push({ key: "profile.protection.ev_container" });
      break;
    case "volumes":
      if (layer?.status === "ok") out.push({ key: "profile.protection.ev_volumes" });
      break;
  }
  if (!out.length) out.push({ key: "profile.protection.ev_none" });
  return out;
}

export function protectionView(protection: Protection): ProtectionView {
  const byKey = new Map(protection.layers.map((l) => [l.key, l]));
  const layers = LAYER_KEYS.map((key, index): LayerView => {
    const layer = byKey.get(key);
    return {
      key,
      index,
      status: layer?.status ?? "unknown",
      checkedAt: layer?.checked_at ?? null,
      proof: proofOf(key, layer),
      every: key === "container" ? "job" : key === "volumes" ? "volume" : null,
    };
  });
  const ok = layers.filter((l) => l.status === "ok").length;
  const due = layers.filter((l) => l.status === "due").length;
  return {
    layers,
    ok,
    due,
    unknown: layers.length - ok - due,
    allOk: ok === layers.length,
    anyDue: due > 0,
    checkedAt: protection.checked_at,
  };
}
