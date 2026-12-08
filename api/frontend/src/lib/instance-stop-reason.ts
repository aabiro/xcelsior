/**
 * Why an instance stopped, as an i18n key with its values, or null while it
 * runs. Mirrors the MCP's `state` sentence, so the page and the agent agree.
 */
const KNOWN = new Set(["spend_cap", "low_balance", "user", "preempted", "refusal", "idle", "host_lost"]);
const ENDED = new Set(["stopped", "completed", "failed", "cancelled", "terminated", "preempted"]);

export function stopReasonKey(instance: {
  status?: string;
  stop_reason?: unknown;
  error_message?: unknown;
  failure_reason?: unknown;
  stopped_at?: unknown;
  completed_at?: unknown;
}): { key: string; time: string; error: string } | null {
  if (!ENDED.has(String(instance.status ?? ""))) return null;
  const at = Number(instance.stopped_at ?? instance.completed_at);
  const time = Number.isFinite(at) && at > 0 ? `${new Date(at * 1000).toISOString().slice(11, 16)} UTC` : "";
  const reason = typeof instance.stop_reason === "string" ? instance.stop_reason : "";
  const text = (value: unknown) => (typeof value === "string" ? value.trim() : "");
  // A failed start often records only failure_reason ("Image pull failed").
  const error = text(instance.error_message) || text(instance.failure_reason);
  // "Ended without a recorded reason" read as nothing having gone wrong on an
  // instance that never started.
  const key = KNOWN.has(reason) ? reason : error ? "error" : instance.status === "failed" ? "failed" : "unknown";
  return { key: `dash.instances.stopped_because.${key}`, time, error };
}
