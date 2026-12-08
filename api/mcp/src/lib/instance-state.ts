/**
 * One plain sentence about where an instance is in its life: running and when
 * it stops itself, or stopped and why.
 *
 * Users found instances stopped "with no sign of why", and tried SSH on one
 * that had already reached its limit. The raw record carries the facts
 * (status, stop_reason, stopped_at); this says them, so the agent can tell the
 * user before they hit a closed port.
 */
const STOP_REASONS: Record<string, string> = {
  spend_cap: "it reached its spending limit and stopped itself, as approved",
  low_balance: "the wallet ran too low to keep paying for it",
  user: "it was stopped on request, from the dashboard or by an agent",
  preempted: "the host took it back (it was an interruptible spot instance)",
  refusal: "the host refused to run it",
  idle: "it sat idle past its idle limit",
  host_lost: "its host went offline",
};

const ENDED = new Set(["stopped", "completed", "failed", "cancelled", "terminated", "preempted"]);

function utcClock(seconds: unknown): string | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return null;
  return `${new Date(seconds * 1000).toISOString().slice(11, 16)} UTC`;
}

export function instanceStateSentence(instance: Record<string, unknown>, budgetSentence?: string | null): string {
  const id = String(instance.job_id ?? "this instance");
  const status = String(instance.status ?? "unknown");
  if (!ENDED.has(status)) {
    const base = `Instance ${id} is ${status}.`;
    return budgetSentence ? `${base} ${budgetSentence}` : base;
  }
  const at = utcClock(instance.stopped_at ?? instance.completed_at);
  const reasonKey = typeof instance.stop_reason === "string" ? instance.stop_reason : "";
  const error = typeof instance.error_message === "string" ? instance.error_message.trim() : "";
  const why = STOP_REASONS[reasonKey]
    ?? (reasonKey ? `of ${reasonKey.replaceAll("_", " ")}` : error ? `of an error: ${error}` : null);
  return (
    `Instance ${id} is ${status}${at ? ` since ${at}` : ""}` +
    (why ? `, because ${why}.` : ". The record gives no reason; get_instance_timeline and get_instance_logs show its last steps.") +
    " Its SSH port and terminal are closed. Tell the user this before they try to connect."
  );
}
