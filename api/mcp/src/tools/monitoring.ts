import { z } from "zod";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { ApiError, formatApiError } from "../client/errors.js";
import { notOnThisAccount } from "../lib/preview-target.js";
import { jsonText, structuredResult } from "../lib/format.js";
import { sshConnection } from "../lib/instance-ssh.js";
import { instanceStateSentence } from "../lib/instance-state.js";
import { scopeDenial } from "../auth/denial.js";
import type { AuthUser } from "../auth/bearer.js";

const TERMINAL_PHASES = ["completed", "failed", "cancelled", "terminated", "preempted"];

function scopeDenied(tool: string, user: AuthUser | undefined) {
  const denial = scopeDenial(tool, user);
  return denial ? jsonText(denial) : null;
}

export function registerMonitoringTools(
  server: McpServer,
  client: XcelsiorApiClient,
  user?: AuthUser,
): void {
  server.registerTool(
    "watch_instance",
    {
      inputSchema: z.object({
        job_id: z.string(),
        duration_minutes: z.number().min(1).max(60).default(5),
        poll_interval_seconds: z.number().int().min(10).max(120).default(30),
        log_tail: z.number().int().min(1).max(100).default(20),
        cursor: z.string().max(512).optional(),
        return_on_phase: z.array(z.string().max(64)).max(12).default(TERMINAL_PHASES),
        wait_for_ssh: z.boolean().default(false).describe("Return as soon as the interactive SSH endpoint is ready. Requires instances:connect."),
      }),
      outputSchema: z.object({ ok: z.boolean(), job_id: z.string(), final_status: z.string(), cursor: z.string().optional() }).passthrough(),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, duration_minutes, poll_interval_seconds, log_tail, cursor, return_on_phase, wait_for_ssh }, extra) => {
      const denied = scopeDenied(wait_for_ssh ? "open_instance_access" : "watch_instance", user);
      if (denied) return denied;

      const deadline = Date.now() + duration_minutes * 60_000;
      const samples: Array<Record<string, unknown>> = [];
      const events: Array<Record<string, unknown>> = [];
      let nextCursor = cursor;
      let lastStatus = "";
      let lastTelemetry: unknown = null;
      let lastLogs: unknown = null;
      let connection: ReturnType<typeof sshConnection> = null;
      let lastInstance: Record<string, unknown> = {};
      let sshUnavailable = false;

      try {
        while (Date.now() < deadline) {
          const [instRes, telRes, logRes, eventRes] = await Promise.allSettled([
            client.get(`/instance/${encodeURIComponent(job_id)}`),
            client.get(`/api/instances/${encodeURIComponent(job_id)}/telemetry`),
            client.get(`/instances/${encodeURIComponent(job_id)}/logs`, { limit: log_tail }),
            client.get(`/api/v1/instances/${encodeURIComponent(job_id)}/events`, {
              cursor: nextCursor, limit: 100,
            }),
          ]);

          // A job that is not there, or not the caller's, will not appear by
          // waiting. Polling it for the whole window held a watch slot for up
          // to an hour and then answered ok with no status.
          if (
            instRes.status === "rejected" &&
            instRes.reason instanceof ApiError &&
            (instRes.reason.status === 404 || instRes.reason.status === 403)
          ) {
            return notOnThisAccount(`instance ${job_id}`, "list_instances");
          }

          const instance =
            instRes.status === "fulfilled"
              ? ((instRes.value as { instance?: Record<string, unknown> }).instance ||
                  (instRes.value as Record<string, unknown>))
              : { error: String(instRes.reason) };

          lastStatus = String(instance.status || "");
          lastInstance = instance;
          lastTelemetry =
            telRes.status === "fulfilled" ? telRes.value : { error: String(telRes.reason) };
          lastLogs =
            logRes.status === "fulfilled" ? logRes.value : { error: String(logRes.reason) };
          if (eventRes.status === "fulfilled") {
            const page = eventRes.value as { events?: Array<Record<string, unknown>>; next_cursor?: string };
            events.push(...(page.events ?? []));
            nextCursor = page.next_cursor ?? nextCursor;
          }

          samples.push({
            at: new Date().toISOString(),
            status: lastStatus,
            telemetry: (lastTelemetry as { telemetry?: unknown })?.telemetry ?? null,
          });
          const progressToken = extra._meta?.progressToken;
          if (progressToken !== undefined) {
            await extra.sendNotification({
              method: "notifications/progress",
              params: {
                progressToken,
                progress: Math.min(duration_minutes * 60, Math.round((Date.now() - (deadline - duration_minutes * 60_000)) / 1000)),
                total: duration_minutes * 60,
                message: lastStatus ? `Instance phase: ${lastStatus}` : "Waiting for instance state",
              },
            });
          }

          if (wait_for_ssh && lastStatus === "running") {
            const sshStatus = instance.ssh_status as { ok?: boolean } | undefined;
            sshUnavailable = instance.interactive === false || sshStatus?.ok === false;
            if (sshStatus?.ok === true && !sshUnavailable) {
              connection = sshConnection(instance.public_ssh_port, instance.host_key_fingerprint, job_id);
            }
            if (connection || sshUnavailable) break;
          } else if (return_on_phase.includes(lastStatus) || (wait_for_ssh && TERMINAL_PHASES.includes(lastStatus))) {
            break;
          }

          await abortableDelay(poll_interval_seconds * 1000, extra.signal);
        }

        const phase = `Instance ${job_id} is ${lastStatus || "unknown"}.`;
        const summary = connection
          ? `${phase} Paste this command into your terminal:\n\n\`\`\`sh\n${connection.command}\n\`\`\`\n\n` +
            (connection.host_key_fingerprint ? `Host key ${connection.host_key_fingerprint}. ` : "") +
            connection.host_key_note
          : sshUnavailable
            ? `${phase} SSH setup could not provide a working endpoint. Open the instance's terminal in the Xcelsior dashboard.`
            : wait_for_ssh && lastStatus === "running"
              ? `${phase} The public SSH endpoint is still awaiting confirmation.`
              : phase;
        // An instance that ended says why, so the agent tells the user before
        // they try a closed SSH port.
        const ended = /^(stopped|completed|failed|cancelled|terminated|preempted)$/.test(lastStatus);
        const state = ended ? instanceStateSentence({ job_id, ...lastInstance }) : null;
        return structuredResult({
          ok: true,
          job_id,
          final_status: lastStatus,
          ...(state ? { state } : {}),
          samples,
          latest_telemetry: lastTelemetry,
          latest_logs: lastLogs,
          events,
          watched_minutes: duration_minutes,
          cursor: nextCursor,
          ...(connection ? { connection } : {}),
          ...(wait_for_ssh && lastStatus === "running"
            ? { ssh_status: connection ? "ready" : sshUnavailable ? "unavailable" : "pending" }
            : {}),
        }, state ? `${summary} ${state}` : summary);
      } catch (e) {
        if (extra.signal.aborted) {
          return structuredResult({
            ok: true,
            job_id,
            final_status: lastStatus,
            watch_cancelled: true,
            instance_cancelled: false,
            message: "The watch stopped; the GPU instance was not cancelled.",
          });
        }
        return jsonText({ error: formatApiError(e) });
      }
    },
  );
}

function abortableDelay(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason);
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    function abort() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener("abort", abort, { once: true });
  });
}
