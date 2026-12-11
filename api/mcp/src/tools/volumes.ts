import { z } from "zod";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { formatApiError } from "../client/errors.js";
import { jsonText } from "../lib/format.js";
import { notOnThisAccount, readPreviewTarget } from "../lib/preview-target.js";
import { scopeDenial } from "../auth/denial.js";
import type { AuthUser } from "../auth/bearer.js";

function scopeDenied(tool: string, user: AuthUser | undefined) {
  const denial = scopeDenial(tool, user);
  return denial ? jsonText(denial) : null;
}

/**
 * P3 — durable state.
 *
 * An instance's disk dies with the instance. A volume is the only place work
 * survives a relaunch, and until now none of it was reachable without a
 * browser: GT0 classified all twenty volume and artifact operations as `gap`.
 *
 * Two properties shape this file.
 *
 * **Destruction previews before it acts.** `detach_volume` and `delete_volume`
 * both require `confirm:true` and return a preview otherwise. The plan asks for
 * detach specifically to sit behind approval "since it can disrupt a running
 * workload" — a detach pulls the filesystem out from under a job that is
 * writing to it. Delete is worse and is treated the same way.
 *
 * **The retention clock is surfaced, because its absence is the failure.** The
 * plan's words: artifacts expire and "the retention clock should be visible to
 * the human too — it is currently invisible, which is how work gets lost".
 * `get_artifact_expiry` is that clock, and it is deliberately a read an agent
 * can perform unprompted before a user loses something.
 */
export function registerVolumeTools(
  server: McpServer,
  client: XcelsiorApiClient,
  user?: AuthUser,
): void {
  server.registerTool(
    "list_volumes",
    { inputSchema: z.object({}), annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false } },
    async () => {
      const denied = scopeDenied("list_volumes", user);
      if (denied) return denied;
      try {
        return jsonText(await client.get("/api/v2/volumes"));
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_volume",
    { inputSchema: z.object({ volume_id: z.string().min(1).max(160) }), annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false } },
    async ({ volume_id }) => {
      const denied = scopeDenied("get_volume", user);
      if (denied) return denied;
      try {
        return jsonText(await client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}`));
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "create_volume",
    {
      inputSchema: z.object({
        name: z.string().min(1).max(128),
        size_gb: z.number().int().min(1).max(2000).default(50),
        region: z.string().max(64).default("").describe("Omit for any region"),
        encrypted: z.boolean().default(true),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
    },
    async (args) => {
      const denied = scopeDenied("create_volume", user);
      if (denied) return denied;
      const { confirm, ...spec } = args;
      if (!confirm) {
        // Every check a create runs, and the price, from the server; nothing
        // is created.
        try {
          const data = (await client.post("/api/v2/volumes", { ...spec, preview: true })) as Record<string, unknown>;
          return jsonText({
            ...data,
            ok: true,
            preview: true,
            message:
              `Would create ${spec.size_gb} GB volume ${spec.name}, billed about ` +
              `$${data.estimated_monthly_cost_cad ?? "?"}/month whether or not it is attached. ` +
              "Nothing has been created. Call again with confirm:true.",
          });
        } catch (e) {
          return jsonText({ preview: true, error: formatApiError(e) });
        }
      }
      try {
        const data = (await client.post("/api/v2/volumes", spec)) as Record<string, unknown>;
        return jsonText({
          ...data,
          note:
            "Billed per GB-month from the moment it exists, whether or not it " +
            "is attached. Delete it when the data is no longer needed.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "attach_volume",
    {
      inputSchema: z.object({
        volume_id: z.string().min(1).max(160),
        // `job_id` everywhere else on this surface — sixteen tools use that
        // name and this was the only one calling the same identifier something
        // different, so a model holding ids from `list_instances` had no way to
        // know they fit here. Both are accepted for now; `instance_id` is
        // deprecated and the changelog carries its removal date, per §3's rule
        // that the old shape keeps working for the full notice period.
        job_id: z.string().min(1).max(160).optional()
          .describe("The instance to attach to, as returned by list_instances"),
        instance_id: z.string().min(1).max(160).optional()
          .describe("Deprecated alias for job_id"),
        mount_path: z
          .string()
          .regex(/^\/(workspace|mnt\/[a-zA-Z0-9._-]+|data)$/)
          .default("/workspace")
          .describe("Where it appears inside the container. The API accepts only these shapes."),
        mode: z.enum(["rw", "ro"]).default("rw"),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async (args) => {
      const denied = scopeDenied("attach_volume", user);
      if (denied) return denied;
      const target = args.job_id ?? args.instance_id;
      if (!target) {
        return jsonText({
          error: "missing_instance",
          message: "attach_volume needs job_id — the instance id from list_instances.",
        });
      }
      if (!args.confirm) {
        const volume = await readPreviewTarget(
          () => client.get(`/api/v2/volumes/${encodeURIComponent(args.volume_id)}`),
          `volume ${args.volume_id}`,
          "list_volumes",
        );
        if (!volume.found) return volume.result;
        const instance = await readPreviewTarget(
          () => client.get(`/api/v1/instances/${encodeURIComponent(target)}`),
          `instance ${target}`,
          "list_instances",
        );
        if (!instance.found) return instance.result;
        const vol = (volume.value.volume ?? volume.value) as Record<string, unknown>;
        const inst = (instance.value.instance ?? instance.value.job ?? instance.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          volume_id: args.volume_id,
          job_id: target,
          mount_path: args.mount_path,
          mode: args.mode,
          message:
            `Would attach ${vol.name ?? args.volume_id} (${vol.size_gb ?? "?"} GB) to ` +
            `${inst.name ?? target} at ${args.mount_path}, ${args.mode === "ro" ? "read-only" : "read-write"}. ` +
            "Nothing has changed. Call again with confirm:true.",
        });
      }
      try {
        const data = (await client.post(
          `/api/v2/volumes/${encodeURIComponent(args.volume_id)}/attach`,
          // The API field stays `instance_id`; only the tool's vocabulary
          // changes, so this is a rename at the surface and not a route change.
          { instance_id: target, mount_path: args.mount_path, mode: args.mode },
        )) as Record<string, unknown>;
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "detach_volume",
    {
      inputSchema: z.object({
        volume_id: z.string().min(1).max(160),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ volume_id, confirm }) => {
      const denied = scopeDenied("detach_volume", user);
      if (denied) return denied;
      if (!confirm) {
        // Preview before acting, per the plan: a detach can disrupt a running
        // workload. The preview names the instance so the user is told *what*
        // is about to lose its filesystem, not merely that something will.
        const target = await readPreviewTarget(
          () => client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}`),
          `volume ${volume_id}`,
          "list_volumes",
        );
        if (!target.found) return target.result;
        const record = (target.value.volume ?? target.value) as Record<string, unknown>;
        const attachedTo = record?.attached_instance_id ?? record?.instance_id ?? null;
        return jsonText({
          ok: true,
          preview: true,
          volume_id,
          attached_to: attachedTo,
          message:
            attachedTo
              ? `This volume is attached to ${String(attachedTo)}. Detaching pulls the ` +
                "filesystem out from under anything writing to it — unwritten data is " +
                "lost. Set confirm:true to proceed."
              : "Set confirm:true to detach. Nothing has changed.",
        });
      }
      try {
        return jsonText(
          await client.post(`/api/v2/volumes/${encodeURIComponent(volume_id)}/detach`),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "delete_volume",
    {
      inputSchema: z.object({
        volume_id: z.string().min(1).max(160),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ volume_id, confirm }) => {
      const denied = scopeDenied("delete_volume", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}`),
          `volume ${volume_id}`,
          "list_volumes",
        );
        if (!target.found) return target.result;
        const record = (target.value.volume ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          volume_id,
          name: record.name ?? null,
          size_gb: record.size_gb ?? null,
          message:
            "Deleting a volume destroys its contents. This is the tool that " +
            "loses work permanently — snapshot it first if the data matters. " +
            "Set confirm:true to proceed.",
        });
      }
      try {
        return jsonText(
          await client.delete(`/api/v2/volumes/${encodeURIComponent(volume_id)}`),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "snapshot_volume",
    {
      inputSchema: z.object({
        volume_id: z.string().min(1).max(160),
        name: z.string().max(128).optional(),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
    },
    async ({ volume_id, name, confirm }) => {
      const denied = scopeDenied("snapshot_volume", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}`),
          `volume ${volume_id}`,
          "list_volumes",
        );
        if (!target.found) return target.result;
        const vol = (target.value.volume ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          volume_id,
          size_gb: vol.size_gb ?? null,
          price_per_gb_month_cad: vol.price_per_gb_month_cad ?? null,
          message:
            `Would snapshot ${vol.name ?? volume_id} (${vol.size_gb ?? "?"} GB). The snapshot is ` +
            "stored and billed until it is deleted. Nothing has changed. Call again with confirm:true.",
        });
      }
      try {
        return jsonText(
          await client.post(
            `/api/v2/volumes/${encodeURIComponent(volume_id)}/snapshots`,
            name ? { label: name } : {},
          ),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "list_volume_snapshots",
    { inputSchema: z.object({ volume_id: z.string().min(1).max(160) }), annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false } },
    async ({ volume_id }) => {
      const denied = scopeDenied("list_volume_snapshots", user);
      if (denied) return denied;
      try {
        return jsonText(
          await client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}/snapshots`),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "restore_volume_snapshot",
    {
      inputSchema: z.object({
        volume_id: z.string().min(1).max(160),
        snapshot_id: z.string().min(1).max(160).describe("From list_volume_snapshots"),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ volume_id, snapshot_id, confirm }) => {
      const denied = scopeDenied("restore_volume_snapshot", user);
      if (denied) return denied;
      if (!confirm) {
        // Preview before acting, like detach and delete. A restore **replaces**
        // the volume's current contents, and the thing the user needs told is
        // what they are about to lose, not that something will happen. Naming
        // the snapshot's own age is what makes "restore" concrete: putting back
        // a week-old capture is a different decision from an hour-old one.
        const target = await readPreviewTarget(
          () => client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}/snapshots`),
          `volume ${volume_id}`,
          "list_volumes",
        );
        if (!target.found) return target.result;
        const snapshots = (target.value.snapshots ?? []) as Array<Record<string, unknown>>;
        const snapshot = snapshots.find(
          (s) => String(s?.snapshot_id ?? s?.id ?? "") === String(snapshot_id),
        );
        if (!snapshot) return notOnThisAccount(`snapshot ${snapshot_id} of ${volume_id}`, "list_volume_snapshots");
        return jsonText({
          ok: true,
          preview: true,
          volume_id,
          snapshot_id,
          snapshot,
          message:
            "Restoring replaces everything currently on this volume with the " +
            "contents of this snapshot. Work written since it was taken is lost " +
            "and cannot be recovered. Set confirm:true to proceed.",
        });
      }
      try {
        return jsonText(
          await client.post(
            `/api/v2/volumes/${encodeURIComponent(volume_id)}/snapshots/${encodeURIComponent(snapshot_id)}/restore`,
            {},
          ),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_artifact_expiry",
    { inputSchema: z.object({ job_id: z.string().min(1).max(160) }), annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false } },
    async ({ job_id }) => {
      const denied = scopeDenied("get_artifact_expiry", user);
      if (denied) return denied;
      try {
        const data = (await client.get(
          `/api/artifacts/${encodeURIComponent(job_id)}/expiry`,
        )) as Record<string, unknown>;
        return jsonText({
          ...data,
          note:
            "Artifacts are deleted when their retention window ends. Copy " +
            "anything that matters onto a volume, which has no clock.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );
  server.registerTool(
    "promote_artifact_to_volume",
    {
      inputSchema: z.object({
        job_id: z.string().min(1).max(160).describe("The finished run whose outputs to keep"),
        volume_id: z.string().min(1).max(160).describe("The volume to copy them onto"),
        idempotency_key: z
          .string()
          .max(160)
          .optional()
          .describe(
            "Leave this out. Omitting it is safe: the same job and the same files " +
              "resolve to the same promotion, so a retry after a timeout joins the " +
              "copy already running instead of starting a second one.",
          ),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, volume_id, idempotency_key, confirm }) => {
      const denied = scopeDenied("promote_artifact_to_volume", user);
      if (denied) return denied;
      if (!confirm) {
        const volume = await readPreviewTarget(
          () => client.get(`/api/v2/volumes/${encodeURIComponent(volume_id)}`),
          `volume ${volume_id}`,
          "list_volumes",
        );
        if (!volume.found) return volume.result;
        const instance = await readPreviewTarget(
          () => client.get(`/api/v1/instances/${encodeURIComponent(job_id)}`),
          `instance ${job_id}`,
          "list_instances",
        );
        if (!instance.found) return instance.result;
        const vol = (volume.value.volume ?? volume.value) as Record<string, unknown>;
        const inst = (instance.value.instance ?? instance.value.job ?? instance.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          job_id,
          volume_id,
          message:
            `Would copy the outputs of ${inst.name ?? job_id} onto ${vol.name ?? volume_id}, ` +
            "where they count toward the volume's billed size. Nothing has changed. " +
            "Call again with confirm:true.",
        });
      }
      try {
        const data = (await client.post(
          `/api/v2/volumes/${encodeURIComponent(volume_id)}/promotions`,
          { job_id, idempotency_key: idempotency_key ?? "" },
        )) as Record<string, unknown>;
        // §3.6: the copy is still running when this returns. The wording is the
        // mechanism — a model that says "saved" when it means "started" is the
        // failure this whole phase exists to prevent, and there is nothing else
        // in the response to stop it.
        return jsonText({
          ...data,
          status: "started",
          note:
            "The copy has STARTED and is NOT finished. Tell the user it is " +
            "running, not that their files are saved. Check " +
            "get_promotion_status with this promotion_id before saying it is " +
            "done — a large checkpoint takes minutes and the artifacts are " +
            "not safe from their retention clock until it completes.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_promotion_status",
    {
      inputSchema: z.object({
        volume_id: z.string().min(1).max(160),
        promotion_id: z.string().min(1).max(160),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ volume_id, promotion_id }) => {
      const denied = scopeDenied("get_promotion_status", user);
      if (denied) return denied;
      try {
        const data = (await client.get(
          `/api/v2/volumes/${encodeURIComponent(volume_id)}/promotions/${encodeURIComponent(promotion_id)}`,
        )) as Record<string, unknown>;
        const finished = data.state === "succeeded";
        return jsonText({
          ...data,
          note: finished
            ? "The copy finished. The files are on the volume, which has no retention clock."
            : "Still running. Do not tell the user their files are saved yet.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );
}
