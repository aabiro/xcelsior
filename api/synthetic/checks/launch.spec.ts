/**
 * launch — a customer's GPU instance really starts, sees its GPU, answers SSH,
 * stops, and is billed for exactly the time it ran.
 *
 * Every other check stops at the quote. This one goes through the whole
 * product: the test account plans a launch the way an agent does (through a
 * launch plan, with a ten-minute spending limit, from the console's quick-start
 * template SYNTHETIC_LAUNCH_TEMPLATE, default "ubuntu"), approves it as the person,
 * executes it, waits for it to run, reads the GPU its container sees from the
 * instance's own boot log, opens a TCP connection to its SSH port on the
 * gateway and expects an SSH banner, terminates it, and reads its receipt:
 * reconciled, charged, and no more than the limit.
 *
 * It costs money and holds a provider's real GPU for a couple of minutes, so
 * it runs only when SYNTHETIC_LAUNCH_GPU names the GPU model to use (a
 * repository variable; unset, the check skips and says so), and only every
 * SYNTHETIC_LAUNCH_EVERY_HOURS hours (default 6), in the first half of the
 * hour, unless SYNTHETIC_CANARY_NOW=1 (a run started by hand). The spending
 * limit is the backstop: if this run dies, the platform stops the instance at
 * ten minutes. An instance an earlier run left behind is terminated first.
 */
import { Socket } from "node:net";
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

const PREFIX = "synthetic-canary-launch-";
const GPU = (process.env.SYNTHETIC_LAUNCH_GPU ?? "").trim();
const EVERY_HOURS = Math.max(1, Number(process.env.SYNTHETIC_LAUNCH_EVERY_HOURS || 6));
const LIMIT_MINUTES = 10;
const SSH_HOST = process.env.SYNTHETIC_SSH_HOST || "connect.xcelsior.ca";
const TEMPLATE = (process.env.SYNTHETIC_LAUNCH_TEMPLATE || "ubuntu").trim();
const ENDED = new Set(["terminated", "completed", "failed", "cancelled", "preempted"]);

type Instance = {
  job_id: string;
  name?: string;
  status: string;
  error_message?: string;
  ssh_port?: number;
  submitted_at?: number;
};
type Receipt = {
  final: boolean;
  reconciled: boolean;
  total_micros: number;
  wallet_debit_micros: number;
  cycles_charged_micros: number;
  billed_seconds: number;
  rate_micros_per_hour: number | null;
};

function due(now = new Date()): boolean {
  if (process.env.SYNTHETIC_CANARY_NOW === "1" || process.env.SYNTHETIC_LAUNCH_NOW === "1") return true;
  return now.getUTCHours() % EVERY_HOURS === 0 && now.getUTCMinutes() < 30;
}

/** The first line the SSH server sends, or why there was none. */
function sshBanner(host: string, port: number, timeoutMs = 15_000): Promise<string> {
  return new Promise((resolve) => {
    const socket = new Socket();
    let settled = false;
    const finish = (text: string) => {
      if (settled) return;
      settled = true;
      socket.destroy();
      resolve(text);
    };
    socket.setTimeout(timeoutMs, () => finish("no answer (timed out)"));
    socket.once("error", (err) => finish(`no answer (${err.message})`));
    socket.once("data", (data) => finish(data.toString("utf8").split("\n")[0].trim()));
    socket.connect(port, host);
  });
}

test("an instance launched through a plan runs, sees its GPU, answers SSH, and is billed for what it ran", async ({ session }) => {
  test.skip(!GPU, "no GPU is named for the launch canary (SYNTHETIC_LAUNCH_GPU): it spends money and holds a provider's GPU, so it is switched on by hand");
  test.skip(!due(), `the launch canary runs every ${EVERY_HOURS} h, in the first half of the hour`);
  test.setTimeout(20 * 60_000);

  // The janitor: an instance an earlier run left running.
  const listed = await json<{ instances: Instance[] }>(await session.api.get("/instances"), 200, "the instance list");
  const leftover = listed.instances.filter((i) => (i.name ?? "").startsWith(PREFIX) && !ENDED.has(i.status));
  const unremoved: string[] = [];
  for (const i of leftover) {
    const res = await session.api.post(`/instances/${i.job_id}/terminate`);
    if (res.status() >= 300 && res.status() !== 400) unremoved.push(`${i.job_id} (${i.status}) → ${res.status()}`);
  }
  expectNone(unremoved, "instances an earlier canary left running could not be terminated");

  // The image a customer starting from the console's quick-start template gets.
  const templates = await json<{ templates: Array<{ id: string; image: string }> }>(
    await session.api.get("/api/images/templates"),
    200,
    "the launch templates",
  );
  const template = templates.templates.find((t) => t.id === TEMPLATE);
  expect(template?.image, `the quick-start template "${TEMPLATE}" is not offered`).toBeTruthy();

  const plan = await json<{ plan_id: string; status: string }>(
    await session.api.post("/api/v1/launch-plans", {
      data: {
        name: `${PREFIX}${Date.now()}`,
        gpu_model: GPU,
        num_gpus: 1,
        image: template!.image,
        launch_template_id: TEMPLATE,
        max_runtime_minutes: LIMIT_MINUTES,
      },
    }),
    200,
    `planning a ${GPU} launch`,
  );
  await json(
    await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/approve`, { data: {} }),
    200,
    "approving the launch plan",
  );
  const executed = await json<{ job?: { job_id?: string } }>(
    await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/execute`, { data: { confirm: true } }),
    200,
    "executing the launch plan",
  );
  const jobId = executed.job?.job_id ?? "";
  expect(jobId, "the executed plan named no instance").toBeTruthy();

  let terminated = false;
  try {
    // Running, or the reason it is not.
    let instance: Instance = { job_id: jobId, status: "submitted" };
    const started = Date.now();
    while (Date.now() - started < 8 * 60_000) {
      instance = (await json<{ instance: Instance }>(await session.api.get(`/instance/${jobId}`), 200, "reading the instance")).instance;
      if (instance.status === "running" || ENDED.has(instance.status)) break;
      await new Promise((r) => setTimeout(r, 10_000));
    }
    if (instance.status !== "running") {
      // Why, in the instance's own words: its error, or its last error lines.
      const logs = await session.api.get(`/instances/${jobId}/logs`, { params: { limit: 50 } });
      const lines = logs.ok()
        ? ((await logs.json()).logs as Array<{ level?: string; line?: string }>)
            .filter((l) => l.level && l.level !== "info")
            .map((l) => l.line ?? "")
            .slice(-2)
        : [];
      const why = instance.error_message || lines.join(" / ") || "no reason recorded, in the job or its logs";
      const when = ENDED.has(instance.status)
        ? `ended ${instance.status} after ${Math.round((Date.now() - started) / 1000)} s`
        : `still ${instance.status} after 8 min`;
      expect(instance.status, `the ${GPU} instance ${when}: ${why}`).toBe("running");
    }

    // The GPU its container sees, from the instance's own boot log.
    let gpuLine = "";
    for (let i = 0; i < 12 && !gpuLine; i++) {
      const logs = await json<{ logs: Array<{ line?: string; message?: string } | string> }>(
        await session.api.get(`/instances/${jobId}/logs`, { params: { limit: 200 } }),
        200,
        "the instance's logs",
      );
      gpuLine =
        logs.logs.map((l) => (typeof l === "string" ? l : l.line ?? l.message ?? "")).find((l) => l.includes("[xcelsior] GPU:")) ??
        "";
      if (!gpuLine) await new Promise((r) => setTimeout(r, 5_000));
    }
    expect(gpuLine, "the instance never logged the GPU it sees").toBeTruthy();
    expect(gpuLine, "the container cannot see its GPU").not.toContain("not detected");
    expect(gpuLine, `the container sees another GPU than the ${GPU} it was sold`).toContain(GPU.replace(/^NVIDIA\s+/i, ""));

    // SSH through the gateway, on the port the API publishes.
    const port = Number(instance.ssh_port ?? 0);
    expect(port, "the running instance has no SSH port").toBeGreaterThan(0);
    const banner = await sshBanner(SSH_HOST, port);
    expect(banner, `SSH to the instance (${SSH_HOST} port ${port}) answered: ${banner}`).toMatch(/^SSH-2\.0-/);

    await json(await session.api.post(`/instances/${jobId}/terminate`), 200, "terminating the instance");
    terminated = true;
    const stopBy = Date.now() + 3 * 60_000;
    while (Date.now() < stopBy) {
      instance = (await json<{ instance: Instance }>(await session.api.get(`/instance/${jobId}`))).instance;
      if (ENDED.has(instance.status)) break;
      await new Promise((r) => setTimeout(r, 5_000));
    }
    expect(instance.status, "the terminated instance is still billed as running").toBe("terminated");

    // Billed for what it ran: reconciled, charged, and within the limit. The
    // final slice is charged by the billing loop (every five minutes), so the
    // receipt is given one full tick and a little more to reconcile.
    let receipt: Receipt | null = null;
    const billedBy = Date.now() + 7 * 60_000;
    while (Date.now() < billedBy) {
      receipt = (
        await json<{ receipt: Receipt }>(await session.api.get(`/api/instances/${jobId}/receipt`), 200, "the instance's receipt")
      ).receipt;
      if (receipt.final && receipt.reconciled) break;
      await new Promise((r) => setTimeout(r, 10_000));
    }
    expect(receipt?.final, "the receipt never closed after the instance ended").toBe(true);
    expect(
      receipt?.reconciled,
      `seven minutes after it ended, the run's meter (${receipt?.total_micros} micros), billing cycles (${receipt?.cycles_charged_micros}) and wallet debit (${receipt?.wallet_debit_micros}) disagree`,
    ).toBe(true);
    expect(receipt?.total_micros, "the run was not charged at all").toBeGreaterThan(0);
    const limit = Math.ceil(((receipt?.rate_micros_per_hour ?? 0) * LIMIT_MINUTES) / 60);
    expect(receipt?.total_micros, "the run cost more than its spending limit").toBeLessThanOrEqual(limit);
    test.info().annotations.push({
      type: "billed",
      description: `${Math.round(receipt?.billed_seconds ?? 0)} s, ${(receipt?.total_micros ?? 0) / 1e6} CAD`,
    });
  } finally {
    if (!terminated) await session.api.post(`/instances/${jobId}/terminate`);
  }
});
