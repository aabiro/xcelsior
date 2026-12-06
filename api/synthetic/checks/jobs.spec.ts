/**
 * jobs — a launch can be planned, read back and cancelled, and the account's
 * instance list answers with only its own instances.
 *
 * A launch plan is the real first step of every launch (the console, the MCP
 * tools and the Terraform provider all start here), and creating one holds no
 * GPU, no money and no lease, so a run every ten minutes costs nothing. The
 * plan is named as test data and revoked in the same test, pass or fail.
 */
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

type Gpu = { gpu_model: string; count_available: number; price_per_hour_cad: number };
type Plan = { plan_id: string; status: string; estimate?: { hourly_burn_micros?: number } };

test("a launch plan is created at the advertised price, read back, and revoked", async ({ session }) => {
  const inventory = await json<{ gpus: Gpu[] }>(await session.anon.get("/api/v2/gpu/available"));
  const gpu = inventory.gpus.find((g) => g.count_available > 0) ?? inventory.gpus[0];
  test.skip(!gpu, "no GPU is listed at all; the inventory check reports that");

  const created = await json<Plan & { ok: boolean }>(
    await session.api.post("/api/v1/launch-plans", {
      data: { name: "synthetic-monitor-plan", gpu_model: gpu.gpu_model, num_gpus: 1 },
    }),
  );
  try {
    expect(created.plan_id, "no plan id").toBeTruthy();
    expect(created.status, "a new plan should wait for approval").toBe("quoted");
    // The quote is the price the inventory advertises, to the micro.
    expect(created.estimate?.hourly_burn_micros, `${gpu.gpu_model} quoted price`).toBe(
      Math.round(gpu.price_per_hour_cad * 1_000_000),
    );

    const read = await json<{ plan: Plan }>(await session.api.get(`/api/v1/launch-plans/${created.plan_id}`));
    expect(read.plan.plan_id).toBe(created.plan_id);
    expect(read.plan.status).toBe("quoted");
  } finally {
    const revoked = await json<{ plan: Plan }>(
      await session.api.post(`/api/v1/launch-plans/${created.plan_id}/revoke`, {
        data: { reason: "synthetic monitor cleanup" },
      }),
    );
    expect(revoked.plan.status, "the test plan was not revoked").toBe("revoked");
  }
});

test("the instance list answers, and holds only this account's instances", async ({ session }) => {
  const body = await json<{ instances: Array<{ job_id: string; owner: string }> }>(await session.api.get("/instances"));
  expect(Array.isArray(body.instances), "no instances array").toBe(true);
  const foreign = body.instances.filter((i) => i.owner !== session.customerId).map((i) => i.job_id);
  expectNone(foreign, "instances owned by another account are listed");
});

test("the scheduler can place every GPU the inventory offers", async ({ session }) => {
  // The marketplace and the scheduler read capacity separately. When they
  // disagree, customers are shown a GPU and every launch of it fails.
  const inventory = await json<{ gpus: Gpu[] }>(await session.anon.get("/api/v2/gpu/available"));
  const offered = inventory.gpus.filter((g) => g.count_available > 0);
  test.skip(!offered.length, "no GPU is on offer; the inventory check reports that");
  const unplaceable: string[] = [];
  for (const gpu of offered) {
    const sim = await json<{ ok: boolean; availability?: { feasible: boolean; eligible_hosts: number; reason: string | null } }>(
      await session.api.post("/api/v1/placements/simulate", {
        data: { name: "synthetic-monitor-placement", gpu_model: gpu.gpu_model, num_gpus: 1 },
      }),
    );
    const a = sim.availability;
    if (!a?.feasible || !(a.eligible_hosts > 0)) {
      unplaceable.push(`${gpu.gpu_model}: ${a?.reason ?? "no availability"} (${a?.eligible_hosts ?? 0} eligible hosts)`);
    }
  }
  expectNone(unplaceable, "GPUs on offer that the scheduler cannot place");
});
