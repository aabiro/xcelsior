/**
 * An agent waits for the approval instead of asking what the page showed, and
 * the newest chat window always gets a prompt-capable session.
 *
 * `get_mcp_action_status` with `wait_seconds` reads the plan until it leaves
 * the waiting states or the wait runs out, and says what to do next for each
 * state. The per-user cap on prompt-capable sessions used to refuse the
 * newest connection while closed chat windows held every slot for half an
 * hour, so the prompt silently stopped arriving; now the least recently used
 * idle session gives way.
 */
import { describe, expect, it, vi } from "vitest";
import { MAX_WAIT_SECONDS, planStatusSentence, waitForPlan } from "../../src/lib/plan-wait.js";
import { WAIT_IN_TURN_MINUTES } from "../../src/lib/approval-prompt.js";
import { ApprovalSessions } from "../../src/lib/approval-sessions.js";
import type { AuthUser } from "../../src/auth/bearer.js";

function clock() {
  let t = 0;
  return {
    now: () => t,
    sleep: async (ms: number) => { t += ms; },
  };
}

function api(statuses: string[]) {
  const reads: string[] = [];
  return {
    reads,
    client: {
      async get(path: string) {
        reads.push(path);
        const status = statuses[Math.min(reads.length - 1, statuses.length - 1)];
        return { ok: true, plan: { plan_id: "p1", status, action_type: "create_instance", approval_url: "https://xcelsior.ca/dashboard/launch-plans/p1" } };
      },
    },
  };
}

describe("waitForPlan", () => {
  it("returns as soon as the plan is approved, with the step that launches it", async () => {
    const { client, reads } = api(["quoted", "quoted", "approved"]);
    const c = clock();
    const result = await waitForPlan(client as never, "p1", 50, undefined, { ...c, pollMs: 2_000 });
    expect(reads).toHaveLength(3);
    expect(result.structuredContent).toMatchObject({ waited_seconds: 4 });
    expect(result.content[0].text).toMatch(/Execute it now: call create_instance with confirm:true and plan_id p1/);
  });

  it("stops at the limit and says to keep waiting, without asking the user", async () => {
    const { client, reads } = api(["quoted"]);
    const c = clock();
    const result = await waitForPlan(client as never, "p1", 999, undefined, { ...c, pollMs: 2_000 });
    expect(reads.length).toBeLessThanOrEqual(MAX_WAIT_SECONDS / 2 + 1);
    expect(result.content[0].text).toMatch(/still waiting for the user's approval/);
    expect(result.content[0].text).toMatch(/Don't ask the user what the page showed/);
  });

  // "Call it again with wait_seconds" named no number. An agent called it with
  // none, got the same answer at once and ended its turn; the owner approved
  // four minutes later and the chat stayed silent (2026-12-09).
  it("names the exact call to keep waiting, how long to keep at it, and what to say after", async () => {
    const { client } = api(["quoted"]);
    const result = await waitForPlan(client as never, "p1", 0, undefined, clock());
    const text = result.content[0].text;
    expect(text).toContain(`Call get_mcp_action_status with plan_id p1 and wait_seconds ${MAX_WAIT_SECONDS} again now`);
    expect(text).toContain(`for up to about ${WAIT_IN_TURN_MINUTES} minutes in all`);
    expect(text).toMatch(/ask the user to tell you once they have approved/);
    expect(WAIT_IN_TURN_MINUTES).toBeGreaterThanOrEqual(10);
  });

  it("reads once when no wait is asked for", async () => {
    const { client, reads } = api(["quoted"]);
    await waitForPlan(client as never, "p1", 0, undefined, clock());
    expect(reads).toHaveLength(1);
  });

  it("sends progress while it waits, when the client asked for it", async () => {
    const { client } = api(["quoted", "approved"]);
    const sendNotification = vi.fn(async () => undefined);
    const extra = { _meta: { progressToken: "t1" }, sendNotification, signal: new AbortController().signal };
    await waitForPlan(client as never, "p1", 50, extra as never, { ...clock(), pollMs: 2_000 });
    expect(sendNotification).toHaveBeenCalledWith(expect.objectContaining({
      method: "notifications/progress",
      params: expect.objectContaining({ progressToken: "t1", progress: 1 }),
    }));
  });
});

describe("planStatusSentence", () => {
  it.each([
    ["revoked", /was declined, so nothing will launch/],
    ["succeeded", /has already been executed.*Don't execute it again/],
    ["executing", /is being executed now/],
  ])("%s", (status, sentence) => {
    expect(planStatusSentence({ plan_id: "p1", status, action_type: "create_instance" }, 0)).toMatch(sentence);
  });

  it("treats a lapsed plan as expired, not as waiting", () => {
    expect(planStatusSentence({ plan_id: "p1", status: "quoted", lapsed: true }, 0)).toMatch(/expired before it was approved/);
  });
});

describe("ApprovalSessions", () => {
  const user = { subject: "u1", scopes: [] } as unknown as AuthUser;

  it("lets the newest chat window in when closed ones hold every slot", async () => {
    const sessions = new ApprovalSessions();
    const opened = [];
    for (let i = 0; i < 8; i += 1) opened.push(await sessions.open("bearer", user, "u1"));
    expect(opened.every(Boolean)).toBe(true);
    const newest = await sessions.open("bearer", user, "u1");
    expect(newest).toBeDefined();
    // The least recently used one gave way; the newest is reachable.
    expect(await sessions.find(newest!.id, "bearer", user)).toBe(newest);
    expect(await sessions.find(opened[0]!.id, "bearer", user)).toBeUndefined();
    await sessions.drain();
  });

  it("refuses only when every session is in the middle of a request", async () => {
    const sessions = new ApprovalSessions();
    for (let i = 0; i < 8; i += 1) {
      const s = await sessions.open("bearer", user, "u1");
      s!.active = 1;
    }
    expect(await sessions.open("bearer", user, "u1")).toBeUndefined();
    await sessions.drain();
  });
});
