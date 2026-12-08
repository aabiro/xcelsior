/**
 * The plan card tells the chat when the user approves.
 *
 * In ChatGPT the user approved on xcelsior.ca and then nothing happened: the
 * plan page waited for the agent to start the instance, the agent waited for
 * the user to write back, and the user went round the approval page again.
 * ChatGPT has no hooks and no link prompt. The card is an MCP App shown with
 * the plan: it opens the page in a new tab, watches the plan, and writes the
 * user's decision into the chat so the agent carries on.
 *
 * These cases run the card's real script against a fake host.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import type { XcelsiorApiClient } from "../../src/client/api.js";
import { createMcpServer } from "../../src/server.js";
import { PLAN_APP_MIME, PLAN_APP_SCRIPT, PLAN_APP_URI, planAppHtml } from "../../src/lib/plan-app.js";

const PLAN_ID = "plan_7f3c";
const URL_ = `https://xcelsior.ca/dashboard/launch-plans/${PLAN_ID}`;
const PREVIEW = {
  preview: true,
  plan_id: PLAN_ID,
  status: "awaiting_approval",
  approval_required: true,
  approval_url: URL_,
  expires_at: new Date(Date.now() + 60 * 60_000).toISOString(),
  canonical_spec: { gpu_model: "RTX 2060", num_gpus: 1, pricing_mode: "spot" },
  spending_limit: { amount: "CA$0.0053", approx_minutes: 10, hourly_rate: "CA$0.032/hr" },
};

describe("the server offers the card", () => {
  it("serves it as an MCP App and attaches it to the tools that prepare launches", async () => {
    const server = createMcpServer({} as XcelsiorApiClient);
    const client = new Client({ name: "card-test", version: "1" });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);

    const { resources } = await client.listResources();
    expect(resources.find((r) => r.uri === PLAN_APP_URI)?.mimeType).toBe(PLAN_APP_MIME);
    const read = await client.readResource({ uri: PLAN_APP_URI });
    const html = (read.contents[0] as { text: string }).text;
    expect(read.contents[0].mimeType).toBe("text/html;profile=mcp-app");
    expect(html).toBe(planAppHtml());
    // Nothing loaded from elsewhere: the host's default policy blocks it.
    expect(html).not.toMatch(/<script[^>]+src=|<link[^>]+href=|https?:\/\/(?!xcelsior)/);

    const { tools } = await client.listTools();
    const byName = new Map(tools.map((t) => [t.name, t]));
    for (const name of ["create_instance", "schedule_under_budget", "run_training_job"]) {
      expect(byName.get(name)?._meta).toMatchObject({
        ui: { resourceUri: PLAN_APP_URI },
        "openai/outputTemplate": PLAN_APP_URI,
      });
    }
    // The card calls this one itself.
    expect(byName.get("get_mcp_action_status")?._meta).toMatchObject({
      ui: { visibility: ["model", "app"] },
      "openai/widgetAccessible": true,
    });
    // A tool that reads data shows no card.
    expect(byName.get("list_instances")?._meta?.ui).toBeUndefined();
    await client.close();
  });
});

// ── The card's script against a fake host ─────────────────────────────────

type Message = { jsonrpc: "2.0"; id?: number; method?: string; params?: any; result?: any };
type Element = {
  hidden: boolean;
  textContent: string;
  className: string;
  listeners: Record<string, () => void>;
  addEventListener(type: string, fn: () => void): void;
};

function element(): Element {
  return {
    hidden: false,
    textContent: "",
    className: "",
    listeners: {},
    addEventListener(type, fn) {
      this.listeners[type] = fn;
    },
  };
}

interface Host {
  /** What the card sent the host. */
  sent: Message[];
  /** Answer the card's get_mcp_action_status calls, in order. */
  statuses: Array<Record<string, unknown>>;
  elements: Record<string, Element>;
  opened: string[];
  deliver(message: Message): void;
  storage: Map<string, string>;
}

/**
 * Run the card. `bridge` answers ui/initialize like an MCP Apps host; without
 * it only `openai` (ChatGPT's window.openai) is there.
 */
function mountCard(opts: { bridge: boolean; openai?: Record<string, unknown> }): Host {
  const elements: Record<string, Element> = {};
  for (const id of ["card", "pill", "title", "facts", "note", "open", "status"]) elements[id] = element();
  elements.card.hidden = true;
  const listeners: Array<(event: { source: unknown; data: unknown }) => void> = [];
  const host: Host = {
    sent: [],
    statuses: [],
    elements,
    opened: [],
    storage: new Map(),
    deliver(message) {
      for (const fn of listeners) fn({ source: parent, data: message });
    },
  };
  const parent = {
    postMessage(message: Message) {
      host.sent.push(message);
      if (!opts.bridge || message.id === undefined) return;
      const reply = (result: unknown) =>
        queueMicrotask(() => host.deliver({ jsonrpc: "2.0", id: message.id, result }));
      if (message.method === "ui/initialize") reply({ protocolVersion: "2026-01-26", hostContext: { theme: "dark" } });
      else if (message.method === "tools/call") reply(host.statuses.shift() ?? { structuredContent: { plan: { status: "awaiting_approval" } } });
      else reply({});
    },
  };
  const window = {
    parent,
    openai: opts.openai,
    addEventListener(type: string, fn: (event: { source: unknown; data: unknown }) => void) {
      if (type === "message") listeners.push(fn);
    },
    open(url: string) {
      host.opened.push(url);
    },
    localStorage: {
      getItem: (k: string) => host.storage.get(k) ?? null,
      setItem: (k: string, v: string) => void host.storage.set(k, v),
    },
  };
  const document = {
    getElementById: (id: string) => elements[id],
    documentElement: { scrollHeight: 180, setAttribute: vi.fn() },
  };
  new Function("window", "document", PLAN_APP_SCRIPT)(window, document);
  return host;
}

const status = (s: string, extra: Record<string, unknown> = {}) => ({ structuredContent: { plan: { plan_id: PLAN_ID, status: s, ...extra } } });
const messages = (host: Host) => host.sent.filter((m) => m.method === "ui/message");
const statusCalls = (host: Host) => host.sent.filter((m) => m.method === "tools/call");

describe("the card in an MCP Apps host (Claude, ChatGPT)", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  async function showPlan(host: Host) {
    await vi.advanceTimersByTimeAsync(0);
    host.deliver({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { content: [], structuredContent: PREVIEW } });
    await vi.advanceTimersByTimeAsync(0);
  }

  it("shows the plan with its price, then tells the chat the moment the user approves", async () => {
    const host = mountCard({ bridge: true });
    host.statuses.push(status("awaiting_approval"), status("approved"));
    await showPlan(host);
    expect(host.sent[0]).toMatchObject({ method: "ui/initialize", params: { protocolVersion: "2026-01-26" } });
    expect(host.sent.some((m) => m.method === "ui/notifications/initialized")).toBe(true);
    expect(host.elements.card.hidden).toBe(false);
    expect(host.elements.title.textContent).toBe("1 × RTX 2060 · spot");
    expect(host.elements.facts.textContent).toBe("At most CA$0.0053 · about 10 min · CA$0.032/hr");
    expect(host.elements.pill.textContent).toBe("Waiting for you");

    await vi.advanceTimersByTimeAsync(2_000);
    expect(statusCalls(host)[0].params).toEqual({ name: "get_mcp_action_status", arguments: { plan_id: PLAN_ID, wait_seconds: 25 } });
    expect(host.elements.pill.textContent).toBe("Approved");
    expect(host.elements.open.hidden).toBe(true);
    expect(messages(host)).toHaveLength(1);
    expect(messages(host)[0].params).toEqual({
      role: "user",
      content: [{ type: "text", text: `I approved Xcelsior plan ${PLAN_ID}. Go ahead and start it.` }],
    });
  });

  it("opens the approval page in a new tab through the host, not over the chat", async () => {
    const host = mountCard({ bridge: true });
    await showPlan(host);
    host.elements.open.listeners.click();
    await vi.advanceTimersByTimeAsync(0);
    expect(host.sent.find((m) => m.method === "ui/open-link")?.params).toEqual({ url: URL_ });
    expect(host.opened).toEqual([]);
  });

  it("says when the user declined, so the agent does not wait on a dead plan", async () => {
    const host = mountCard({ bridge: true });
    host.statuses.push(status("awaiting_approval"), status("revoked"));
    await showPlan(host);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(host.elements.pill.textContent).toBe("Declined");
    expect(messages(host)[0].params.content[0].text).toBe(`I declined Xcelsior plan ${PLAN_ID}.`);
  });

  it("stays quiet when shown again for a plan decided long ago", async () => {
    const host = mountCard({ bridge: true });
    host.statuses.push(status("approved", { approved_at: new Date(Date.now() - 3_600_000).toISOString() }));
    await showPlan(host);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(host.elements.pill.textContent).toBe("Approved");
    expect(messages(host)).toHaveLength(0);
  });

  it("tells the chat once, even when the host shows the card twice", async () => {
    const host = mountCard({ bridge: true });
    host.statuses.push(status("awaiting_approval"), status("approved"));
    await showPlan(host);
    host.deliver({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent: PREVIEW } });
    await vi.advanceTimersByTimeAsync(2_000);
    expect(messages(host)).toHaveLength(1);
    expect(host.storage.get(`xcelsior-plan-told:${PLAN_ID}`)).toBe("1");
  });

  it("shows nothing for a result that is not a plan", async () => {
    const host = mountCard({ bridge: true });
    await vi.advanceTimersByTimeAsync(0);
    host.deliver({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent: { ok: false, status: 422 } } });
    await vi.advanceTimersByTimeAsync(5_000);
    expect(host.elements.card.hidden).toBe(true);
    expect(statusCalls(host)).toHaveLength(0);
  });

  it("asks the user to tell their assistant when it cannot check the plan", async () => {
    const host = mountCard({ bridge: true });
    await showPlan(host);
    // Every status call fails from here on.
    host.statuses.push(...Array.from({ length: 6 }, () => ({ content: [{ type: "text", text: "Error" }] })));
    await vi.advanceTimersByTimeAsync(60_000);
    expect(host.elements.pill.textContent).toBe("Can't check");
    expect(host.elements.status.textContent).toMatch(/tell your assistant/);
    expect(messages(host)).toHaveLength(0);
  });
});

describe("the card in ChatGPT's window.openai, when the MCP Apps bridge does not answer", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("reads the plan, watches it and sends the follow-up through window.openai", async () => {
    const replies = [
      { structuredContent: { plan: { status: "awaiting_approval" } } },
      // An older ChatGPT returns the tool's text only.
      { result: `Plan ${PLAN_ID} is approved: the user approved it on the page.` },
    ];
    const openai = {
      toolOutput: PREVIEW,
      callTool: vi.fn(async () => replies.shift()),
      sendFollowUpMessage: vi.fn(async () => undefined),
      openExternal: vi.fn(),
    };
    const host = mountCard({ bridge: false, openai });
    await vi.advanceTimersByTimeAsync(3_000);
    expect(host.elements.title.textContent).toBe("1 × RTX 2060 · spot");
    host.elements.open.listeners.click();
    expect(openai.openExternal).toHaveBeenCalledWith({ href: URL_ });
    await vi.advanceTimersByTimeAsync(3_000);
    expect(openai.callTool).toHaveBeenCalledWith("get_mcp_action_status", { plan_id: PLAN_ID, wait_seconds: 25 });
    expect(openai.sendFollowUpMessage).toHaveBeenCalledWith({
      prompt: `I approved Xcelsior plan ${PLAN_ID}. Go ahead and start it.`,
    });
    expect(host.elements.pill.textContent).toBe("Approved");
  });
});
