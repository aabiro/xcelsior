/**
 * The launch plan card: an MCP App shown in the chat beside a plan that needs
 * the user's approval.
 *
 * ChatGPT has no hooks and shows no link prompt, so after the user approved on
 * xcelsior.ca nothing told the agent: the plan page waited for the agent to
 * start the instance, the agent waited for the user to write back, and the
 * user went round the approval page again. The card opens the plan in a new
 * tab, watches it with get_mcp_action_status, and when the user approves or
 * declines it writes that into the chat, so the agent carries on by itself.
 *
 * It speaks the MCP Apps protocol (ui/initialize, tools/call, ui/open-link,
 * ui/message), which ChatGPT and Claude both host, and falls back to ChatGPT's
 * window.openai API. Hosts without MCP Apps ignore it and show the tool's text.
 */
export const PLAN_APP_URI = "ui://xcelsior/launch-plan-v1.html";
export const PLAN_APP_MIME = "text/html;profile=mcp-app";

/** On each tool whose result can be a plan awaiting approval. */
export const PLAN_APP_TOOL_META = {
  ui: { resourceUri: PLAN_APP_URI },
  // ChatGPT's alias for ui.resourceUri.
  "openai/outputTemplate": PLAN_APP_URI,
} as const;

/** On get_mcp_action_status, which the card calls to watch the plan. */
export const PLAN_APP_CALLABLE_META = {
  ui: { visibility: ["model", "app"] },
  "openai/widgetAccessible": true,
} as const;

/** The card loads nothing from outside itself and calls no other origin. */
export const PLAN_APP_RESOURCE_META = {
  ui: { prefersBorder: true, csp: { connectDomains: [], resourceDomains: [] } },
} as const;

/**
 * The card's script. Kept as a function body over (window, document) so the
 * tests run it against a fake host without a browser.
 */
export const PLAN_APP_SCRIPT = String.raw`
const WAITING = new Set(["quoted", "awaiting_approval"]);
const MOUNTED_AT = Date.now();
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let mode = "none";
let nextId = 1;
const pending = new Map();
let plan = null;

function post(message) { window.parent.postMessage(message, "*"); }
function request(method, params, timeoutMs) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    post({ jsonrpc: "2.0", id, method, params });
    setTimeout(() => {
      if (pending.has(id)) { pending.delete(id); reject(new Error("timeout")); }
    }, timeoutMs);
  });
}

window.addEventListener("message", (event) => {
  if (event.source !== window.parent) return;
  const msg = event.data;
  if (!msg || msg.jsonrpc !== "2.0") return;
  if (msg.id !== undefined && !msg.method && pending.has(msg.id)) {
    const waiter = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) waiter.reject(new Error(msg.error.message || "error"));
    else waiter.resolve(msg.result);
    return;
  }
  if (msg.method === "ui/notifications/tool-result") render(msg.params);
  else if (msg.method === "ui/notifications/host-context-changed") applyTheme(msg.params && msg.params.theme);
  if (msg.id !== undefined && msg.method) post({ jsonrpc: "2.0", id: msg.id, result: {} });
});

function applyTheme(theme) {
  if (theme === "light" || theme === "dark") document.documentElement.setAttribute("data-theme", theme);
}

function resize() {
  const height = Math.ceil(document.documentElement.scrollHeight || 0);
  if (mode === "bridge") post({ jsonrpc: "2.0", method: "ui/notifications/size-changed", params: { width: 0, height } });
  else if (mode === "openai" && window.openai && window.openai.notifyIntrinsicHeight) window.openai.notifyIntrinsicHeight(height);
}

function callTool(name, args) {
  if (mode === "bridge") return request("tools/call", { name, arguments: args }, 75000);
  if (mode === "openai") return window.openai.callTool(name, args);
  return Promise.reject(new Error("no host"));
}

async function openLink(url) {
  try {
    if (mode === "bridge") { await request("ui/open-link", { url }, 5000); return; }
    if (mode === "openai" && window.openai.openExternal) { window.openai.openExternal({ href: url }); return; }
  } catch (error) { /* fall through to a plain new tab */ }
  window.open(url, "_blank", "noopener");
}

async function tell(text) {
  if (mode === "bridge") await request("ui/message", { role: "user", content: [{ type: "text", text }] }, 10000);
  else if (mode === "openai" && window.openai.sendFollowUpMessage) await window.openai.sendFollowUpMessage({ prompt: text });
  else throw new Error("no host");
}

function told(planId) {
  try { return window.localStorage.getItem("xcelsior-plan-told:" + planId) === "1"; } catch (error) { return false; }
}
function markTold(planId) {
  try { window.localStorage.setItem("xcelsior-plan-told:" + planId, "1"); } catch (error) { /* in-memory only */ }
}

function textOf(result) {
  if (!result) return "";
  if (typeof result.result === "string") return result.result;
  const blocks = Array.isArray(result.content) ? result.content : [];
  return blocks.map((block) => (block && typeof block.text === "string" ? block.text : "")).join("\n");
}

function readStatus(result) {
  const data = result && typeof result === "object" ? (result.structuredContent || result) : null;
  const record = data && data.plan && typeof data.plan === "object" ? data.plan : data;
  if (record && typeof record.status === "string" && record.status) {
    const lapsed = record.lapsed === true && (WAITING.has(record.status) || record.status === "approved");
    return { status: lapsed ? "expired" : record.status, record };
  }
  const text = textOf(result);
  if (/ is approved/.test(text)) return { status: "approved", record: null };
  if (/still waiting/.test(text)) return { status: "awaiting_approval", record: null };
  if (/was declined/.test(text)) return { status: "revoked", record: null };
  if (/expired/.test(text)) return { status: "expired", record: null };
  if (/already been executed/.test(text)) return { status: "succeeded", record: null };
  if (/being executed/.test(text)) return { status: "executing", record: null };
  return { status: "unknown", record: null };
}

function decidedRecently(record) {
  const raw = record && (record.approved_at || record.revoked_at);
  if (!raw) return false;
  const at = typeof raw === "number" ? raw * 1000 : Date.parse(raw);
  return Number.isFinite(at) && at >= MOUNTED_AT - 120000;
}

function minutesPhrase(minutes) {
  const m = Number(minutes);
  if (!Number.isFinite(m) || m <= 0) return "";
  if (m < 90) return "about " + Math.round(m) + " min";
  return "about " + (Math.round((m / 60) * 10) / 10) + " h";
}

function clock(iso) {
  const at = Date.parse(iso);
  if (!Number.isFinite(at)) return "";
  return new Date(at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

const STATES = {
  paused: ["off", "Paused", "Your assistant stopped waiting. Check the plan in Xcelsior."],
  submitted: ["ok", "Submitted", "Xcelsior received this launch. Check its progress here or in your dashboard."],
  waiting: ["wait", "Waiting for you", "Approve or decline on the page. This card tells your assistant the moment you do."],
  approved: ["ok", "Approved", "Approved. Your assistant is starting it now."],
  executing: ["ok", "Starting", "Your assistant is starting it."],
  succeeded: ["ok", "Started", "It has been started."],
  revoked: ["off", "Declined", "Declined. Nothing will launch, and nothing was charged."],
  expired: ["off", "Expired", "This plan expired before it was approved. Nothing was charged."],
  unreachable: ["off", "Can't check", "This card can't check the plan from here. Once you've approved, tell your assistant."],
  stale: ["off", "Still waiting", "Still waiting for your approval. Once you've approved, tell your assistant."],
  told_failed: ["ok", "Approved", "Approved. Tell your assistant to go ahead: this chat app didn't let the card do it."],
  signin: ["wait", "Approve in the Xcelsior window", "Your assistant opens an Xcelsior window to approve or decline this, then carries on."],
};

function setState(name, detail) {
  const [tone, pill, line] = STATES[name] || STATES.waiting;
  $("pill").className = "pill " + tone;
  $("pill").textContent = pill;
  const resume = plan && plan.locked && ["unreachable", "stale", "told_failed"].includes(name)
    ? "Check this plan in Xcelsior. Your assistant can read its status when you resume."
    : line;
  $("status").textContent = detail || resume;
  $("open").hidden = name !== "waiting";
  resize();
}

function showPlan(data) {
  const spec = data.canonical_spec || {};
  const count = Number(spec.num_gpus) || 1;
  const gpu = spec.gpu_model || "GPU";
  const limit = data.spending_limit || {};
  $("title").textContent = data.action_type === "create_image_sweep"
    ? String(data.members) + " instances from one image" : count + " × " + gpu;
  const amount = limit.total_amount || limit.amount;
  const facts = [amount ? "At most " + amount : "", minutesPhrase(limit.approx_minutes), limit.hourly_rate || ""];
  $("facts").textContent = facts.filter(Boolean).join(" · ");
  const until = clock(data.expires_at);
  $("note").textContent = (limit.amount ? "It stops itself at that limit. " : "") + (until ? "The approval works until " + until + "." : "");
  $("card").hidden = false;
  // The host can hand over the same result twice; the watch already running
  // keeps going rather than restarting.
  if (plan && plan.id === String(data.plan_id)) return;
  const locked = data.unlock_required === true;
  plan = { id: String(data.plan_id), url: String(data.approval_url), expiresAt: Date.parse(data.expires_at) || null, locked };
  if (data.launch_paused === true) { setState("paused"); return; }
  if (locked && ["revoked", "expired", "failed"].includes(data.status)) {
    setState(data.status === "failed" ? "unreachable" : data.status);
    return;
  }
  if (data.approval_required === false) {
    setState("approved", locked ? "Launch unlocked." : "No approval needed: your assistant is starting it.");
    return;
  }
  // ChatGPT asks in its own sign-in window and carries on from there, so the
  // card neither offers the page nor tells the chat (approval-step-up.ts).
  if (data.approval_in_sign_in === true) {
    setState("signin", locked ? "Enter your saved launch passphrase in the Xcelsior window." : undefined);
    return;
  }
  $("open").textContent = locked ? "Unlock on Xcelsior" : "Open the approval page";
  setState("waiting", locked ? "Unlock this launch on Xcelsior. It will start automatically, even if you close this chat." : undefined);
  if (locked && data.approval_prompt && data.approval_prompt.action === "accept") $("open").hidden = true;
  watch();
}

function showStarted(jobId) {
  $("title").textContent = "Instance " + jobId;
  $("facts").textContent = "";
  $("note").textContent = "";
  $("card").hidden = false;
  setState("succeeded", "Started. Your assistant has its SSH details once it is ready.");
}

function render(raw) {
  const data = raw && raw.structuredContent ? raw.structuredContent : raw;
  if (!data || typeof data !== "object") return;
  const job = data.job_id || (data.job && data.job.job_id) || (data.terminal_watch && data.terminal_watch.job_id);
  if (data.unlock_required && ["succeeded", "executing"].includes(data.status)) {
    plan = null;
    $("card").hidden = false;
    $("title").textContent = data.action_type === "create_image_sweep" ? "Image sweep" : "GPU launch";
    $("facts").textContent = data.resulting_resource_id || "";
    $("note").textContent = "";
    setState("submitted");
  } else if (data.preview && data.plan_id && data.approval_url) showPlan(data);
  else if (typeof job === "string" && job) { plan = null; showStarted(job); }
}

async function watch() {
  const current = plan;
  let sawWaiting = false;
  const giveUpAt = Math.min(current.expiresAt ? current.expiresAt + 5000 : Infinity, MOUNTED_AT + 30 * 60000);
  let failures = 0;
  while (plan === current) {
    if (Date.now() > giveUpAt) { setState(current.expiresAt && Date.now() > current.expiresAt ? "expired" : "stale"); break; }
    let result;
    try {
      result = await callTool("get_mcp_action_status", { plan_id: current.id, wait_seconds: 25 });
    } catch (error) {
      if (plan !== current) break;
      failures += 1;
      if (failures >= 4) { setState("unreachable"); break; }
      await sleep(3000 * failures);
      continue;
    }
    const { status, record } = readStatus(result);
    if (plan !== current) break;
    if (record && record.plan_id && record.plan_id !== current.id) { setState("unreachable"); break; }
    if (WAITING.has(status)) { sawWaiting = true; failures = 0; await sleep(1000); continue; }
    if (status === "unknown") {
      failures += 1;
      if (failures >= 4) { setState("unreachable"); break; }
      await sleep(3000);
      continue;
    }
    if (current.locked && (status === "executing" || status === "succeeded")) {
      setState("submitted");
      if (!told(current.id) && (sawWaiting || decidedRecently(record))) {
        markTold(current.id);
        try { await tell("Xcelsior submitted plan " + current.id + ". Read its status and continue without submitting it again."); }
        catch { /* Progress stays visible on the submitted plan. */ }
      }
      break;
    }
    if (current.locked && status === "approved") {
      setState("stale", "Check this launch on Xcelsior. It still needs a private unlock.");
      break;
    }
    setState(status in STATES ? status : "expired");
    if ((status === "approved" || status === "revoked") && !told(current.id) && (sawWaiting || decidedRecently(record))) {
      markTold(current.id);
      const text = status === "approved"
        ? "I approved Xcelsior plan " + current.id + ". Go ahead and start it."
        : "I declined Xcelsior plan " + current.id + ".";
      try { await tell(text); } catch (error) { if (status === "approved") setState("told_failed"); }
    }
    break;
  }
}

$("open").addEventListener("click", () => { if (plan) openLink(plan.url); });

async function connect() {
  try {
    const result = await request("ui/initialize", {
      appInfo: { name: "xcelsior-launch-plan", version: "1.0.0" },
      appCapabilities: {},
      protocolVersion: "2026-01-26",
    }, 2500);
    mode = "bridge";
    applyTheme(result && result.hostContext && result.hostContext.theme);
    post({ jsonrpc: "2.0", method: "ui/notifications/initialized", params: {} });
  } catch (error) {
    if (window.openai) {
      mode = "openai";
      applyTheme(window.openai.theme);
      if (window.openai.toolOutput) render(window.openai.toolOutput);
      window.addEventListener("openai:set_globals", () => {
        if (!plan && window.openai.toolOutput) render(window.openai.toolOutput);
      });
    }
  }
}
connect();
`;

const STYLE = `
:root {
  --bg: #ffffff; --ink: #14212b; --muted: #586874; --line: #d9e1e6;
  --accent: #0b63c4; --accent-ink: #ffffff;
  --ok: #1d6f39; --ok-bg: #e2f2e7; --wait: #7d5200; --wait-bg: #fbefd6; --off: #4f5f6b; --off-bg: #edf1f3;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #1a2228; --ink: #e5ecf0; --muted: #9aabb6; --line: #2d3b45;
    --accent: #5aa2f0; --accent-ink: #0d1a26;
    --ok: #82d69d; --ok-bg: #173323; --wait: #f0c46c; --wait-bg: #3a2c10; --off: #a9b6bf; --off-bg: #26323a;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #1a2228; --ink: #e5ecf0; --muted: #9aabb6; --line: #2d3b45;
  --accent: #5aa2f0; --accent-ink: #0d1a26;
  --ok: #82d69d; --ok-bg: #173323; --wait: #f0c46c; --wait-bg: #3a2c10; --off: #a9b6bf; --off-bg: #26323a;
  color-scheme: dark;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); }
body { font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.card { padding: 16px 18px; display: flex; flex-direction: column; gap: 8px; }
.top { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
.brand { font: 600 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
.pill { font-size: 12px; line-height: 1; padding: 5px 9px; border-radius: 999px; white-space: nowrap; }
.pill.wait { color: var(--wait); background: var(--wait-bg); }
.pill.ok { color: var(--ok); background: var(--ok-bg); }
.pill.off { color: var(--off); background: var(--off-bg); }
h1 { margin: 2px 0 0; font-size: 18px; line-height: 1.3; }
p { margin: 0; }
.facts { font-variant-numeric: tabular-nums; }
.note, .status { color: var(--muted); font-size: 13px; }
.status { border-top: 1px solid var(--line); padding-top: 10px; margin-top: 4px; }
button { align-self: flex-start; margin-top: 6px; font: 600 14px/1 inherit; font-family: inherit; color: var(--accent-ink); background: var(--accent); border: 0; border-radius: 8px; padding: 10px 14px; cursor: pointer; }
button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
[hidden] { display: none !important; }
`;

/** The card as one HTML document: no outside scripts, styles or requests. */
export function planAppHtml(): string {
  return (
    "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">" +
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">" +
    `<title>Xcelsior launch plan</title><style>${STYLE}</style></head><body>` +
    "<section class=\"card\" id=\"card\" hidden aria-labelledby=\"title\">" +
    "<div class=\"top\"><span class=\"brand\">Xcelsior · launch plan</span><span id=\"pill\" class=\"pill\"></span></div>" +
    "<h1 id=\"title\"></h1><p id=\"facts\" class=\"facts\"></p><p id=\"note\" class=\"note\"></p>" +
    "<button id=\"open\" type=\"button\">Open the approval page</button>" +
    "<p id=\"status\" class=\"status\" role=\"status\" aria-live=\"polite\"></p>" +
    `</section><script>(function (window, document) {${PLAN_APP_SCRIPT}})(window, document);</script>` +
    "</body></html>"
  );
}
