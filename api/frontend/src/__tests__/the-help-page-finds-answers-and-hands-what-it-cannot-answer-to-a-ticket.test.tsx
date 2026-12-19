import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import en from "@/lib/i18n/en";
import enPublic from "@/lib/i18n/en-public";
import { withMcpToolCount } from "@/lib/mcp-tool-count";
import type { HelpIssue, HostIssueHelp } from "@/lib/support-api";
import { FaqContent } from "@/app/(marketing)/faq/content";

const dictionary = en as Record<string, string>;
const help = vi.hoisted(() => ({ fetch: vi.fn() }));
const auth = vi.hoisted(() => ({ state: { user: null as { user_id: string } | null, loading: false } }));
const asked = vi.hoisted(() => new Set<string>());

vi.mock("@/lib/auth", () => ({ useAuth: () => auth.state }));
vi.mock("@/lib/locale", () => {
  const t = (key: string, vars?: Record<string, string | number>) => {
    asked.add(key);
    let text = withMcpToolCount(dictionary[key] ?? key);
    for (const [name, value] of Object.entries(vars ?? {})) text = text.replaceAll(`{${name}}`, String(value));
    return text;
  };
  return { useLocale: () => ({ t, locale: "en" }) };
});
vi.mock("@/lib/support-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/support-api")>()),
  fetchHostIssueHelp: help.fetch,
}));

function issue(code: string, title: string, overrides: Partial<HelpIssue> = {}): HelpIssue {
  return {
    code,
    layer: null,
    who: "you",
    who_label: "Your move",
    fix_on: "machine",
    action: "check_again",
    action_label: "Check again now",
    severity: "blocking",
    title,
    short: title,
    plain: `${title}: what happened, in words true for any machine.`,
    steps: ["Read what the panel says.", "Fix it, then check again."],
    facts: [],
    commands: ["sudo systemctl status xcelsior-worker"],
    anchor: `issue-${code.replace(/_/g, "-")}`,
    docs_url: `https://xcelsior.ca/faq#issue-${code.replace(/_/g, "-")}`,
    support_email: "support@xcelsior.ca",
    ...overrides,
  };
}

const HELP: HostIssueHelp = {
  issues: [
    issue("network_quality", "The network test did not pass"),
    issue("offline", "The machine stopped reporting", { who: "wait", who_label: "Wait" }),
  ],
  layers: [],
  who_labels: {},
};

function search(query: string) {
  fireEvent.change(screen.getByLabelText(dictionary["faq.search_label"]), { target: { value: query } });
}

beforeEach(() => {
  auth.state = { user: null, loading: false };
  help.fetch.mockReset();
  help.fetch.mockResolvedValue(HELP);
  window.history.replaceState(null, "", "/faq");
});

describe("the help page", () => {
  it("answers the questions hosts ask, by topic, with every answer folded until asked", async () => {
    render(<FaqContent />);
    const gpus = screen.getByRole("button", { name: dictionary["faq.q_how_many"] });
    expect(gpus.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(gpus);
    expect(gpus.getAttribute("aria-expanded")).toBe("true");
    for (const key of ["faq.q_connect", "faq.q_payout_often", "faq.q_paused", "faq.q_keep", "faq.q_rent_refund"]) {
      expect(screen.getByRole("button", { name: dictionary[key] })).toBeTruthy();
    }
    expect(screen.queryByText(/\{[A-Za-z]+\}/)).toBeNull();
  });

  it("shows a section for every problem a machine can report, read from the API, with its steps and commands", async () => {
    render(<FaqContent />);
    expect(help.fetch).toHaveBeenCalledWith("en");
    const section = await screen.findByRole("button", { name: "The network test did not pass" });
    const item = section.closest("li") as HTMLElement;
    expect(item.id).toBe("issue-network-quality");
    fireEvent.click(section);
    expect(within(item).getByText("Read what the panel says.")).toBeTruthy();
    expect(within(item).getAllByText(/systemctl/).length).toBeGreaterThan(0);
    expect(within(item).getByText("Your move")).toBeTruthy();
  });

  it("says when the troubleshooting guide could not load, and loads it again on request", async () => {
    help.fetch.mockRejectedValueOnce(new Error("offline"));
    render(<FaqContent />);
    const retry = await screen.findByRole("button", { name: dictionary["faq.issues_retry"] });
    fireEvent.click(retry);
    expect(await screen.findByRole("button", { name: "The machine stopped reporting" })).toBeTruthy();
    expect(help.fetch).toHaveBeenCalledTimes(2);
  });

  it("filters answers as someone types, ignoring accents, and opens what it found", async () => {
    render(<FaqContent />);
    await screen.findByRole("button", { name: "The network test did not pass" });
    search("NÉTWORK test");
    const found = screen.getByRole("button", { name: "The network test did not pass" });
    expect(found.getAttribute("aria-expanded")).toBe("true");
    expect(screen.queryByRole("button", { name: "The machine stopped reporting" })).toBeNull();
    expect(screen.queryByRole("button", { name: dictionary["faq.q_delete"] })).toBeNull();
    expect(document.querySelectorAll("mark.faq-mark").length).toBeGreaterThan(0);
  });

  it("hands a search with no answer to the ticket form, which asks a signed-out visitor to sign in", async () => {
    render(<FaqContent />);
    await screen.findByRole("button", { name: "The network test did not pass" });
    search("zzqx");
    const cta = screen.getByRole("link", { name: dictionary["faq.no_results_cta"] });
    expect(cta.getAttribute("href")).toBe("#ask");
    const ask = document.getElementById("ask") as HTMLElement;
    const signIn = within(ask).getByRole("link", { name: dictionary["faq.ask_sign_in"] });
    expect(signIn.getAttribute("href")).toBe(`/login?redirect=${encodeURIComponent("/faq#ask")}`);
    expect(within(ask).getByRole("link", { name: dictionary["faq.ask_email_action"] })).toBeTruthy();
  });

  it("opens the AI chat from the ask section", () => {
    const opened = vi.fn();
    window.addEventListener("open-chat-widget", opened);
    render(<FaqContent />);
    fireEvent.click(screen.getByRole("button", { name: dictionary["faq.ask_chat_action"] }));
    expect(opened).toHaveBeenCalledTimes(1);
    window.removeEventListener("open-chat-widget", opened);
  });

  it("opens the answer a link points at, once the guide that holds it has loaded", async () => {
    window.history.replaceState(null, "", "/faq#issue-offline");
    render(<FaqContent />);
    await act(async () => {
      await new Promise((resolve) => requestAnimationFrame(() => resolve(null)));
    });
    const offline = await screen.findByRole("button", { name: "The machine stopped reporting" });
    await waitFor(() => expect(offline.getAttribute("aria-expanded")).toBe("true"));
  });

  it("uses only words the public dictionary ships, signed in or out, so French never falls back", async () => {
    asked.clear();
    const signedOut = render(<FaqContent />);
    await screen.findByRole("button", { name: "The network test did not pass" });
    signedOut.unmount();
    auth.state = { user: { user_id: "u1" }, loading: false };
    render(<FaqContent />);
    await screen.findByRole("link", { name: dictionary["faq.ask_my_tickets_action"] });
    const missing = [...asked].filter((key) => !(key in enPublic));
    expect(missing).toEqual([]);
  });

  it("fills the search from ?q= so a search can be shared", async () => {
    window.history.replaceState(null, "", "/faq?q=network");
    render(<FaqContent />);
    await waitFor(() =>
      expect((screen.getByLabelText(dictionary["faq.search_label"]) as HTMLInputElement).value).toBe("network"),
    );
  });
});
