import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ApiError } from "@/lib/api";
import type { SupportTicket } from "@/lib/support-api";
import { TicketForm, ticketError } from "./ticket-form";

const auth = vi.hoisted(() => ({ state: { user: null as { user_id: string } | null, loading: false } }));
const api = vi.hoisted(() => ({ createTicket: vi.fn() }));

vi.mock("@/lib/auth", () => ({ useAuth: () => auth.state }));
vi.mock("@/lib/locale", () => ({
  useLocale: () => ({
    t: (key: string, vars?: Record<string, string | number>) => (vars ? `${key}:${JSON.stringify(vars)}` : key),
    locale: "en",
  }),
}));
vi.mock("@/lib/support-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/support-api")>()),
  createTicket: api.createTicket,
}));

function ticket(overrides: Partial<SupportTicket> = {}): SupportTicket {
  return {
    ticket_id: "tkt-abc123",
    number: 42,
    category: "hosting",
    subject: "My GPU will not connect",
    status: "open",
    host_id: null,
    issue_code: null,
    created_at: 1,
    updated_at: 1,
    closed_at: null,
    ...overrides,
  };
}

function fill(subject: string, body: string) {
  fireEvent.change(screen.getByLabelText("faq.ticket_subject"), { target: { value: subject } });
  fireEvent.change(screen.getByLabelText("faq.ticket_body"), { target: { value: body } });
}

function submit() {
  fireEvent.click(screen.getByRole("button", { name: "faq.ticket_submit" }));
}

beforeEach(() => {
  auth.state = { user: { user_id: "u1" }, loading: false };
  api.createTicket.mockReset();
});

describe("the help page's ticket form", () => {
  it("asks a signed-out visitor to sign in, and brings them back to the form", () => {
    auth.state = { user: null, loading: false };
    const { container } = render(<TicketForm returnTo="/faq#ask" />);
    expect(container.querySelector('[data-state="signed-out"]')).toBeTruthy();
    const link = screen.getByRole("link", { name: "faq.ask_sign_in" });
    expect(link.getAttribute("href")).toBe(`/login?redirect=${encodeURIComponent("/faq#ask")}`);
    expect(screen.queryByLabelText("faq.ticket_subject")).toBeNull();
  });

  it("shows nothing to fill in while the session is still loading", () => {
    auth.state = { user: null, loading: true };
    const { container } = render(<TicketForm />);
    expect(container.querySelector('[aria-busy="true"]')).toBeTruthy();
    expect(screen.queryByRole("link", { name: "faq.ask_sign_in" })).toBeNull();
  });

  it("says what is missing before it sends a ticket without a subject or a message", () => {
    render(<TicketForm />);
    fill("Hi", "This is long enough.");
    submit();
    expect(screen.getByRole("alert").textContent).toBe("faq.ticket_error_subject");
    fill("My GPU will not connect", "short");
    submit();
    expect(screen.getByRole("alert").textContent).toBe("faq.ticket_error_body");
    expect(api.createTicket).not.toHaveBeenCalled();
  });

  it("sends the ticket, shows it is sending, then links to the new ticket", async () => {
    let resolve: (value: { ticket: SupportTicket }) => void = () => {};
    api.createTicket.mockReturnValue(new Promise((r) => (resolve = r)));
    const onCreated = vi.fn();
    const { container } = render(<TicketForm onCreated={onCreated} />);
    fireEvent.change(screen.getByLabelText("faq.ticket_category"), { target: { value: "billing" } });
    fill("  My GPU will not connect  ", "  The installer stopped at the driver step.  ");
    submit();
    expect(api.createTicket).toHaveBeenCalledWith({
      category: "billing",
      subject: "My GPU will not connect",
      body: "The installer stopped at the driver step.",
    });
    await waitFor(() => expect(container.querySelector('form[data-state="submitting"]')).toBeTruthy());
    expect(screen.getByRole("button", { name: "faq.ticket_submitting" })).toHaveProperty("disabled", true);

    resolve({ ticket: ticket() });
    await waitFor(() => expect(container.querySelector('[data-state="sent"]')).toBeTruthy());
    expect(screen.getByRole("status").textContent).toContain('faq.ticket_sent_title:{"number":42}');
    expect(screen.getByRole("link", { name: "faq.ticket_view" }).getAttribute("href")).toBe(
      "/dashboard/support?ticket=tkt-abc123",
    );
    expect(onCreated).toHaveBeenCalledWith(ticket());

    fireEvent.click(screen.getByRole("button", { name: "faq.ticket_another" }));
    expect((screen.getByLabelText("faq.ticket_subject") as HTMLInputElement).value).toBe("");
  });

  it("sends the machine and the issue a ticket was opened from", async () => {
    api.createTicket.mockResolvedValue({ ticket: ticket() });
    render(<TicketForm hostId="host-1" issueCode="network_quality" />);
    fill("Network test failed", "The panel says the network test failed.");
    submit();
    await waitFor(() => expect(api.createTicket).toHaveBeenCalled());
    expect(api.createTicket.mock.calls[0][0]).toMatchObject({ host_id: "host-1", issue_code: "network_quality" });
  });

  it("tells someone who reached the day's limit what to do instead, and keeps what they wrote", async () => {
    api.createTicket.mockRejectedValue(
      new ApiError(429, "You opened 5 tickets today.", {
        ok: false,
        error: { code: "http_error", message: "You opened 5 tickets today." },
      }),
    );
    render(<TicketForm />);
    fill("My GPU will not connect", "The installer stopped at the driver step.");
    submit();
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("faq.ticket_error_limit"));
    expect((screen.getByLabelText("faq.ticket_body") as HTMLTextAreaElement).value).toBe(
      "The installer stopped at the driver step.",
    );
    expect(screen.getByRole("button", { name: "faq.ticket_submit" })).toHaveProperty("disabled", false);
  });

  it("shows the server's own words for any other refusal", async () => {
    api.createTicket.mockRejectedValue(
      new ApiError(422, "Choose what this is about.", {
        ok: false,
        error: { code: "http_error", message: "Choose what this is about." },
      }),
    );
    render(<TicketForm />);
    fill("My GPU will not connect", "The installer stopped at the driver step.");
    submit();
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("Choose what this is about."));
  });
});

describe("the words a failed ticket shows", () => {
  it("has its own words for the day's limit and an expired session", () => {
    expect(ticketError(new ApiError(429, "x"))).toEqual({ key: "faq.ticket_error_limit" });
    expect(ticketError(new ApiError(401, "x"))).toEqual({ key: "faq.ticket_error_session" });
  });

  it("uses the server's message, but not a field-validation summary or a server fault", () => {
    const refused = new ApiError(409, "closed", { ok: false, error: { code: "http_error", message: "This ticket is closed." } });
    expect(ticketError(refused)).toEqual({ message: "This ticket is closed." });
    const invalid = new ApiError(422, "Request validation failed", {
      ok: false,
      error: { code: "validation_error", message: "Request validation failed", details: [] },
    });
    expect(ticketError(invalid)).toEqual({ key: "faq.ticket_error_generic" });
    expect(ticketError(new ApiError(500, "boom", { detail: "Internal" }))).toEqual({ key: "faq.ticket_error_generic" });
    expect(ticketError(new Error("offline"))).toEqual({ key: "faq.ticket_error_generic" });
  });
});
