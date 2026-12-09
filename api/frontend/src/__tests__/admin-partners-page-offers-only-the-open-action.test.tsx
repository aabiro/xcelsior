import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { AdminProfileAccount } from "@/lib/profile-api";

const api = vi.hoisted(() => ({ find: vi.fn(), setKind: vi.fn(), setCore: vi.fn() }));
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ adminProfileApi: api }));
vi.mock("sonner", () => ({ toast }));

import AdminPartnersPage from "@/app/(dashboard)/dashboard/admin/partners/page";

function account(over: Partial<AdminProfileAccount>): AdminProfileAccount {
  return {
    user_id: "u-1",
    email: "ops@kestrel.example",
    name: "Kestrel Ops",
    handle: "kestrel",
    kind: "partner",
    hosts: 1,
    listed_at: "2026-09-02T14:00:00Z",
    verified_at: null,
    core_at: null,
    ...over,
  };
}

const LISTED = account({ user_id: "u-listed", name: "Listed Co" });
const VERIFIED = account({ user_id: "u-verified", name: "Verified Co", verified_at: "2026-09-04T09:30:00Z" });
const CORE = account({
  user_id: "u-core",
  name: "Core Co",
  verified_at: "2026-09-04T09:30:00Z",
  core_at: "2026-10-01T12:00:00Z",
});
const MEMBER = account({ user_id: "u-member", name: "Member Person", kind: "member", listed_at: null, hosts: 0 });

function row(userId: string) {
  return within(screen.getByTestId(`account-${userId}`));
}

beforeEach(() => {
  vi.clearAllMocks();
  api.find.mockImplementation(async (q?: string) =>
    q ? { accounts: [MEMBER] } : { accounts: [LISTED, VERIFIED, CORE] },
  );
  api.setKind.mockResolvedValue({ ok: true });
  api.setCore.mockResolvedValue({ ok: true });
});

describe("the admin partners page", () => {
  it("offers core capacity only to a partner a job has verified", async () => {
    render(<AdminPartnersPage />);
    await screen.findByTestId("account-u-listed");

    expect(row("u-listed").getByRole("button", { name: "Place in core capacity" })).toBeDisabled();
    expect(row("u-verified").getByRole("button", { name: "Place in core capacity" })).toBeEnabled();
    expect(row("u-core").queryByRole("button", { name: "Place in core capacity" })).toBeNull();
    expect(row("u-core").getByRole("button", { name: "Take off core capacity" })).toBeEnabled();

    fireEvent.click(row("u-verified").getByRole("button", { name: "Place in core capacity" }));
    await waitFor(() => expect(api.setCore).toHaveBeenCalledWith("u-verified", true));
    expect(toast.success).toHaveBeenCalledWith("Placed in core capacity");
  });

  it("finds a member and makes it a partner", async () => {
    render(<AdminPartnersPage />);
    fireEvent.change(screen.getByLabelText("Email, handle or account id"), {
      target: { value: "member@example.com" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Find" }));
    await screen.findByTestId("account-u-member");
    expect(api.find).toHaveBeenCalledWith("member@example.com");

    fireEvent.click(row("u-member").getByRole("button", { name: "Make partner" }));
    await waitFor(() => expect(api.setKind).toHaveBeenCalledWith("u-member", "partner"));
  });

  it("asks before it takes a partner off core capacity, and says why a refusal happened", async () => {
    api.setCore.mockRejectedValueOnce(new Error("Only a partner is placed in core capacity"));
    render(<AdminPartnersPage />);
    await screen.findByTestId("account-u-core");

    fireEvent.click(row("u-core").getByRole("button", { name: "Take off core capacity" }));
    expect(api.setCore).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Take off" }));
    await waitFor(() => expect(api.setCore).toHaveBeenCalledWith("u-core", false));
    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith("Only a partner is placed in core capacity"),
    );
  });
});
