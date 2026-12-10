import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, act, within } from "@testing-library/react";

const mocks = vi.hoisted(() => ({
  apiFetch: vi.fn(),
  user: {
    email: "ada@example.com", name: "Ada", username: "ada", account_type: "individual",
    country: "CA", province: "", address_line1: "", address_line2: "", city: "", postal_code: "",
  } as Record<string, string>,
}));

vi.mock("@/lib/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api")>()),
  apiFetch: mocks.apiFetch,
  updateProfile: vi.fn(),
}));
vi.mock("@/lib/auth", () => ({ useAuth: () => ({ user: mocks.user, refreshUser: vi.fn() }) }));
vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => key, locale: "en" }) }));

import { AccountProfileForm } from "@/components/ui/province-selector";

const PICKED = {
  address_line1: "100 Queen St W", address_line2: "", city: "Toronto",
  postal_code: "M5H 2N2", country: "CA", province: "ON",
};

function serve(suggestion: Record<string, unknown>) {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/locations") return { countries: [{ code: "CA", name: "Canada" }] };
    if (path.startsWith("/api/locations?country=CA")) {
      return {
        countries: [], subdivisions: [{ code: "ON", name: "Ontario" }], requires_subdivision: true,
        required_address_fields: ["province", "address_line1", "city", "postal_code"],
      };
    }
    if (path === "/api/locations/search") return { suggestions: [suggestion] };
    if (path === "/api/locations/resolve") return { address: PICKED };
    throw new Error(`unexpected ${path}`);
  });
}

async function pick() {
  render(<AccountProfileForm step="address" />);
  const search = screen.getByLabelText("Search address");
  fireEvent.focus(search);
  fireEvent.change(search, { target: { value: "100 Queen" } });
  await act(async () => { await new Promise((r) => setTimeout(r, 300)); });
  const list = await screen.findByRole("listbox", { name: "Address suggestions" });
  const option = within(list).getAllByRole("option")[0];
  fireEvent.mouseDown(option);
  fireEvent.click(option);
  await waitFor(() => expect(screen.getByLabelText("Street address")).toHaveValue("100 Queen St W"));
  // Let every effect the pick set off run, then look again.
  await act(async () => { await new Promise((r) => setTimeout(r, 300)); });
}

describe("picking an address suggestion", () => {
  beforeEach(() => { mocks.apiFetch.mockReset(); });

  it("fills the street and keeps it, from an inline suggestion", async () => {
    serve({ id: "here-0", text: PICKED.address_line1, description: "Toronto, ON", address: PICKED });
    await pick();
    expect(screen.getByLabelText("Street address")).toHaveValue("100 Queen St W");
    expect(screen.getByLabelText("City or locality")).toHaveValue("Toronto");
  });

  // The box emptied on a pick, which read as the address disappearing (owner, 2026-12-09).
  it("keeps the picked address in the search box, and does not search it again on focus", async () => {
    serve({ id: "here-0", text: PICKED.address_line1, description: "Toronto, ON M5H 2N2, Canada", address: PICKED });
    await pick();
    const search = screen.getByLabelText("Search address");
    expect(search).toHaveValue("100 Queen St W, Toronto, ON M5H 2N2, Canada");
    const searches = mocks.apiFetch.mock.calls.filter((call) => call[0] === "/api/locations/search").length;
    fireEvent.focus(search);
    await act(async () => { await new Promise((r) => setTimeout(r, 300)); });
    expect(mocks.apiFetch.mock.calls.filter((call) => call[0] === "/api/locations/search")).toHaveLength(searches);
    expect(screen.queryByRole("listbox", { name: "Address suggestions" })).toBeNull();
  });

  it("clears the picked address from the box once a field below is edited by hand", async () => {
    serve({ id: "here-0", text: PICKED.address_line1, description: "Toronto", address: PICKED });
    await pick();
    fireEvent.change(screen.getByLabelText("City or locality"), { target: { value: "Etobicoke" } });
    await waitFor(() => expect(screen.getByLabelText("Search address")).toHaveValue(""));
  });

  // A press on the list's padding blurred the box and shut the list before the click landed.
  it("keeps focus in the box when the list itself is pressed", async () => {
    serve({ id: "here-0", text: PICKED.address_line1, description: "Toronto", address: PICKED });
    render(<AccountProfileForm step="address" />);
    const search = screen.getByLabelText("Search address");
    fireEvent.focus(search);
    fireEvent.change(search, { target: { value: "100 Queen" } });
    await act(async () => { await new Promise((r) => setTimeout(r, 300)); });
    const list = await screen.findByRole("listbox", { name: "Address suggestions" });
    expect(fireEvent.mouseDown(list)).toBe(false);  // default prevented: the box keeps focus
  });

  it("fills the street and keeps it, from a Google suggestion", async () => {
    serve({ id: "g-0", text: PICKED.address_line1, description: "Toronto, ON", provider: "google", place_id: "p1" });
    await pick();
    expect(screen.getByLabelText("Street address")).toHaveValue("100 Queen St W");
  });
});
