import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { PodGpu, PublicProfile } from "@/lib/profile-api";

const api = vi.hoisted(() => ({
  pod: vi.fn(),
  record: vi.fn(),
  reviews: vi.fn(),
  setPartnerFacts: vi.fn(),
  star: vi.fn(),
  unstar: vi.fn(),
  notifyWhenFree: vi.fn(),
  cancelNotify: vi.fn(),
}));
const hostsApi = vi.hoisted(() => ({ fetchHosts: vi.fn(), updateHostAvailability: vi.fn() }));
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/api", () => hostsApi);
vi.mock("sonner", () => ({ toast }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { PartnerProfile, factProblems } from "@/features/profile/partner";
import { makeProfile, makeReviewsPage } from "./_profile-sections";

function gpu(id: string, host: string, state: PodGpu["state"] = "idle"): PodGpu {
  return {
    gpu_device_id: id,
    host_id: `id-${host}`,
    model: "NVIDIA H100 80GB",
    vram_gb: 80,
    host_name: host,
    state,
    busy_since: null,
    mine: false,
    pause_pending: false,
    checks_passed: 9,
    checks_total: 9,
    verified_at: null,
    benched_at: null,
    rate_micros_per_hour: { on_demand: null, spot: null },
    notify_requested: false,
  };
}

function partner(over: Partial<PublicProfile> = {}): PublicProfile {
  return makeProfile({
    handle: "fennick",
    kind: "partner",
    display_name: "Fennick Compute",
    partner: {
      declared: [
        { key: "fabric", value: "InfiniBand NDR, fat tree" },
        { key: "shared_storage", value: "2 PB parallel filesystem" },
      ],
      observed: { hosts: 2, gpus: 4, gpus_verified: 4, uptime_30d_pct: 99.96, job_success_pct: 99.4, hours_served: 4321 },
      team: [{ handle: "mk", display_name: "M K", avatar_url: null, role: "Owner" }],
      path: [
        { stage: "listed", reached_at: "2026-09-02T14:00:00Z" },
        { stage: "verified", reached_at: null },
        { stage: "core", reached_at: null },
      ],
    },
    ...over,
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  api.pod.mockResolvedValue({
    bays: [],
    tray: [],
    gpus: Object.fromEntries([gpu("g1", "node-a", "busy"), gpu("g2", "node-a"), gpu("g3", "node-b", "busy"), gpu("g4", "node-b", "busy")].map((g) => [g.gpu_device_id, g])),
    count: 4,
    level: 4,
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: 4 },
  });
  api.record.mockResolvedValue({ days: [], months: [], job_lengths: { under_1h: 0, h1_to_8: 0, h8_to_24: 0, multi_day: 0 } });
  api.reviews.mockResolvedValue(makeReviewsPage());
  hostsApi.fetchHosts.mockResolvedValue({ hosts: [] });
});

describe("a partner profile", () => {
  it("shows the owner its star count under the same Star label a visitor sees", () => {
    render(
      <PartnerProfile
        profile={partner({
          is_owner: true,
          stars: { count: 3406, starred_by_me: false },
          viewer: { signed_in: true, can_message: false, can_star: false, blocked: false },
        })}
      />,
    );
    expect(screen.getByText("Star · 3,406")).toBeInTheDocument();
  });

  it("prints its partner number on the facility card", () => {
    render(<PartnerProfile profile={partner({ card_number: "P-003" })} />);
    expect(screen.getByText("N° P-003")).toBeInTheDocument();
  });

  it("draws each record day as its uptime, amber below 100%, and a day nothing observed as a gap", async () => {
    const day = (n: number) => `2026-12-0${n}`;
    api.record.mockResolvedValue({
      days: [
        { day: day(1), hours: 0, paused: false, uptime_pct: null },
        { day: day(2), hours: 9, paused: false, uptime_pct: 100 },
        { day: day(3), hours: 0, paused: false, uptime_pct: null },
        { day: day(4), hours: 9, paused: false, uptime_pct: 99.4 },
      ],
      months: [],
      job_lengths: { under_1h: 0, h1_to_8: 0, h8_to_24: 0, multi_day: 0 },
    });
    // A handle of its own, so the record hook's per-handle cache does not answer from another test.
    render(<PartnerProfile profile={partner({ handle: "fennick-uptime" })} />);
    const bars = Array.from((await screen.findByTestId("partner-record")).children) as HTMLElement[];
    // The record starts at the first observed day.
    expect(bars.map((b) => b.className.replace("pgx-pt-bar", "").trim())).toEqual(["", "is-gap", "is-short"]);
    expect(bars.map((b) => b.style.height)).toEqual(["48px", "2px", "30px"]);
    expect(bars[1].title).toMatch(/not observed/);
    expect(bars[2].title).toMatch(/99\.4% up/);
  });

  it("keeps what jobs observed apart from what the partner declares", async () => {
    render(<PartnerProfile profile={partner()} />);
    const observed = await screen.findByTestId("facility-observed");
    const declared = screen.getByTestId("facility-declared");

    expect(within(observed).getByText("Observed by jobs on its hosts")).toBeInTheDocument();
    await waitFor(() => expect(within(observed).getByText("4 × H100 80GB")).toBeInTheDocument());
    expect(within(observed).getByText("99.96%")).toBeInTheDocument();
    expect(within(observed).getByText("99.4%")).toBeInTheDocument();
    expect(within(observed).getByText("4,321 h")).toBeInTheDocument();
    expect(within(observed).queryByText(/InfiniBand/)).not.toBeInTheDocument();
    expect(within(observed).queryByText(/parallel filesystem/)).not.toBeInTheDocument();

    expect(within(declared).getByText("Declared by the partner")).toBeInTheDocument();
    expect(within(declared).getByText("InfiniBand NDR, fat tree")).toBeInTheDocument();
    expect(within(declared).getByText("shared storage")).toBeInTheDocument();
    expect(within(declared).getByText("A job cannot see these. They stay labelled until one can.")).toBeInTheDocument();
    expect(within(declared).queryByText(/99\.96/)).not.toBeInTheDocument();
    expect(within(declared).queryByRole("button", { name: /Edit declared facts/ })).not.toBeInTheDocument();
  });

  it("lets only the owner edit declared facts, refusing a bad name before the server does", async () => {
    api.setPartnerFacts.mockImplementation(async (facts: { key: string; value: string }[]) => ({ declared: facts }));
    render(<PartnerProfile profile={partner({ is_owner: true })} />);
    const declared = await screen.findByTestId("facility-declared");
    await userEvent.click(within(declared).getByRole("button", { name: "Edit declared facts" }));

    await userEvent.click(within(declared).getByRole("button", { name: "Add a fact" }));
    const keys = within(declared).getAllByRole("textbox", { name: "Fact" });
    const values = within(declared).getAllByRole("textbox", { name: "Value" });
    await userEvent.type(keys[2], "x");
    await userEvent.type(values[2], "Tier III");
    expect(within(declared).getByText("Name it with 2 to 40 of a-z, 0-9 and _.")).toBeInTheDocument();
    expect(within(declared).getByRole("button", { name: "Save facts" })).toBeDisabled();

    await userEvent.type(keys[2], "Facility Tier");
    expect(keys[2]).toHaveValue("xfacility_tier");
    await userEvent.click(within(declared).getByRole("button", { name: "Save facts" }));
    await waitFor(() =>
      expect(api.setPartnerFacts).toHaveBeenCalledWith([
        { key: "fabric", value: "InfiniBand NDR, fat tree" },
        { key: "shared_storage", value: "2 PB parallel filesystem" },
        { key: "xfacility_tier", value: "Tier III" },
      ]),
    );
    expect(await within(declared).findByText("Tier III")).toBeInTheDocument();
    expect(within(screen.getByTestId("facility-observed")).queryByText("Tier III")).not.toBeInTheDocument();
  });

  it("flags facts the server would refuse", () => {
    expect(
      factProblems([
        { key: "fabric", value: "IB" },
        { key: "a", value: "too short a name" },
        { key: "fabric", value: "again" },
        { key: "switches", value: "" },
        { key: "storage", value: "x".repeat(201) },
      ]),
    ).toEqual(["dup", "key", "dup", "value", "value"]);
  });

  it("draws one node per machine from its hosts' GPUs, and counts them in the legend", async () => {
    render(<PartnerProfile profile={partner()} />);
    const racks = await screen.findByTestId("fleet-racks");
    expect(racks.querySelectorAll("[data-node]")).toHaveLength(2);
    expect(racks.querySelectorAll("rect.gc")).toHaveLength(4);
    expect(racks.querySelectorAll("rect.gc-busy")).toHaveLength(3);
    expect(racks.querySelectorAll("rect.gc-free")).toHaveLength(1);
    expect(racks.getAttribute("aria-label")).toBe("1 racks, 2 machines, 4 GPUs: 3 in use, 1 available, 0 not taking jobs.");
  });

  it("shows the footer invitation only to a visitor", async () => {
    const { unmount } = render(<PartnerProfile profile={partner()} />);
    expect(await screen.findByRole("link", { name: "Become a partner" })).toHaveAttribute("href", "/support");
    unmount();
    render(<PartnerProfile profile={partner({ is_owner: true })} />);
    await screen.findByTestId("facility-observed");
    expect(screen.queryByRole("link", { name: "Become a partner" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Fleet dashboard/ })).toHaveAttribute("href", "/dashboard/hosts");
  });
});
