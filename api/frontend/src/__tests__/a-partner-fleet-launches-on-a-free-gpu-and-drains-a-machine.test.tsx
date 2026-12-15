import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { PodGpu, PublicProfile } from "@/lib/profile-api";

const api = vi.hoisted(() => ({ notifyWhenFree: vi.fn(), cancelNotify: vi.fn() }));
const hostsApi = vi.hoisted(() => ({ fetchHosts: vi.fn(), updateHostAvailability: vi.fn() }));
const router = vi.hoisted(() => ({ push: vi.fn() }));
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/api", () => hostsApi);
vi.mock("sonner", () => ({ toast }));
vi.mock("next/navigation", () => ({ useRouter: () => router }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { FleetSection } from "@/features/profile/partner/FleetSection";
import { PROFILE_LAUNCH_EVENT, buildFleet, layout, toneOf } from "@/features/profile/partner";
import { makeProfile } from "./_profile-sections";

function gpu(id: string, host: string, state: PodGpu["state"] = "idle", over: Partial<PodGpu> = {}): PodGpu {
  return {
    gpu_device_id: id,
    host_id: `id-${host}`,
    model: "RTX 4090",
    vram_gb: 24,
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
    ...over,
  };
}

function profile(over: Partial<PublicProfile> = {}): PublicProfile {
  return makeProfile({
    handle: "fennick",
    kind: "partner",
    partner: {
      declared: [],
      observed: { hosts: 2, gpus: 3, gpus_verified: 3, uptime_30d_pct: null, job_success_pct: null, hours_served: 0 },
      team: [],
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
});
afterEach(() => {
  vi.restoreAllMocks();
});

describe("the fleet", () => {
  it("groups GPUs into a node per machine, splits a machine past eight GPUs, and fills racks of eight nodes", () => {
    const big = Array.from({ length: 10 }, (_, i) => gpu(`b${i}`, "big-box"));
    const small = Array.from({ length: 9 }, (_, i) => gpu(`s${i}`, `small-${i + 1}`));
    const fleet = buildFleet([...big, ...small]);
    expect(fleet.counts).toMatchObject({ total: 19, machines: 10, free: 19 });
    expect(fleet.nodes.filter((n) => n.host === "big-box").map((n) => n.gpus.length)).toEqual([8, 2]);
    expect(fleet.racks.map((r) => r.nodes.length)).toEqual([8, 3]);
    expect(layout(fleet).width).toBe(2 * 290 - 24);
  });

  it("counts a free GPU on a draining machine as not taking jobs", () => {
    expect(toneOf(gpu("a", "h"), false)).toBe("free");
    expect(toneOf(gpu("a", "h"), true)).toBe("out");
    expect(toneOf(gpu("a", "h", "busy"), true)).toBe("busy");
    expect(toneOf(gpu("a", "h", "hold"))).toBe("out");
    const fleet = buildFleet([gpu("a", "h"), gpu("b", "h", "busy")], new Set(["id-h"]));
    expect(fleet.counts).toMatchObject({ free: 0, busy: 1, out: 1 });
  });

  it("asks the page to launch on a free GPU a renter picks, and opens the launch dialog when nothing takes it", async () => {
    const fleet = buildFleet([gpu("g-busy", "node-a", "busy"), gpu("g-free", "node-a")]);
    const heard: CustomEvent[] = [];
    const listen = (e: Event) => heard.push(e as CustomEvent);
    window.addEventListener(PROFILE_LAUNCH_EVENT, listen);
    render(<FleetSection profile={profile()} fleet={fleet} failed={false} drainingHosts={new Set()} hosts={null} onChanged={() => {}} />);

    await userEvent.click(screen.getByRole("button", { name: /node-a/ }));
    const panel = screen.getByTestId("fleet-node");
    expect(within(panel).getByText("1 of 2 available")).toBeInTheDocument();
    await userEvent.click(within(panel).getByRole("button", { name: "Launch RTX 4090" }));

    expect(heard).toHaveLength(1);
    expect(heard[0].detail).toEqual({ host_id: "id-node-a", gpu_device_id: "g-free", model: "RTX 4090", handle: "fennick" });
    expect(router.push).toHaveBeenCalledWith("/dashboard/instances?launch=true&gpu=RTX%204090");
    window.removeEventListener(PROFILE_LAUNCH_EVENT, listen);
  });

  it("leaves the launch to the page when its own flow takes the event", async () => {
    const fleet = buildFleet([gpu("g-free", "node-a")]);
    const take = (e: Event) => e.preventDefault();
    window.addEventListener(PROFILE_LAUNCH_EVENT, take);
    render(<FleetSection profile={profile()} fleet={fleet} failed={false} drainingHosts={new Set()} hosts={null} onChanged={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /node-a/ }));
    await userEvent.click(within(screen.getByTestId("fleet-node")).getByRole("button", { name: "Launch RTX 4090" }));
    expect(router.push).not.toHaveBeenCalled();
    window.removeEventListener(PROFILE_LAUNCH_EVENT, take);
  });

  it("targets the selected free GPU and requires a new choice if that card becomes busy", async () => {
    const user = userEvent.setup();
    const view = (busy: boolean) => (
      <FleetSection
        profile={profile()}
        fleet={buildFleet([gpu("a", "node-a"), gpu("b", "node-a", busy ? "busy" : "idle"), gpu("c", "node-a", "off")])}
        failed={false} drainingHosts={new Set()} hosts={null} onChanged={() => {}}
      />
    );
    const { rerender } = render(view(false));
    await user.click(screen.getByRole("button", { name: /node-a/ }));
    const panel = within(screen.getByTestId("fleet-node"));
    expect(panel.getAllByRole("button", { name: /Select GPU/ })).toHaveLength(2);
    await user.click(panel.getByRole("button", { name: /Select GPU 2/ }));
    const capture = vi.fn((event: Event) => event.preventDefault());
    window.addEventListener(PROFILE_LAUNCH_EVENT, capture, { once: true });
    await user.click(panel.getByRole("button", { name: "Launch RTX 4090" }));
    expect((capture.mock.calls[0][0] as CustomEvent).detail.gpu_device_id).toBe("b");
    rerender(view(true));
    expect(panel.queryByRole("button", { name: /Launch/ })).toBeNull();
    await user.click(panel.getByRole("button", { name: /Select GPU 1/ }));
    expect(panel.getByRole("button", { name: /Launch/ })).toBeEnabled();
  });

  it("offers to tell a renter when a full machine frees up", async () => {
    api.notifyWhenFree.mockResolvedValue({ notify_requested: true });
    const onChanged = vi.fn();
    const fleet = buildFleet([gpu("x1", "node-a", "busy"), gpu("x2", "node-a", "busy")]);
    render(<FleetSection profile={profile()} fleet={fleet} failed={false} drainingHosts={new Set()} hosts={null} onChanged={onChanged} />);
    await userEvent.click(screen.getByRole("button", { name: /node-a/ }));
    await userEvent.click(within(screen.getByTestId("fleet-node")).getByRole("button", { name: "Notify me" }));
    await waitFor(() => expect(api.notifyWhenFree).toHaveBeenCalledTimes(2));
    expect(api.notifyWhenFree).toHaveBeenCalledWith("fennick", "x1");
    expect(onChanged).toHaveBeenCalled();
  });

  it("lets the owner drain a machine and return it, through the host availability call", async () => {
    hostsApi.updateHostAvailability.mockResolvedValue({ ok: true, host: {} });
    const onChanged = vi.fn();
    const fleet = buildFleet([gpu("o1", "node-a", "busy"), gpu("o2", "node-a")]);
    const hosts = [{ host_id: "id-node-a", hostname: "node-a", status: "active", version: 7 }] as never;
    const { rerender } = render(
      <FleetSection profile={profile({ is_owner: true })} fleet={fleet} failed={false} drainingHosts={new Set()} hosts={hosts} onChanged={onChanged} />,
    );
    await userEvent.click(screen.getByRole("button", { name: /node-a/ }));
    const panel = screen.getByTestId("fleet-node");
    expect(within(panel).getByText("1 in use · 1 available")).toBeInTheDocument();
    await userEvent.click(within(panel).getByRole("button", { name: "Drain machine" }));
    await waitFor(() => expect(hostsApi.updateHostAvailability).toHaveBeenCalledWith("id-node-a", false, 7));
    expect(onChanged).toHaveBeenCalled();

    const draining = [{ host_id: "id-node-a", hostname: "node-a", status: "draining", version: 8 }] as never;
    rerender(
      <FleetSection
        profile={profile({ is_owner: true })}
        fleet={buildFleet([gpu("o1", "node-a", "busy"), gpu("o2", "node-a")], new Set(["id-node-a"]))}
        failed={false}
        drainingHosts={new Set(["id-node-a"])}
        hosts={draining}
        onChanged={onChanged}
      />,
    );
    const again = screen.getByTestId("fleet-node");
    expect(within(again).getByText("Draining · 1 jobs finishing")).toBeInTheDocument();
    await userEvent.click(within(again).getByRole("button", { name: "Return to service" }));
    await waitFor(() => expect(hostsApi.updateHostAvailability).toHaveBeenLastCalledWith("id-node-a", true, 8));
  });

  it("keeps two machines that share a name apart", () => {
    const fleet = buildFleet([gpu("a", "rig"), gpu("b", "rig", "idle", { host_id: "other" })], new Set(["other"]));
    expect(fleet.nodes.map((n) => [n.host, n.hostId])).toEqual([
      ["rig", "id-rig"],
      ["rig", "other"],
    ]);
    expect(fleet.counts).toMatchObject({ machines: 2, free: 1, out: 1 });
  });

  it("sends the owner to Hosts for a machine it cannot match", async () => {
    const fleet = buildFleet([gpu("o1", "node-z")]);
    render(<FleetSection profile={profile({ is_owner: true })} fleet={fleet} failed={false} drainingHosts={new Set()} hosts={[]} onChanged={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /node-z/ }));
    const panel = screen.getByTestId("fleet-node");
    expect(within(panel).getByRole("link", { name: "Open Hosts" })).toHaveAttribute("href", "/dashboard/hosts");
    expect(within(panel).queryByRole("button", { name: "Drain machine" })).not.toBeInTheDocument();
  });
});
