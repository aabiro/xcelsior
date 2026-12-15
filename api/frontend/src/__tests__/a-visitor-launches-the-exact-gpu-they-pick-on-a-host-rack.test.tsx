import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { Pod, PodGpu, PublicProfile } from "@/lib/profile-api";

const api = vi.hoisted(() => ({
  pod: vi.fn(),
  setRack: vi.fn(),
  pauseGpu: vi.fn(),
  resumeGpu: vi.fn(),
  notifyWhenFree: vi.fn(),
  cancelNotify: vi.fn(),
  activity: vi.fn(),
  bench: vi.fn(),
}));
const launch = vi.hoisted(() => ({ fetchImageTemplates: vi.fn(), launchInstance: vi.fn(), fetchInstance: vi.fn() }));
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/api", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/api")>()), ...launch }));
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

import PodSection from "@/features/profile/pod/PodSection";
import { PROFILE_LAUNCH_EVENT } from "@/features/profile/partner/launch";
import { ApiError } from "@/lib/api";
import { makeProfile } from "./_profile-sections";

function gpu(id: string, state: PodGpu["state"] = "idle", over: Partial<PodGpu> = {}): PodGpu {
  return {
    gpu_device_id: id,
    host_id: "host-1",
    model: `RTX ${id.toUpperCase()}`,
    vram_gb: 24,
    host_name: "tower",
    state,
    busy_since: null,
    mine: false,
    pause_pending: false,
    checks_passed: 7,
    checks_total: 7,
    verified_at: null,
    benched_at: null,
    rate_micros_per_hour: { on_demand: 490_000, spot: null },
    notify_requested: false,
    ...over,
  };
}

function makePod(bays: (string | null)[], gpus: PodGpu[], tray: string[] = []): Pod {
  const count = bays.filter(Boolean).length;
  return {
    bays,
    tray,
    gpus: Object.fromEntries(gpus.map((g) => [g.gpu_device_id, g])),
    count,
    level: count >= 8 ? 8 : count >= 4 ? 4 : count >= 1 ? 1 : 0,
    perks: (["pod_tag", "sweeps_first", "holo_frame"] as const).slice(0, count >= 8 ? 3 : count >= 4 ? 2 : count >= 1 ? 1 : 0),
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: count },
  };
}

// Each test reads its own handle: the live pod is shared per handle across the page.
let n = 0;
function profile(over: Partial<PublicProfile> = {}): PublicProfile {
  n += 1;
  return makeProfile({ handle: `kestrel${n}`, display_name: "Kestrel", ...over });
}

const VISITOR_POD = () => makePod(["a", "b", "c", null], [gpu("a", "busy"), gpu("b"), gpu("c")]);

beforeEach(() => {
  vi.clearAllMocks();
  api.activity.mockResolvedValue({ items: [] });
  api.bench.mockRejectedValue(new Error("no bench in this test"));
  launch.fetchImageTemplates.mockResolvedValue({
    templates: [
      { id: "pytorch", label: "PyTorch", image: "pytorch/pytorch:latest", default_vram_gb: 8, icon: "", category: "ml", description: "" },
      { id: "ubuntu", label: "Ubuntu", image: "ubuntu:24.04", default_vram_gb: 0, icon: "", category: "base", description: "" },
    ],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

async function openLaunchOn(bay: number) {
  fireEvent.click(await screen.findByTestId(`bay-${bay}`));
  fireEvent.click(screen.getByRole("button", { name: "Launch" }));
  const panel = await screen.findByTestId("launch-panel");
  await within(panel).findByRole("radio", { name: "PyTorch" });
  return panel;
}

describe("a visitor launches the card they pick on the rack", () => {
  it("shows the most it can cost for the hours chosen, and spot only when the card has a spot rate", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    render(<PodSection profile={profile()} />);
    const panel = await openLaunchOn(1);

    expect(within(panel).getByTestId("launch-max")).toHaveTextContent("$1.96");
    fireEvent.click(within(panel).getByRole("radio", { name: "12 h" }));
    expect(within(panel).getByTestId("launch-max")).toHaveTextContent("$5.88");
    expect(within(panel).getByTestId("launch-spot")).toBeDisabled();
    expect(within(panel).getByTestId("launch-spot")).toHaveTextContent("Spot · not offered");
    expect(panel.textContent).not.toMatch(/CAD/);
  });

  it("launches that exact card, follows it until SSH is ready, and hands over its terminal", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    api.pod.mockResolvedValue(VISITOR_POD());
    launch.launchInstance.mockResolvedValue({ ok: true, instance: { job_id: "job-1" } });
    launch.fetchInstance
      .mockResolvedValueOnce({ ok: true, instance: { status: "leased" } })
      .mockResolvedValueOnce({ ok: true, instance: { status: "running", container_id: "c1" } });
    render(<PodSection profile={profile()} />);
    const panel = await openLaunchOn(1);

    fireEvent.click(within(panel).getByTestId("launch-go"));
    await waitFor(() => expect(launch.launchInstance).toHaveBeenCalledTimes(1));
    expect(launch.launchInstance.mock.calls[0][0]).toMatchObject({
      host_id: "host-1",
      gpu_device_id: "b",
      gpu_model: "RTX B",
      vram_needed_gb: 24,
      pricing_mode: "on_demand",
      image: "pytorch/pytorch:latest",
      max_runtime_minutes: 240,
    });
    expect(await within(panel).findByText("Placing it on Kestrel's RTX B")).toBeInTheDocument();

    await act(() => vi.advanceTimersByTimeAsync(2_600));
    await act(() => vi.advanceTimersByTimeAsync(2_600));
    expect(await within(panel).findByText("Running. SSH is ready.")).toBeInTheDocument();
    expect(within(panel).getByRole("link", { name: /Open terminal/ })).toHaveAttribute("href", "/dashboard/instances/job-1");
  });

  it("sends a signed-out visitor to sign in and come back to this profile", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    const p = profile({ viewer: { signed_in: false, can_message: false, can_star: false, blocked: false } });
    render(<PodSection profile={p} />);
    const panel = await openLaunchOn(1);
    expect(within(panel).queryByTestId("launch-go")).toBeNull();
    expect(within(panel).getByTestId("launch-sign-in")).toHaveAttribute("href", `/login?redirect=%2F%40${p.handle}`);
  });

  it("says in plain words why a launch was refused and links the fix", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    launch.launchInstance.mockRejectedValue(new ApiError(402, "x", { detail: "Insufficient wallet balance — please deposit credits" }));
    render(<PodSection profile={profile()} />);
    const panel = await openLaunchOn(1);
    fireEvent.click(within(panel).getByTestId("launch-go"));
    const problem = await within(panel).findByTestId("launch-problem");
    expect(problem).toHaveTextContent("Your wallet does not cover this launch.");
    expect(within(problem).getByRole("link", { name: "Add funds" })).toHaveAttribute("href", "/dashboard/billing?topup=true");
  });

  it("offers a busy card's renter a notice when it is free, without promising an email", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    api.notifyWhenFree.mockResolvedValue({ notify_requested: true });
    render(<PodSection profile={profile()} />);
    fireEvent.click(await screen.findByTestId("bay-0"));
    fireEvent.click(screen.getByRole("button", { name: "Notify me when it's free" }));
    await waitFor(() => expect(api.notifyWhenFree).toHaveBeenCalledWith(expect.stringMatching(/^kestrel/), "a"));
    const card = screen.getByTestId("selected-gpu");
    expect(await within(card).findByText("One notice in Xcelsior when it is free")).toBeInTheDocument();
    expect(card.textContent).not.toMatch(/email/i);
  });
});

describe("the hero and the partner board ask the rack for a launch", () => {
  function ask(detail: object | null): boolean {
    let handled = false;
    act(() => {
      handled = !window.dispatchEvent(new CustomEvent(PROFILE_LAUNCH_EVENT, { detail, cancelable: true }));
    });
    return handled;
  }

  it("opens the first free card for the hero's Launch", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    const p = profile();
    render(<PodSection profile={p} />);
    await screen.findByTestId("bay-0");
    expect(ask({ handle: p.handle })).toBe(true);
    const panel = await screen.findByTestId("launch-panel");
    expect(panel).toHaveTextContent("Bay 2 · tower · 24 GB");
  });

  it("opens the exact card the partner board names, and leaves another profile's request alone", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    const p = profile();
    render(<PodSection profile={p} />);
    await screen.findByTestId("bay-0");
    expect(ask({ host_id: "host-1", gpu_device_id: "c", model: "RTX C", handle: "someone-else" })).toBe(false);
    expect(screen.queryByTestId("launch-panel")).toBeNull();
    expect(ask({ host_id: "host-1", gpu_device_id: "c", model: "RTX C", handle: p.handle })).toBe(true);
    expect(await screen.findByTestId("launch-panel")).toHaveTextContent("Bay 3 · tower · 24 GB");
  });

  it("says none is free right now when every card is taken", async () => {
    api.pod.mockResolvedValue(makePod(["a", null, null, null], [gpu("a", "busy")]));
    const p = profile();
    render(<PodSection profile={p} />);
    await screen.findByTestId("bay-0");
    ask({ handle: p.handle });
    expect(await screen.findByTestId("none-free")).toHaveTextContent("None free right now");
    expect(screen.queryByTestId("launch-panel")).toBeNull();
  });

  it("keeps a request made before the rack is read, and opens it when the rack arrives", async () => {
    let arrive: (pod: Pod) => void = () => {};
    api.pod.mockReturnValue(new Promise<Pod>((resolve) => (arrive = resolve)));
    const p = profile();
    render(<PodSection profile={p} />);
    expect(ask({ handle: p.handle })).toBe(true);
    await act(async () => arrive(VISITOR_POD()));
    expect(await screen.findByTestId("launch-panel")).toHaveTextContent("Bay 2");
  });
});

describe("a pod's levels", () => {
  it("names each level's perk, and frames the full rack in holo foil", async () => {
    const ids = ["a", "b", "c", "d", "e", "f", "g", "h"];
    api.pod.mockResolvedValue(makePod(ids, ids.map((id) => gpu(id))));
    render(<PodSection profile={profile()} />);
    expect(await screen.findByTestId("rack-foil")).toBeInTheDocument();
    expect(screen.getByTestId("rack")).toHaveClass("is-holo");
    expect(screen.getByTestId("level-4")).toHaveTextContent("Sweeps land on your pod first");
    expect(screen.getByTestId("level-8")).toHaveTextContent("Holo rack frame");
  });

  it("leaves the frame plain below the full rack", async () => {
    api.pod.mockResolvedValue(VISITOR_POD());
    render(<PodSection profile={profile()} />);
    expect(await screen.findByTestId("rack")).not.toHaveClass("is-holo");
    expect(screen.queryByTestId("rack-foil")).toBeNull();
  });
});

describe("the owner arranges their own rack", () => {
  const owner = () => profile({ is_owner: true });

  it("previews a finish on one GPU across the rack and inspector without changing its model", async () => {
    api.pod.mockResolvedValue(makePod(["a", "b", null, null], [gpu("a"), gpu("b")]));
    render(<PodSection profile={owner()} />);
    const bay = await screen.findByTestId("bay-0");
    fireEvent.click(bay);
    const card = screen.getByTestId("selected-gpu");
    const picker = within(card).getByRole("combobox");
    expect(within(picker).getAllByRole("option")).toHaveLength(16);
    fireEvent.change(picker, { target: { value: "Prism" } });
    expect(card.querySelector("[data-finish]")).toHaveAttribute("data-finish", "Prism");
    expect(bay.querySelector("[data-finish]")).toHaveAttribute("data-finish", "Prism");
    expect(screen.getByTestId("bay-1").querySelector("[data-finish]")).not.toHaveAttribute("data-finish", "Prism");
    const stage = within(card).getByRole("group", { name: /Drag to rotate/ });
    const original = stage.style.getPropertyValue("--pf-rx");
    fireEvent.keyDown(stage, { key: "ArrowUp" });
    expect(stage.style.getPropertyValue("--pf-rx")).not.toBe(original);
    fireEvent.keyDown(stage, { key: "Home" });
    expect(stage.style.getPropertyValue("--pf-rx")).toBe(original);
    expect(bay).toHaveTextContent(gpu("a").model);
    localStorage.removeItem("xcelsior.gpu-illustration.a");
  });

  it("shows the owner their tray and their card's actions, and never a launch", async () => {
    api.pod.mockResolvedValue(makePod(["a", "b", null, null], [gpu("a"), gpu("b"), gpu("t")], ["t"]));
    render(<PodSection profile={owner()} />);
    fireEvent.click(await screen.findByTestId("bay-0"));
    const card = screen.getByTestId("selected-gpu");
    expect(within(card).getByRole("button", { name: "Pause renting" })).toBeEnabled();
    expect(within(card).getByRole("button", { name: "Move up" })).toBeDisabled();
    expect(within(card).getByRole("button", { name: "Move down" })).toBeEnabled();
    expect(within(card).getByRole("button", { name: "Take out" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "Launch" })).toBeNull();
    expect(screen.getByTestId("tray-t")).toBeInTheDocument();
  });

  it("takes a card out at once, and puts it back when the server refuses", async () => {
    const before = makePod(["a", "b", null, null], [gpu("a"), gpu("b")]);
    api.pod.mockResolvedValue(before);
    let refuse: (err: Error) => void = () => {};
    api.setRack.mockReturnValue(new Promise((_, reject) => (refuse = reject)));
    render(<PodSection profile={owner()} />);
    fireEvent.click(await screen.findByTestId("bay-0"));
    fireEvent.click(screen.getByRole("button", { name: "Take out" }));

    expect(api.setRack).toHaveBeenCalledWith([null, "b", null, null]);
    expect(await screen.findByTestId("tray-a")).toBeInTheDocument();
    expect(screen.getByTestId("bay-0-open")).toBeInTheDocument();

    await act(async () => refuse(new Error("refused")));
    expect(await screen.findByTestId("bay-0")).toHaveAccessibleName(/RTX A, bay 1/);
    expect(screen.queryByTestId("tray-a")).toBeNull();
    expect(toast.error).toHaveBeenCalledWith("The rack did not save, so it is back as it was.");
  });

  it("racks a tray card from the + menu on an empty bay, and greets the pod going live at its first GPU", async () => {
    api.pod.mockResolvedValue(makePod([null, null, null, null], [gpu("t")], ["t"]));
    api.setRack.mockResolvedValue(makePod(["t", null, null, null], [gpu("t")]));
    render(<PodSection profile={owner()} />);
    fireEvent.click(await screen.findByTestId("bay-0-open"));
    const menu = screen.getByRole("menu", { name: "Put in bay 1" });
    fireEvent.click(within(menu).getByRole("menuitem", { name: /RTX T/ }));

    expect(api.setRack).toHaveBeenCalledWith(["t", null, null, null]);
    expect(await screen.findByTestId("level-toast")).toHaveTextContent("Your pod is live");
    expect(screen.getByTestId("pod-count")).toHaveTextContent(/^1 GPU$/);
  });

  it("pauses a free card at once and keeps it paused when the server agrees", async () => {
    api.pod.mockResolvedValue(makePod(["a", "b", null, null], [gpu("a"), gpu("b")]));
    api.pauseGpu.mockResolvedValue(makePod(["a", "b", null, null], [gpu("a", "paused"), gpu("b")]));
    render(<PodSection profile={owner()} />);
    fireEvent.click(await screen.findByTestId("bay-0"));
    fireEvent.click(screen.getByRole("button", { name: "Pause renting" }));
    expect(api.pauseGpu).toHaveBeenCalledWith("a");
    expect(await screen.findByRole("button", { name: "Offer it again" })).toBeInTheDocument();
    expect(screen.getByTestId("bay-0-detail")).toHaveTextContent("Paused by you");
  });
});
