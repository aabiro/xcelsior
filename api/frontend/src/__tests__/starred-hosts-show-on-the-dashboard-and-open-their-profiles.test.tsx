import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, within } from "@testing-library/react";

const api = vi.hoisted(() => ({ starred: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { StarredHostsCard } from "@/components/dashboard/StarredHostsCard";

beforeEach(() => {
  vi.clearAllMocks();
});

describe("the starred hosts card", () => {
  it("points to finding hosts when nobody is starred yet", async () => {
    api.starred.mockResolvedValue({ items: [] });
    render(<StarredHostsCard />);
    expect(await screen.findByText(/Star a host on their profile/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Find hosts/ })).toHaveAttribute("href", "/dashboard/marketplace");
  });

  it("lists each starred host with its tier, presence, free GPUs and models, linked to its handle", async () => {
    api.starred.mockResolvedValue({
      items: [
        {
          handle: "kestrel",
          display_name: "Kestrel Labs",
          avatar_url: null,
          tier: "veteran",
          online: true,
          free_gpus: 3,
          gpu_models: ["NVIDIA GeForce RTX 4090", "RTX 3090", "A100 80GB"],
          starred_at: "2026-12-01T00:00:00Z",
        },
        {
          handle: "osprey",
          display_name: "",
          avatar_url: null,
          tier: null,
          online: false,
          free_gpus: 0,
          gpu_models: [],
          starred_at: "2026-12-02T00:00:00Z",
        },
      ],
    });
    render(<StarredHostsCard />);

    const kestrel = await screen.findByRole("link", { name: /Kestrel Labs/ });
    expect(kestrel).toHaveAttribute("href", "/@kestrel");
    expect(within(kestrel).getByText("@kestrel")).toBeInTheDocument();
    expect(within(kestrel).getByText("Veteran")).toBeInTheDocument();
    expect(within(kestrel).getByText("Online")).toBeInTheDocument();
    expect(within(kestrel).getByText("3 GPUs free")).toBeInTheDocument();
    expect(within(kestrel).getByText("RTX 4090")).toBeInTheDocument();
    expect(within(kestrel).getByText("RTX 3090")).toBeInTheDocument();
    expect(within(kestrel).getByText("+1")).toBeInTheDocument();

    const osprey = screen.getByRole("link", { name: /osprey/ });
    expect(osprey).toHaveAttribute("href", "/@osprey");
    expect(within(osprey).getByText("Offline")).toBeInTheDocument();
    expect(within(osprey).getByText("No GPUs free")).toBeInTheDocument();
    expect(screen.queryByText(/Star a host on their profile/)).not.toBeInTheDocument();
  });

  it("says so when the list cannot load", async () => {
    api.starred.mockRejectedValue(new Error("down"));
    render(<StarredHostsCard />);
    expect(await screen.findByText("Couldn't load your starred hosts.")).toBeInTheDocument();
  });
});
