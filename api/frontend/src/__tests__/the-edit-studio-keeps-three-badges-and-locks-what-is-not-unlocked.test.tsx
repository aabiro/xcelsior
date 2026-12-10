import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";
import type { MyProfile, PublicProfile } from "@/lib/profile-api";
import { makeProfile } from "./_profile-sections";

const api = vi.hoisted(() => ({ me: vi.fn(), update: vi.fn() }));
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("sonner", () => ({ toast }));

import EditStudio, { applyPatch, patchFrom, typedLink } from "@/features/profile/EditStudio";

const OPTIONS: MyProfile["options"] = {
  titles: [{ source: "tier", key: "veteran" }],
  backdrops: [
    { key: "grid", unlocked: true, requires: null },
    { key: "aurora", unlocked: true, requires: "veteran" },
    { key: "foil", unlocked: false, requires: "elite" },
    { key: "nebula", unlocked: false, requires: "pod" },
  ],
  frames: [
    { key: "operator", unlocked: true },
    { key: "veteran", unlocked: true },
    { key: "elite", unlocked: false },
    { key: "zenith", unlocked: false },
  ],
  earned_badges: ["first_light", "century", "clean_30", "marathon"],
};

function owner(overrides: Partial<PublicProfile> = {}) {
  return makeProfile({
    is_owner: true,
    tier: "veteran",
    showcase: ["first_light", "century", "clean_30"],
    ...overrides,
  });
}

/** The studio over the owner's profile, recording every change it hands the page. */
function studio(profile: PublicProfile) {
  const changes: PublicProfile[] = [];
  render(<EditStudio profile={profile} onProfileChange={(p) => changes.push(p)} />);
  return { changes };
}

beforeEach(() => {
  vi.clearAllMocks();
  api.me.mockResolvedValue({ handle: "tester", profile: null, options: OPTIONS });
});

describe("the card shows at most three badges", () => {
  it("drops the oldest pick when a fourth is added, and saves the three", async () => {
    api.update.mockImplementation(async (patch) => ({
      handle: "tester",
      profile: applyPatch(owner(), patch),
      options: OPTIONS,
    }));
    const { changes } = studio(owner());
    const marathon = await screen.findByTestId("showcase-marathon");
    expect(marathon).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(marathon);
    expect(changes[0].showcase).toEqual(["century", "clean_30", "marathon"]);
    await act(async () => {});
    expect(api.update).toHaveBeenCalledWith({ showcase: ["century", "clean_30", "marathon"] });
    expect(toast.success).toHaveBeenCalledWith("Profile saved", { id: "profile-save" });
  });

  it("takes a badge off the card when it is picked again", async () => {
    api.update.mockResolvedValue({ handle: "tester", profile: null, options: OPTIONS });
    const { changes } = studio(owner());
    fireEvent.click(await screen.findByTestId("showcase-century"));
    expect(changes[0].showcase).toEqual(["first_light", "clean_30"]);
  });

  it("shows or hides badges and offers none of them as a title", async () => {
    studio(owner());
    await screen.findByTestId("showcase-marathon");
    expect(screen.getByText("Badges on your card")).toBeInTheDocument();
    expect(screen.getByText("Tap a badge to show or hide it. Up to three show at once.")).toBeInTheDocument();
    expect(screen.queryByText("Title")).toBeNull();
    expect(screen.queryByRole("group", { name: "Title" })).toBeNull();
    // Each badge is a show/hide toggle, and that is the only place its name appears as a control.
    expect(screen.getByRole("button", { name: "First Light" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Marathon" })).toHaveAttribute("aria-pressed", "false");
  });
});

describe("what is not unlocked stays locked and says what unlocks it", () => {
  it("locks card art behind its tier or a pod, and saves nothing when it is picked", async () => {
    studio(owner());
    const foil = await screen.findByTestId("backdrop-foil");
    const nebula = screen.getByTestId("backdrop-nebula");
    expect(foil).toHaveAttribute("aria-disabled", "true");
    expect(foil.parentElement).toHaveTextContent("Reach Elite");
    expect(nebula.parentElement).toHaveTextContent("Rack a verified GPU");
    // The lock on the tile itself reads just the step, as designed.
    expect(foil.querySelector(".pf-lk")).toHaveTextContent(/^Elite$/);
    expect(nebula.querySelector(".pf-lk")).toHaveTextContent(/^Pod$/);
    fireEvent.click(foil);
    fireEvent.click(nebula);
    expect(api.update).not.toHaveBeenCalled();
    expect(screen.getByTestId("backdrop-aurora")).not.toHaveAttribute("aria-disabled");
  });

  it("locks frames above the owner's tier", async () => {
    studio(owner());
    const elite = await screen.findByTestId("frame-elite");
    expect(elite).toHaveAttribute("aria-disabled", "true");
    expect(elite).toHaveAccessibleName("Elite frame · Locked · Reach Elite");
    fireEvent.click(elite);
    expect(api.update).not.toHaveBeenCalled();
  });
});

describe("saving", () => {
  it("undoes a pick the API refuses and says so", async () => {
    api.update.mockRejectedValue(new Error("refused"));
    const { changes } = studio(owner({ backdrop: "grid" }));
    fireEvent.click(await screen.findByTestId("backdrop-aurora"));
    expect(changes[0].backdrop).toBe("aurora");
    await act(async () => {});
    expect(changes.at(-1)?.backdrop).toBe("grid");
    expect(toast.error).toHaveBeenCalledWith("Couldn't save. Your change was undone.", { id: "profile-save" });
  });

  it("refuses a GitHub link that is not a username, without saving", async () => {
    studio(owner());
    const input = screen.getByLabelText("GitHub");
    fireEvent.change(input, { target: { value: "not a user" } });
    fireEvent.blur(input);
    expect(await screen.findByRole("alert")).toHaveTextContent("Not a GitHub username");
    expect(api.update).not.toHaveBeenCalled();
  });

  it("saves a pasted GitHub address as the bare username", async () => {
    api.update.mockResolvedValue({ handle: "tester", profile: null, options: OPTIONS });
    studio(owner());
    const input = screen.getByLabelText("GitHub");
    fireEvent.change(input, { target: { value: "https://github.com/kestrel-ml/" } });
    fireEvent.blur(input);
    await act(async () => {});
    expect(api.update).toHaveBeenCalledWith({ links: { github: "kestrel-ml" } });
    expect(input).toHaveValue("kestrel-ml");
  });

  it("shows github.com/ and huggingface.co/ as fixed and keeps only the username in the field", () => {
    studio(owner({ links: { github: "https://github.com/kestrel-ml", huggingface: "hf.co/kestrel", website: "kestrel.dev" } }));
    expect(screen.getByText("github.com/")).toBeInTheDocument();
    expect(screen.getByText("huggingface.co/")).toBeInTheDocument();
    expect(screen.getByLabelText("GitHub")).toHaveValue("kestrel-ml");
    expect(screen.getByLabelText("Hugging Face")).toHaveValue("kestrel");
    expect(screen.getByLabelText("Website")).toHaveValue("kestrel.dev");
  });

  it("reduces a pasted address to the username as it lands, before any save", () => {
    studio(owner());
    const input = screen.getByLabelText("Hugging Face");
    fireEvent.change(input, { target: { value: "https://huggingface.co/kestrel-labs/" } });
    expect(input).toHaveValue("kestrel-labs");
    expect(api.update).not.toHaveBeenCalled();
    expect(typedLink("github", "@kestrel")).toBe("kestrel");
    expect(typedLink("github", "kestr")).toBe("kestr");
    expect(typedLink("website", "https://kestrel.dev/")).toBe("https://kestrel.dev/");
  });

  it("publishes and unpublishes from one switch, and says which", async () => {
    api.update.mockResolvedValue({ handle: "tester", profile: null, options: OPTIONS });
    studio(owner({ is_public: false }));
    fireEvent.click(screen.getByRole("switch", { name: /Public profile/ }));
    await act(async () => {});
    expect(api.update).toHaveBeenCalledWith({ is_public: true });
    expect(toast.success).toHaveBeenCalledWith("Your profile is public", { id: "profile-save" });
  });

  it("reads back exactly the fields a patch touched", () => {
    const p = owner({ tagline: "old", links: { github: "a", huggingface: "b", website: "c" } });
    expect(patchFrom(p, { tagline: "new", links: { github: "z" } })).toEqual({ tagline: "old", links: { github: "a" } });
    expect(applyPatch(p, { show_presence: false }).presence).toEqual({ state: "hidden", last_seen_at: null });
  });
});
