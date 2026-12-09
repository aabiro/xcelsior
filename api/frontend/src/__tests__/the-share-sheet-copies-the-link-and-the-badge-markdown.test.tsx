import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";

const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));

vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("sonner", () => ({ toast }));

import ShareModal from "@/features/profile/ShareModal";

const SHARE = {
  url: "https://xcelsior.ca/@kestrel",
  badge_svg_url: "https://xcelsior.ca/@kestrel/badge.svg",
};
const writeText = vi.fn();

beforeEach(() => {
  vi.clearAllMocks();
  writeText.mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
});

afterEach(() => {
  document.head.querySelectorAll('meta[property="og:image"]').forEach((m) => m.remove());
});

describe("the share sheet", () => {
  it("offers the profile link and the README snippet that links the live badge to it", async () => {
    render(<ShareModal profile={{ handle: "kestrel", share: SHARE, is_public: true }} onClose={() => {}} />);
    expect(screen.getByLabelText("Profile link")).toHaveValue("https://xcelsior.ca/@kestrel");
    const snippet = "[![Xcelsior host @kestrel](https://xcelsior.ca/@kestrel/badge.svg)](https://xcelsior.ca/@kestrel)";
    expect(screen.getByTestId("badge-markdown")).toHaveTextContent(snippet);
    fireEvent.click(screen.getByTestId("copy-markdown"));
    await act(async () => {});
    expect(writeText).toHaveBeenCalledWith(snippet);
    expect(screen.getByTestId("copy-markdown")).toHaveTextContent("Copied");
    expect(screen.getByTestId("copy-link")).toHaveTextContent("Copy");
  });

  it("previews the share card the page published", () => {
    const meta = document.createElement("meta");
    meta.setAttribute("property", "og:image");
    meta.setAttribute("content", "https://xcelsior.ca/u/kestrel/opengraph-image-abc123");
    document.head.appendChild(meta);
    render(<ShareModal profile={{ handle: "kestrel", share: SHARE, is_public: true }} onClose={() => {}} />);
    expect(screen.getByAltText("Share card for @kestrel")).toHaveAttribute("src", "https://xcelsior.ca/u/kestrel/opengraph-image-abc123");
  });

  it("tells the owner a private profile's link works only for them", () => {
    render(<ShareModal profile={{ handle: "kestrel", share: SHARE, is_public: false }} onClose={() => {}} />);
    expect(screen.getByRole("note")).toHaveTextContent("Your profile is private");
    expect(screen.queryByAltText("README badge for @kestrel")).toBeNull();
  });

  it("says so when the clipboard refuses", async () => {
    writeText.mockRejectedValue(new Error("denied"));
    render(<ShareModal profile={{ handle: "kestrel", share: SHARE, is_public: true }} onClose={() => {}} />);
    fireEvent.click(screen.getByTestId("copy-link"));
    await act(async () => {});
    expect(toast.error).toHaveBeenCalledWith("Couldn't copy. Select the text and copy it.");
  });

  it("closes on Escape and from its close button", () => {
    const onClose = vi.fn();
    render(<ShareModal profile={{ handle: "kestrel", share: SHARE, is_public: true }} onClose={onClose} />);
    expect(screen.getByRole("dialog", { name: "Share profile" })).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalledTimes(2);
  });
});
