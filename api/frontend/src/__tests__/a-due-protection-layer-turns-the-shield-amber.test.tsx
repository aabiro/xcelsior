import { describe, it, expect, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import type { Protection, ProtectionLayer } from "@/lib/profile-api";

vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { ProtectionSection, protectionView } from "@/features/profile/protection";
import { makeProfile } from "./_profile-sections";

const AT = "2026-12-07T10:00:00Z";

function layers(stack: Partial<ProtectionLayer> = {}): Protection {
  return {
    checked_at: AT,
    layers: [
      { key: "hardware", status: "ok", checked_at: AT, evidence: { gpus_matched: 2 } },
      {
        key: "stack",
        status: "ok",
        checked_at: AT,
        evidence: { runc: "1.2.6", container_toolkit: "1.17.8", driver: "570.144", docker: "28.1.1" },
        ...stack,
      },
      { key: "worker", status: "ok", checked_at: AT, evidence: { worker_version: "2.4.9", signature_valid: true } },
      { key: "container", status: "ok", checked_at: AT, evidence: {} },
      { key: "volumes", status: "ok", checked_at: AT, evidence: {} },
    ],
  };
}

describe("the protection shield", () => {
  it("reads five of five and lists only the proof the worker reported", () => {
    render(<ProtectionSection profile={makeProfile({ protection: layers() })} />);
    const section = screen.getByTestId("shield").closest("section")!;
    expect(section).toHaveAttribute("data-state", "ok");
    expect(screen.getByTestId("shield-count")).toHaveTextContent("5");
    expect(screen.getByText("Layers current")).toBeInTheDocument();
    expect(screen.getByText(/2 GPU UUIDs match/)).toBeInTheDocument();
    expect(screen.getByText(/runc 1\.2\.6/)).toBeInTheDocument();
    expect(screen.getByText(/Worker 2\.4\.9/)).toBeInTheDocument();
    expect(screen.queryByText(/Update due/)).not.toBeInTheDocument();
    expect(section.querySelectorAll("[data-layer] .warn, [data-layer].warn")).toHaveLength(0);
  });

  it("turns one layer amber, counts four of five and says free GPUs are held back when the stack is due", () => {
    const protection = layers({
      status: "due",
      evidence: { runc: "1.2.6", container_toolkit: "1.17.3", container_toolkit_required: "1.17.8", driver: "570.144" },
    });
    expect(protectionView(protection)).toMatchObject({ ok: 4, due: 1, anyDue: true, allOk: false });

    render(<ProtectionSection profile={makeProfile({ protection })} />);
    const section = screen.getByTestId("shield").closest("section")!;
    expect(section).toHaveAttribute("data-state", "due");
    expect(screen.getByTestId("shield-count")).toHaveTextContent("4");
    expect(screen.getByText("Current · 1 due")).toBeInTheDocument();

    const stackLayer = section.querySelector('[data-layer="stack"]')!;
    expect(stackLayer.getAttribute("class")).toMatch(/\bwarn\b/);
    expect(section.querySelector('[data-layer="hardware"]')!.getAttribute("class")).not.toMatch(/\bwarn\b/);

    const row = section.querySelector('[data-row="stack"]') as HTMLElement;
    expect(within(row).getByText("Update due")).toBeInTheDocument();
    expect(row.getAttribute("title")).toMatch(/Free GPUs are held back until it passes/);
    expect(within(row).getByText(/Toolkit 1\.17\.3/)).toBeInTheDocument();
    expect(within(row).getByText(/Needs 1\.17\.8\+/)).toBeInTheDocument();
  });

  it("never fills in proof the worker did not send", () => {
    const protection: Protection = {
      checked_at: null,
      layers: [{ key: "hardware", status: "unknown", checked_at: null, evidence: {} }],
    };
    render(<ProtectionSection profile={makeProfile({ protection })} />);
    const section = screen.getByTestId("shield").closest("section")!;
    expect(section).toHaveAttribute("data-state", "partial");
    expect(screen.getAllByText("Not reported yet")).toHaveLength(5);
    expect(screen.queryByText(/LUKS2/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Never privileged · GPU fenced/)).not.toBeInTheDocument();
  });

  it("shows nothing for an account with no host to protect", () => {
    const { container } = render(<ProtectionSection profile={makeProfile({ protection: null, host: null })} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("gives the owner the verification docs and a visitor a way to report a concern about this host", () => {
    const { unmount } = render(<ProtectionSection profile={makeProfile({ protection: layers(), is_owner: true })} />);
    expect(screen.getByRole("link", { name: /How verification works/ })).toHaveAttribute("href", "https://docs.xcelsior.ca/security");
    expect(screen.queryByText("Report a concern")).not.toBeInTheDocument();
    unmount();

    render(<ProtectionSection profile={makeProfile({ protection: layers(), handle: "octo" })} />);
    const report = screen.getByText("Report a concern").closest("a")!;
    expect(report.getAttribute("href")).toContain("mailto:support@xcelsior.ca");
    expect(decodeURIComponent(report.getAttribute("href")!)).toContain("Concern about @octo");
    expect(screen.queryByText(/How verification works/)).not.toBeInTheDocument();
  });

  it("shows the uptime credit only when the host has an SLA target", () => {
    const { unmount } = render(<ProtectionSection profile={makeProfile({ protection: layers() })} />);
    expect(screen.queryByText("Uptime credits")).not.toBeInTheDocument();
    unmount();
    const profile = makeProfile({ protection: layers() });
    profile.facts.sla_target_pct = 99.5;
    render(<ProtectionSection profile={profile} />);
    expect(screen.getByText("Uptime credits")).toBeInTheDocument();
    expect(screen.getByText("99.5% SLA")).toBeInTheDocument();
  });
});
