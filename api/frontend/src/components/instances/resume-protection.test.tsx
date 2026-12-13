import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { ResumeProtection } from "./resume-protection";
import type { Instance } from "@/lib/api";

vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => `T:${key}` }) }));

function instance(resume_protection?: Instance["resume_protection"]): Instance {
  return { job_id: "j1", status: "running", resume_protection } as unknown as Instance;
}

describe("Automatic Resume on the instance page", () => {
  it("tells the renter a protected job continues after a restart", () => {
    render(<ResumeProtection instance={instance({ protected: true, reason: "protected", message: "m" })} />);
    expect(screen.getByText("T:dash.instances.resume_protected")).toBeTruthy();
  });

  it("tells the renter why a job is not protected when it was meant to be", () => {
    render(<ResumeProtection instance={instance({ protected: false, reason: "checkpoint_failed", message: "m" })} />);
    expect(screen.getByText("T:dash.instances.resume_checkpoint_failed")).toBeTruthy();
  });

  it("says nothing on a host that never offered it", () => {
    const { container } = render(
      <ResumeProtection instance={instance({ protected: false, reason: "off", message: "m" })} />,
    );
    expect(container.innerHTML).toBe("");
    const none = render(<ResumeProtection instance={instance()} />);
    expect(none.container.innerHTML).toBe("");
  });
});
