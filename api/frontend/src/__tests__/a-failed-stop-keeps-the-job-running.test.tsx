import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { toast } from "sonner";
import { ServerlessJobRunner } from "@/features/serverless/serverless-job-runner";

vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));
vi.mock("posthog-js", () => ({ default: { capture: vi.fn() } }));
vi.mock("@/features/serverless/resource-telemetry", () => ({ WorkerTelemetryStrip: () => null }));
vi.mock("@/features/serverless/worker-logs-modal", () => ({ WorkerLogsModal: () => null }));

const cancelServerlessJob = vi.fn();

vi.mock("@/lib/api", () => ({
  warmServerlessEndpoint: vi.fn().mockResolvedValue({
    warm: { endpoint_id: "ep", state: "ready", ready_count: 1, booting_count: 0, active_count: 0, workers: [] },
  }),
  runServerlessTestJob: vi.fn().mockResolvedValue({ id: "job-1", status: "running" }),
  cancelServerlessJob: (...args: unknown[]) => cancelServerlessJob(...args),
  createServerlessJobStream: () => ({ close() {}, addEventListener() {} }),
}));

describe("stopping a serverless job", () => {
  it("keeps the job running and shows the error when cancel fails", async () => {
    cancelServerlessJob.mockRejectedValue(new Error("cancel refused"));
    render(
      <ServerlessJobRunner
        canWrite
        endpoint={{ endpoint_id: "ep", model_name: "demo", status: "ready" } as never}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Run Async/ }));
    const stop = await screen.findByRole("button", { name: /Stop/ });
    fireEvent.click(stop);
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("cancel refused"));
    expect(screen.getByRole("button", { name: /Stop/ })).toBeInTheDocument();
  });
});
