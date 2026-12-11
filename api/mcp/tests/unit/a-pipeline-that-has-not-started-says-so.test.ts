import { describe, expect, it } from "vitest";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../../src/client/api.js";
import { registerWorkflowTools } from "../../src/tools/workflows.js";
import { TOOL_SCOPES } from "../../src/auth/scopes.js";

/**
 * A pipeline with no stages stays unfinished, and that is not the same as running.
 *
 * The status route answers execution_status "not_started" and finished false.
 * Reading finished alone made the tool say "Still running" for a pipeline that
 * cannot run.
 */

type Handler = (args: Record<string, unknown>) => Promise<{ content: Array<{ text: string }> }>;

function capture(client: Partial<XcelsiorApiClient>): Handler {
  let handler: Handler | undefined;
  const recorder = {
    registerTool(name: string, _config: unknown, fn: Handler) {
      if (name === "get_pipeline_status") handler = fn;
    },
  } as unknown as McpServer;
  const user = { scopes: [...TOOL_SCOPES.get_pipeline_status.allOf!] } as never;
  registerWorkflowTools(recorder, client as XcelsiorApiClient, user);
  if (!handler) throw new Error("get_pipeline_status was not registered");
  return handler;
}

describe("a pipeline that has not started says so", () => {
  it("does not call a not-started pipeline still running", async () => {
    const handler = capture({
      async get() {
        return {
          finished: false,
          failed: false,
          execution_status: "not_started",
          status_detail: "This pipeline has not started and cannot run yet.",
        };
      },
    });
    const text = (await handler({ plan_id: "plan_1" })).content[0].text;
    expect(text).toContain("This pipeline has not started and cannot run yet.");
    expect(text).not.toContain("Still running");
  });

  it("still says a started pipeline is running until it finishes", async () => {
    const handler = capture({
      async get() {
        return { finished: false, failed: false, execution_status: "running" };
      },
    });
    const text = (await handler({ plan_id: "plan_1" })).content[0].text;
    expect(text).toContain("Still running");
  });
});
