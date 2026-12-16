import releaseFacts from "./release-facts.json";

// The tools the hosted MCP server publishes to a customer. Not typed here and
// not configurable: release-facts.json is written from api/mcp/tool-surface.json
// by api/scripts/generate_release_facts.py, and a test fails when it is stale.
export const MCP_TOOL_COUNT: number = releaseFacts.mcpToolCount;

// The count rounded down to the ten. Prose says "80+ tools" from it
// ("{mcpToolCountFloor}+"), so the claim stays true as tools are added.
export const MCP_TOOL_COUNT_FLOOR: number = releaseFacts.mcpToolCountFloor;

// The checks a host must pass to be verified ("7 checks"): the length of
// VERIFICATION_CHECKS in hosts/verification.py, through the same file.
export const VERIFICATION_CHECK_COUNT: number = releaseFacts.verificationCheckCount;

// The take rate: what Xcelsior keeps of every rental, one rate for every host,
// and what the host keeps. Read from the platform cut in
// billing/provider_settlement.py through the same file. Copy quotes these
// placeholders, never a percentage.
export const TAKE_RATE_PCT: number = releaseFacts.takeRatePct;
export const HOST_KEEP_PCT: number = releaseFacts.hostKeepPct;

// Fills every release-fact placeholder copy may carry. Named for the first one
// it filled; i18n, the server translator and the blog all pass text through it.
export function withMcpToolCount(text: string): string {
  return text
    .replaceAll("{mcpToolCountFloor}", String(MCP_TOOL_COUNT_FLOOR))
    .replaceAll("{mcpToolCount}", String(MCP_TOOL_COUNT))
    .replaceAll("{verificationCheckCount}", String(VERIFICATION_CHECK_COUNT))
    .replaceAll("{takeRatePct}", String(TAKE_RATE_PCT))
    .replaceAll("{hostKeepPct}", String(HOST_KEEP_PCT));
}
