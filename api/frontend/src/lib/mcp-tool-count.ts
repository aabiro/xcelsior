import releaseFacts from "./release-facts.json";

// The tools the hosted MCP server publishes to a customer. Not typed here and
// not configurable: release-facts.json is written from api/mcp/tool-surface.json
// by api/scripts/generate_release_facts.py, and a test fails when it is stale.
export const MCP_TOOL_COUNT: number = releaseFacts.mcpToolCount;

// The checks a host must pass to be verified ("7 checks"): the length of
// VERIFICATION_CHECKS in hosts/verification.py, through the same file.
export const VERIFICATION_CHECK_COUNT: number = releaseFacts.verificationCheckCount;

// What a host keeps of a charge: at the first ladder tier, at the top one, and
// in the new provider's 0% window (its length in days). Read from the default
// platform cut, hosts/ladder.py's tier cuts and the scheduler's window, through
// the same file. Copy quotes these placeholders, never a percentage.
export const KEEP_START_PCT: number = releaseFacts.keepStartPct;
export const KEEP_TOP_PCT: number = releaseFacts.keepTopPct;
export const INTRO_FEE_DAYS: number = releaseFacts.introFeeDays;

// Fills every release-fact placeholder copy may carry. Named for the first one
// it filled; i18n, the server translator and the blog all pass text through it.
export function withMcpToolCount(text: string): string {
  return text
    .replaceAll("{mcpToolCount}", String(MCP_TOOL_COUNT))
    .replaceAll("{verificationCheckCount}", String(VERIFICATION_CHECK_COUNT))
    .replaceAll("{keepStartPct}", String(KEEP_START_PCT))
    .replaceAll("{keepTopPct}", String(KEEP_TOP_PCT))
    .replaceAll("{introFeeDays}", String(INTRO_FEE_DAYS));
}
