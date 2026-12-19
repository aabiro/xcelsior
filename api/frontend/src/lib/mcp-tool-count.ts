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

// What a host keeps of every rental, as short copy writes it: "80%" while every
// host pays the same take, "80% to 88%" while the take ladder's levels differ.
// Written from the pricing config in force through the same file. Copy quotes
// {hostKeepShare} (French: {hostKeepShareFr}), never a percentage, and only
// where the figure helps; elsewhere it points to the billing page.
export const HOST_KEEP_SHARE: string = releaseFacts.hostKeepShare;
export const HOST_KEEP_SHARE_FR: string = releaseFacts.hostKeepShareFr;

// Fills every release-fact placeholder copy may carry. Named for the first one
// it filled; i18n, the server translator and the blog all pass text through it.
export function withMcpToolCount(text: string): string {
  return text
    .replaceAll("{mcpToolCountFloor}", String(MCP_TOOL_COUNT_FLOOR))
    .replaceAll("{mcpToolCount}", String(MCP_TOOL_COUNT))
    .replaceAll("{verificationCheckCount}", String(VERIFICATION_CHECK_COUNT))
    .replaceAll("{hostKeepShareFr}", HOST_KEEP_SHARE_FR)
    .replaceAll("{hostKeepShare}", HOST_KEEP_SHARE);
}
