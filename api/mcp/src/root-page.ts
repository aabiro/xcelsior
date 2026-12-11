import { readFileSync } from "node:fs";

/** Customer tools published in tool-surface.json, the same file the release facts read. */
export function customerToolCount(surfaceJson: string): number {
  const tools = JSON.parse(surfaceJson).tools;
  if (!Array.isArray(tools)) throw new Error("tool surface has no tools array");
  return tools.length;
}

/** Fill {mcpToolCount} from that count. Other braces stay as written. */
export function renderRootPage(html: string, toolCount: number): string {
  return html.replaceAll("{mcpToolCount}", String(toolCount));
}

export function loadRootPage(assetUrl: URL, surfaceUrl: URL): string | null {
  let html: string;
  let surface: string;
  try {
    html = readFileSync(assetUrl, "utf8");
    surface = readFileSync(surfaceUrl, "utf8");
  } catch {
    return null;
  }
  return renderRootPage(html, customerToolCount(surface));
}
