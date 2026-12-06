import { tmpdir } from "node:os";
import { join } from "node:path";

const trimmed = (name: string, fallback = "") => (process.env[name] ?? "").trim() || fallback;

export const settings = {
  baseUrl: trimmed("SYNTHETIC_BASE_URL", "https://xcelsior.ca").replace(/\/+$/, ""),
  mcpUrl: trimmed("SYNTHETIC_MCP_URL", "https://mcp.xcelsior.ca/mcp"),
  email: trimmed("SYNTHETIC_EMAIL"),
  password: process.env.SYNTHETIC_PASSWORD ?? "",
  outputDir: trimmed("SYNTHETIC_OUTPUT_DIR", "results"),
  /** Set only by the alert drill: "fail" or "pass". */
  drill: trimmed("SYNTHETIC_DRILL"),
};

/**
 * The browser session the console check reuses. Kept out of the output
 * directory on purpose: that directory is uploaded when a run fails, and this
 * file holds live session cookies.
 */
export const SESSION_FILE = join(trimmed("RUNNER_TEMP", tmpdir()), "xcelsior-synthetic-session.json");

export function requireAccount(): { email: string; password: string } {
  if (!settings.email || !settings.password) {
    throw new Error(
      "SYNTHETIC_EMAIL and SYNTHETIC_PASSWORD must name the dedicated test account; " +
        "a check that cannot sign in reports that, rather than pretending",
    );
  }
  return { email: settings.email, password: settings.password };
}

/** Money is integer micros everywhere in the API; this is the display unit. */
export const microsToDollars = (micros: number) => micros / 1_000_000;
