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
  /** A second customer, for the tenancy check: its records must be out of the first's reach. */
  tenantB: { email: trimmed("SYNTHETIC_TENANT_B_EMAIL"), password: process.env.SYNTHETIC_TENANT_B_PASSWORD ?? "" },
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

export function requireTenantB(): { email: string; password: string } {
  const { email, password } = settings.tenantB;
  if (!email || !password) {
    throw new Error(
      "SYNTHETIC_TENANT_B_EMAIL and SYNTHETIC_TENANT_B_PASSWORD must name the second test customer " +
        "(site-audit-b@xcelsior.ca); without it no cross-tenant read is tried",
    );
  }
  return { email, password };
}
