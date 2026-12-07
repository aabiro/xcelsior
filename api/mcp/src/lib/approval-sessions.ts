import { createHash, randomUUID } from "node:crypto";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { InitializeRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import type { AuthUser } from "../auth/bearer.js";

const PREFIX = "approval-";
const IDLE_MS = 30 * 60 * 1000;
const MAX_SESSIONS = 1024;
const MAX_PER_PRINCIPAL = 8;

interface ApprovalSession {
  id: string;
  transport: StreamableHTTPServerTransport;
  principal: string;
  authorization: string;
  active: number;
  lastUsed: number;
}

export function approvalSessionHeader(value: string | string[] | undefined): string | undefined {
  return typeof value === "string" && value.startsWith(PREFIX) ? value : undefined;
}

export function wantsApprovalSession(body: unknown): boolean {
  const request = InitializeRequestSchema.safeParse(body);
  // Codex advertises URL elicitation explicitly on its 2025-06-18 handshake.
  // The advertised capability determines whether that client can open a URL.
  return request.success && request.data.params.capabilities.elicitation?.url != null;
}

/** Retain sessions only for clients that negotiated URL-mode elicitation. */
export class ApprovalSessions {
  private readonly sessions = new Map<string, ApprovalSession>();

  private authorization(bearer: string, user: AuthUser): string {
    // The session's server captures API authorization and workspace at
    // initialize. Revalidate both on every HTTP request before dispatching.
    return createHash("sha256").update(JSON.stringify([
      bearer, user.subject, user.user_id, user.customer_id, user.workspace_id,
      user.team_id, user.client_id, user.auth_type, user.grant_type, user.platform_admin,
      [...(user.scopes ?? [])].sort(),
    ])).digest("hex");
  }

  private expired(session: ApprovalSession, now: number): boolean {
    return session.active === 0 && now - session.lastUsed >= IDLE_MS;
  }

  async open(bearer: string, user: AuthUser, principal: string): Promise<ApprovalSession | undefined> {
    const now = Date.now();
    let principalSessions = 0;
    const closing = [];
    for (const session of this.sessions.values()) {
      if (this.expired(session, now)) closing.push(this.close(session));
      else if (session.principal === principal) principalSessions += 1;
    }
    // The ordinary preview still carries its approval link at capacity.
    if (this.sessions.size >= MAX_SESSIONS || principalSessions >= MAX_PER_PRINCIPAL) {
      await Promise.all(closing);
      return;
    }

    const id = PREFIX + randomUUID();
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: () => id });
    const session = {
      id, transport, principal, authorization: this.authorization(bearer, user),
      active: 0, lastUsed: now,
    };
    transport.onclose = () => { this.sessions.delete(id); };
    this.sessions.set(id, session);
    await Promise.all(closing);
    return session;
  }

  async find(id: string, bearer: string, user: AuthUser): Promise<ApprovalSession | undefined> {
    const session = this.sessions.get(id);
    if (!session || session.authorization !== this.authorization(bearer, user)) return;
    if (this.expired(session, Date.now())) {
      await this.close(session);
      return;
    }
    return session;
  }

  async close(session: ApprovalSession): Promise<void> {
    if (this.sessions.delete(session.id)) await session.transport.close();
  }

  async drain(): Promise<void> {
    await Promise.all([...this.sessions.values()].map((session) => this.close(session)));
  }
}
