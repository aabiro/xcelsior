/**
 * credentials — the machine-access path agents and scripts use works, and its
 * limits hold: a customer creates an OAuth client, the client gets a token
 * for the scope it was given, the token is refused everything beyond that
 * scope, and once the client is deleted the token stops working.
 *
 * Every SDK, Terraform and CI integration authenticates this way; when it
 * breaks, all of them stop at once. The client is named `synthetic-monitor-*`
 * and deleted in the same test; one a crashed run left behind is deleted at
 * the start of the next.
 */
import { test, expect, json, mask } from "../lib/api";

type Client = { client_id: string; client_name?: string };

test("an OAuth client gets a scoped token, is refused beyond its scope, and is revoked", async ({ session }) => {
  const { clients } = await json<{ clients: Client[] }>(await session.api.get("/api/oauth/clients"));
  for (const stale of clients.filter((c) => (c.client_name ?? "").startsWith("synthetic-monitor"))) {
    await session.api.delete(`/api/oauth/clients/${stale.client_id}`);
  }

  const created = await json<{ client?: Client; client_secret?: string }>(
    await session.api.post("/api/oauth/clients", {
      data: {
        client_name: `synthetic-monitor-${Date.now()}`,
        scopes: ["inference:read"],
        grant_types: ["client_credentials"],
      },
    }),
    [200, 201],
    "creating an OAuth client",
  );
  const clientId = created.client?.client_id ?? "";
  const clientSecret = created.client_secret ?? "";
  mask(clientSecret);
  expect(clientId, "creating an OAuth client answered without a client id").toMatch(/^xoa_/);
  expect(clientSecret, "creating a confidential OAuth client answered without its secret").toBeTruthy();

  let token = "";
  try {
    const issued = await json<{ access_token?: string; token_type?: string }>(
      await session.anon.post("/oauth/token", {
        form: {
          grant_type: "client_credentials",
          client_id: clientId,
          client_secret: clientSecret,
          scope: "inference:read",
        },
      }),
      200,
      "the client_credentials token request",
    );
    token = issued.access_token ?? "";
    mask(token);
    expect(token, "the token endpoint issued no token").toBeTruthy();

    const as = { headers: { Authorization: `Bearer ${token}` } };
    const inScope = await session.anon.get("/api/v2/serverless/preset-token-pricing", as);
    expect(inScope.status(), "the token is refused within its own scope (inference:read)").toBe(200);
    const wallet = await session.anon.get(`/api/billing/wallet/${session.customerId}`, as);
    expect(wallet.status(), "an inference:read token reads the wallet (needs billing:read)").toBe(403);
    const keys = await session.anon.get("/api/agent-keys", as);
    expect(keys.status(), "a machine token reaches an interactive-only route").toBe(403);
  } finally {
    const deleted = await session.api.delete(`/api/oauth/clients/${clientId}`);
    expect(deleted.status(), "the OAuth client could not be deleted").toBe(200);
  }
  const after = await session.anon.get("/api/v2/serverless/preset-token-pricing", {
    headers: { Authorization: `Bearer ${token}` },
  });
  expect(after.status(), "the token still works after its client was deleted").toBe(401);
});
