/**
 * tls — every public hostname presents a valid certificate for its own name,
 * with at least a week left.
 *
 * Certificates renew themselves about a month ahead; one with under a week
 * left means renewal has been failing for weeks, and needs a person now.
 * Breaks with no deploy at all, which is why it is checked on a clock.
 */
import { connect, type PeerCertificate } from "node:tls";
import { test, expect } from "@playwright/test";
import { settings } from "../lib/env";

const MIN_DAYS = 7;
const HOSTS = Array.from(new Set([new URL(settings.baseUrl).hostname, new URL(settings.mcpUrl).hostname]));

function certificate(host: string): Promise<PeerCertificate> {
  return new Promise((resolve, reject) => {
    // rejectUnauthorized (the default) verifies the chain and the hostname, so
    // a wrong-name or self-signed certificate fails here, as it would for a user.
    const socket = connect({ host, port: 443, servername: host, timeout: 15_000 }, () => {
      const cert = socket.getPeerCertificate();
      socket.end();
      resolve(cert);
    });
    socket.on("timeout", () => socket.destroy(new Error(`TLS handshake with ${host} timed out`)));
    socket.on("error", reject);
  });
}

for (const host of HOSTS) {
  test(`${host} has a valid certificate with at least ${MIN_DAYS} days left`, async () => {
    const cert = await certificate(host);
    const days = (new Date(cert.valid_to).getTime() - Date.now()) / 86_400_000;
    expect(days, `${host} certificate expires ${cert.valid_to} (${days.toFixed(1)} days)`).toBeGreaterThanOrEqual(MIN_DAYS);
  });
}
