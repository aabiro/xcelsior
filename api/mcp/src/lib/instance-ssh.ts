import { loadConfig } from "../config.js";

const { sshHost } = loadConfig();

/**
 * Gateway ports are reused by later instances, each with its own host key. A
 * plain `ssh root@host -p port` files every instance under the same
 * known_hosts entry, so the second instance on a port fails with "REMOTE HOST
 * IDENTIFICATION HAS CHANGED". HostKeyAlias gives each instance its own entry.
 */
export function hostKeyAlias(jobId: unknown): string | null {
  return typeof jobId === "string" && /^[A-Za-z0-9_-]{1,64}$/.test(jobId) ? `xcelsior-${jobId}` : null;
}

export function sshConnection(port: unknown, fingerprint: unknown, jobId?: unknown) {
  if (typeof port !== "number" && (typeof port !== "string" || !/^\d+$/.test(port))) return null;
  const publicPort = Number(port);
  if (!Number.isInteger(publicPort) || publicPort < 1 || publicPort > 65535) return null;
  const hostKey =
    typeof fingerprint === "string" && /^SHA256:[A-Za-z0-9+/]{43}$/.test(fingerprint)
      ? fingerprint
      : null;
  const alias = hostKeyAlias(jobId);
  return {
    method: "ssh" as const,
    host: sshHost,
    port: publicPort,
    user: "root",
    command: alias
      ? `ssh -o HostKeyAlias=${alias} root@${sshHost} -p ${publicPort}`
      : `ssh root@${sshHost} -p ${publicPort}`,
    host_key_fingerprint: hostKey,
    host_key_note: hostKey
      ? `Verify the key with ssh-keyscan -p ${publicPort} ${sshHost} 2>/dev/null | ssh-keygen -lf - ` +
        "and compare the SHA256 fingerprint before connecting."
      : "Xcelsior does not yet publish a host-key fingerprint for this endpoint.",
  };
}
