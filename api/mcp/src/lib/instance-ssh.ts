import { loadConfig } from "../config.js";

const { sshHost } = loadConfig();

export function sshConnection(port: unknown, fingerprint: unknown) {
  if (typeof port !== "number" && (typeof port !== "string" || !/^\d+$/.test(port))) return null;
  const publicPort = Number(port);
  if (!Number.isInteger(publicPort) || publicPort < 1 || publicPort > 65535) return null;
  const hostKey =
    typeof fingerprint === "string" && /^SHA256:[A-Za-z0-9+/]{43}$/.test(fingerprint)
      ? fingerprint
      : null;
  return {
    method: "ssh" as const,
    host: sshHost,
    port: publicPort,
    user: "root",
    command: `ssh root@${sshHost} -p ${publicPort}`,
    host_key_fingerprint: hostKey,
    host_key_note: hostKey
      ? `Verify the key with ssh-keyscan -p ${publicPort} ${sshHost} 2>/dev/null | ssh-keygen -lf - ` +
        "and compare the SHA256 fingerprint before connecting."
      : "Xcelsior does not yet publish a host-key fingerprint for this endpoint.",
  };
}
