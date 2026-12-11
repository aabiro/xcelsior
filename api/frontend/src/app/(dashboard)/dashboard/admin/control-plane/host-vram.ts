/** A host that has not reported memory is unknown. Zero is not 24 GB. */
export function knownVramGb(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

export function sumKnownVram(hosts: { vram_gb?: number | null }[]): number {
  return hosts.reduce((sum, host) => sum + (knownVramGb(host.vram_gb) ?? 0), 0);
}
