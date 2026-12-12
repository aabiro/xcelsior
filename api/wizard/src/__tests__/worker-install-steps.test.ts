import { describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { WORKER_INSTALL_STEPS, workerInstallerPath } from "../provider-checks.js";

// The wizard sources install.sh and calls its functions by name, so a step
// renamed there would stop every wizard install with "command not found".
const steps = WORKER_INSTALL_STEPS.split("\n")
    .map((line) => line.trim())
    .filter((line) => /^[a-z_]+( \|\| true)?$/.test(line))
    .map((line) => line.split(" ")[0]);

function runSteps(overrides: string): { status: number | null; beacon: boolean } {
    const dir = mkdtempSync(join(tmpdir(), "wizard-steps-"));
    const installer = [
        'MARK="$(dirname "${BASH_SOURCE[0]}")/beacon"',
        ...steps.map((step) => `${step}() { :; }`),
        overrides,
    ].join("\n");
    writeFileSync(join(dir, "install.sh"), installer);
    const run = spawnSync("bash", ["-c", WORKER_INSTALL_STEPS, "xcelsior-worker-install", join(dir, "install.sh")]);
    return { status: run.status, beacon: existsSync(join(dir, "beacon")) };
}

describe("the wizard's worker install", () => {
    it("runs only steps that install.sh defines", () => {
        const installer = readFileSync(workerInstallerPath(), "utf8");
        expect(steps).toContain("install_systemd");
        for (const step of steps) {
            expect(installer, step).toMatch(new RegExp(`^${step}\\(\\) \\{`, "m"));
        }
    });

    it("adds the rental beacon to hosts it sets up", () => {
        expect(steps.at(-1)).toBe("install_beacon");
    });

    it("never fails a working install over the beacon", () => {
        const run = runSteps('systemctl() { return 0; }\ninstall_beacon() { touch "$MARK"; return 1; }');
        expect(run).toEqual({ status: 0, beacon: true });
    });

    it("still fails when the worker is not running, and adds no beacon then", () => {
        const run = runSteps('systemctl() { return 3; }\ninstall_beacon() { touch "$MARK"; }');
        expect(run.status).not.toBe(0);
        expect(run.beacon).toBe(false);
    });
});
