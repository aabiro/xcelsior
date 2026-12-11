import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

const execFile = vi.hoisted(() => vi.fn());
vi.mock("node:child_process", () => ({
    execFile: (...args: unknown[]) => execFile(...args),
}));

import { checkSdkPackage } from "../sdk-checks.js";

describe("SDK install on Windows", () => {
    afterEach(() => {
        execFile.mockReset();
        vi.unstubAllEnvs();
        vi.restoreAllMocks();
    });

    it("does not pass the npm shim to execFile", async () => {
        const root = mkdtempSync(join(tmpdir(), "xcelsior-wizard-"));
        writeFileSync(join(root, "package.json"), "{}\n");
        vi.stubEnv("XCELSIOR_CONFIG_DIR", root);
        vi.spyOn(process, "cwd").mockReturnValue(root);
        const descriptor = Object.getOwnPropertyDescriptor(process, "platform");
        Object.defineProperty(process, "platform", { configurable: true, value: "win32" });
        let calls = 0;
        execFile.mockImplementation((...args: unknown[]) => {
            const callback = args.at(-1) as (error: Error | null, stdout: string, stderr: string) => void;
            calls += 1;
            callback(calls === 1 ? new Error("cannot find module") : null, "", "");
        });
        try {
            const [result] = await checkSdkPackage();
            expect(result?.ok).toBe(true);
            const files = execFile.mock.calls.map((call) => String(call[0]));
            expect(files).toContain("cmd.exe");
            expect(files).not.toContain("npm");
            const install = execFile.mock.calls.find((call) => call[0] === "cmd.exe");
            expect(install?.[1]).toEqual(["/d", "/s", "/c", "npm install @xcelsior-gpu/sdk dotenv"]);
        } finally {
            if (descriptor) Object.defineProperty(process, "platform", descriptor);
        }
    });
});
