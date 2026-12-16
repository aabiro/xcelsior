// A host with more than one GPU picks which one the worker uses, then whether
// to rent out the others. One GPU: no question, and no XCELSIOR_GPU_UUIDS.

import { describe, it, expect } from "vitest";
import { WIZARD_STEPS } from "../wizard-flow.js";
import {
    HOST_GPUS_ANSWER, hostGpuAlsoOptions, hostGpuCount, hostGpuOptions, hostGpuPrompt,
    offeredGpuUuids, pickedHostGpu, storedHostGpus,
} from "../host-gpus.js";
import { buildWorkerEnvContent, parseHostGpus, type HostGpu } from "../provider-checks.js";

const RTX_4090 = "GPU-aaaaaaaa-1111-2222-3333-444444444444";
const RTX_3060 = "GPU-bbbbbbbb-1111-2222-3333-444444444444";
const SMI = `0, ${RTX_4090}, NVIDIA GeForce RTX 4090, 24564\n1, ${RTX_3060}, NVIDIA GeForce RTX 3060, 12288\n`;

function answersWith(gpus: HostGpu[], extra: Record<string, string> = {}) {
    return { mode: "provide", [HOST_GPUS_ANSWER]: JSON.stringify(gpus), ...extra };
}

const step = (id: string) => {
    const found = WIZARD_STEPS.find((s) => s.id === id);
    if (!found) throw new Error(`no step ${id}`);
    return found;
};

describe("the GPUs on this machine", () => {
    it("reads every GPU nvidia-smi lists, in its order", () => {
        expect(parseHostGpus(SMI)).toEqual([
            { index: 0, uuid: RTX_4090, name: "NVIDIA GeForce RTX 4090", total_vram_gb: 24 },
            { index: 1, uuid: RTX_3060, name: "NVIDIA GeForce RTX 3060", total_vram_gb: 12 },
        ]);
    });

    it("skips a line that is not a GPU and reads nothing from no output", () => {
        expect(parseHostGpus(`0, not-a-uuid, Something, 100\n${SMI}`)).toHaveLength(2);
        expect(parseHostGpus(null)).toEqual([]);
        expect(parseHostGpus("")).toEqual([]);
    });
});

describe("which GPU the worker uses", () => {
    const two = parseHostGpus(SMI);

    it("asks only on a machine with more than one GPU", () => {
        const ask = step("host-gpu").condition!;
        const also = step("host-gpu-also").condition!;
        expect(ask(answersWith(two))).toBe(true);
        expect(also(answersWith(two))).toBe(true);
        expect(ask(answersWith(two.slice(0, 1)))).toBe(false);
        expect(also(answersWith(two.slice(0, 1)))).toBe(false);
        expect(ask({ mode: "rent", [HOST_GPUS_ANSWER]: JSON.stringify(two) })).toBe(false);
    });

    it("asks before the install, so the worker's first report names every GPU it rents out", () => {
        const order = WIZARD_STEPS.map((s) => s.id);
        expect(order.indexOf("host-gpu")).toBe(order.indexOf("gpu-detect") + 1);
        expect(order.indexOf("host-gpu")).toBeLessThan(order.indexOf("benchmark"));
        expect(order.indexOf("host-gpu-also")).toBeLessThan(order.indexOf("worker-install"));
    });

    it("says how many it found and lists each by index, name and memory", () => {
        expect(hostGpuPrompt(two)).toBe(
            "We've detected 2 GPUs. Which one do you want to use for the worker install?",
        );
        expect(hostGpuOptions(two)).toEqual([
            { label: "GPU 0: RTX 4090 · 24 GB", value: RTX_4090 },
            { label: "GPU 1: RTX 3060 · 12 GB", value: RTX_3060 },
        ]);
    });

    it("names the other GPU when it asks whether to rent it out too", () => {
        const options = hostGpuAlsoOptions(answersWith(two, { "host-gpu": RTX_3060 }));
        expect(options.map((o) => o.value)).toEqual(["yes", "no"]);
        expect(options[0].label).toBe("Yes, rent out the RTX 4090 too");
        expect(options[1].label).toBe("No, keep it for my own work");
    });

    it("reads a stored list back, and nothing from a damaged one", () => {
        expect(storedHostGpus(answersWith(two))).toEqual(two);
        expect(hostGpuCount({ [HOST_GPUS_ANSWER]: "{not json" })).toBe(0);
        expect(hostGpuCount({})).toBe(0);
        expect(pickedHostGpu(answersWith(two))?.uuid).toBe(RTX_4090);
        expect(pickedHostGpu(answersWith(two, { "host-gpu": RTX_3060 }))?.uuid).toBe(RTX_3060);
    });
});

describe("what the worker is told to rent out", () => {
    const two = parseHostGpus(SMI);

    it("is the picked GPU alone when the host keeps the other", () => {
        expect(offeredGpuUuids(answersWith(two, { "host-gpu": RTX_3060, "host-gpu-also": "no" })))
            .toEqual([RTX_3060]);
    });

    it("is every GPU when the host says yes to the other", () => {
        expect(offeredGpuUuids(answersWith(two, { "host-gpu": RTX_3060, "host-gpu-also": "yes" })))
            .toEqual([RTX_4090, RTX_3060]);
    });

    it("is nothing on a one-GPU machine, so the worker offers every GPU as before", () => {
        expect(offeredGpuUuids(answersWith(two.slice(0, 1)))).toEqual([]);
        const env = buildWorkerEnvContent({
            hostId: "host-1", apiUrl: "https://xcelsior.ca", hostIp: "100.127.0.6",
            hostSshUser: "provider", apiToken: "token", gpuUuids: [],
        });
        expect(env).not.toContain("XCELSIOR_GPU_UUIDS");
    });

    it("is written to worker.env as one comma-separated setting", () => {
        const env = buildWorkerEnvContent({
            hostId: "host-1", apiUrl: "https://xcelsior.ca", hostIp: "100.127.0.6",
            hostSshUser: "provider", apiToken: "token", gpuUuids: [RTX_4090, RTX_3060],
        });
        expect(env).toContain(`XCELSIOR_GPU_UUIDS=${RTX_4090},${RTX_3060}\n`);
    });

    it("refuses anything that is not a GPU UUID", () => {
        expect(() => buildWorkerEnvContent({
            hostId: "host-1", apiUrl: "https://xcelsior.ca", hostIp: "100.127.0.6",
            hostSshUser: "provider", gpuUuids: ["GPU-x\nXCELSIOR_API_TOKEN=stolen"],
        })).toThrow("Unsupported characters");
    });
});
