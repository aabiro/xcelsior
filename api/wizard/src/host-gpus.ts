// host-gpus.ts — Which of this machine's GPUs the worker rents out.
//
// On a machine with more than one GPU the wizard asks which one the worker
// uses, and then whether to rent out the others too. A GPU left out stays the
// host's: the worker's XCELSIOR_GPU_UUIDS names only the GPUs it offers, and
// it never reports, benchmarks or rents out another. One GPU: no question, and
// no setting (the worker offers every GPU, as before).

import type { SelectOption } from "./wizard-flow.js";
import type { HostGpu } from "./provider-checks.js";

type Answers = Record<string, string | string[]>;

/** The answer key holding the GPUs the gpu-detect step found, as JSON. */
export const HOST_GPUS_ANSWER = "_host_gpus";

export function storedHostGpus(answers: Answers): HostGpu[] {
    const raw = answers[HOST_GPUS_ANSWER];
    if (typeof raw !== "string" || !raw) return [];
    try {
        const parsed: unknown = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        return parsed.filter((g): g is HostGpu =>
            !!g && typeof g === "object"
            && typeof (g as HostGpu).uuid === "string"
            && typeof (g as HostGpu).name === "string"
            && typeof (g as HostGpu).index === "number");
    } catch {
        return [];
    }
}

export function hostGpuCount(answers: Answers): number {
    return storedHostGpus(answers).length;
}

function shortName(name: string): string {
    return name.replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "").trim();
}

function describe(gpu: HostGpu): string {
    return gpu.total_vram_gb > 0 ? `${shortName(gpu.name)} · ${gpu.total_vram_gb} GB` : shortName(gpu.name);
}

/** "We've detected 2 GPUs. Which one ...?" */
export function hostGpuPrompt(gpus: HostGpu[]): string {
    return `We've detected ${gpus.length} GPUs. Which one do you want to use for the worker install?`;
}

export function hostGpuOptions(gpus: HostGpu[]): SelectOption[] {
    return gpus.map((gpu) => ({ label: `GPU ${gpu.index}: ${describe(gpu)}`, value: gpu.uuid }));
}

/** The GPU the host picked, or the first one when it has not picked (one GPU, or none yet). */
export function pickedHostGpu(answers: Answers): HostGpu | undefined {
    const gpus = storedHostGpus(answers);
    const picked = answers["host-gpu"];
    return gpus.find((g) => g.uuid === picked) ?? gpus[0];
}

export function otherHostGpus(answers: Answers): HostGpu[] {
    const picked = pickedHostGpu(answers);
    return storedHostGpus(answers).filter((g) => g.uuid !== picked?.uuid);
}

export function hostGpuAlsoOptions(answers: Answers): SelectOption[] {
    const others = otherHostGpus(answers);
    const what = others.length === 1 ? `the ${shortName(others[0].name)}` : `the other ${others.length}`;
    return [
        { label: `Yes, rent out ${what} too`, value: "yes" },
        { label: `No, keep ${others.length === 1 ? "it" : "them"} for my own work`, value: "no" },
    ];
}

/**
 * What the worker's XCELSIOR_GPU_UUIDS should say: the picked GPU, plus the
 * others when the host said yes. Empty on a one-GPU machine, so the setting is
 * not written and the worker offers every GPU, as before.
 */
export function offeredGpuUuids(answers: Answers): string[] {
    const gpus = storedHostGpus(answers);
    if (gpus.length < 2) return [];
    if (answers["host-gpu-also"] === "yes") return gpus.map((g) => g.uuid);
    const picked = pickedHostGpu(answers);
    return picked ? [picked.uuid] : [];
}
