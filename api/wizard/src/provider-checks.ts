// Provider-side local checks — GPU detection, benchmarks, verification.
// Shells out to nvidia-smi, ping, and Python (torch) for FP16 matmul benchmarks.

import { execFile } from "node:child_process";
import { explainInstallFailure, HOST_FAIL_HOST_IP, linuxRequiredMessage } from "./host-requirements.js";
import type { CheckResult } from "./checks.js";
import { promisify } from "node:util";
import { configDirectory, writePrivateFile } from "./config-files.js";
import { fileURLToPath } from "node:url";
import { isIP } from "node:net";

const exec = promisify(execFile);

// ── Version requirements (mirrors security.py MINIMUM_VERSIONS) ──────

export const MINIMUM_VERSIONS: Record<string, string> = {
    runc: "1.1.12",
    nvidia_toolkit: "1.17.8",
    nvidia_driver: "550.0",
    docker: "24.0.0",
};

/** Actionable remediation hints for check failures (A9). */
export const CHECK_REMEDIATION: Record<string, string> = {
    docker: "Install Docker 24+ and add your user to the docker group: sudo usermod -aG docker $USER",
    nvidia_driver: "Install NVIDIA driver 550+: https://www.nvidia.com/Download/index.aspx",
    nvidia_toolkit: "Install NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html",
    runc: "Upgrade runc to >= 1.1.12 via your distro packages or containerd",
    network: "Open outbound HTTPS (443) and ensure mesh (Tailscale) or public IP is reachable",
    benchmark: "Verify GPU is not throttled; check nvidia-smi and thermal limits",
    verify: "Re-run verification after fixing failed checks listed above",
    "host-register": "Confirm OAuth/API credentials in ~/.xcelsior/token.json and scheduler URL",
    "worker-install": "Run: curl -fsSL https://xcelsior.ca/install.sh | bash -s -- --agent-only",
};

// ── Verification thresholds (mirrors verification.py) ────────────────

/**
 * The server's thresholds (`hosts/verification.py::VERIFICATION_THRESHOLDS`),
 * mirrored for the local readiness check. `tests/test_verification_claims.py`
 * fails if any of these drifts from the server's value.
 */
export const VERIFICATION_THRESHOLDS = {
    min_pcie_bandwidth_gbps: 2.0,
    max_gpu_temp_celsius: 90,
    max_vram_deviation_pct: 5.0,
    min_cuda_compute_capability: 7.0,
    max_network_loss_pct: 2.0,
    max_network_jitter_ms: 50.0,
    min_network_throughput_mbps: 100.0,
};

// ── Types ────────────────────────────────────────────────────────────

export interface VersionCheck {
    component: string;
    version: string | null;
    minimum: string;
    passed: boolean;
}

export interface GpuInfo {
    gpu_model: string;
    total_vram_gb: number;
    free_vram_gb: number;
    serial: string;
    uuid: string;
    pci_bus_id: string;
    driver_version: string;
    compute_capability: string;
}

export interface BenchmarkResult {
    tflops: number;
    pcie_bandwidth_gbps: number;
    pcie_h2d_gbps: number;
    pcie_d2h_gbps: number;
    gpu_temp_celsius: number;
    gpu_temp_avg_celsius: number;
    gpu_temp_samples: number;
    gpu_model: string;
    total_vram_gb: number;
    compute_capability: string;
    cuda_version: string;
    driver_version: string;
    xcu_score: number;
    elapsed_s: number;
    error?: string;
}

export interface NetworkBenchResult {
    latency_avg_ms: number;
    latency_min_ms: number;
    latency_max_ms: number;
    jitter_ms: number;
    packet_loss_pct: number;
    throughput_mbps: number;
}

export interface VerificationCheck {
    name: string;
    passed: boolean;
    detail: string;
    threshold?: string;
    actual?: string;
}

export interface VerificationReport {
    checks: VerificationCheck[];
    allPassed: boolean;
    gpu_fingerprint: string;
    benchmark: BenchmarkResult;
    network: NetworkBenchResult;
    versions: VersionCheck[];
}

export interface WizardCheckResult {
    name: string;
    ok: boolean;
    detail: string;
    remediation?: string;
}

export interface ServerVerificationOutcome {
    ok: boolean;
    state: string;
}

/** A skipped or unavailable mandatory benchmark is a hard failure. */
export function benchmarkUnavailableResults(detail: string): WizardCheckResult[] {
    return [{
        name: "Benchmark",
        ok: false,
        detail,
        remediation: CHECK_REMEDIATION.benchmark,
    }];
}

/**
 * Local readiness evidence only. The verify step runs before the host is
 * registered, so the server cannot have decided anything yet; its verdict
 * arrives with the worker's report after installation.
 */
export function buildLocalVerificationResults(report: VerificationReport): WizardCheckResult[] {
    return report.checks.map((check) => ({
        name: check.name,
        ok: check.passed,
        detail: check.detail,
    }));
}

/**
 * Combine local evidence with the server's decision. Local success is never
 * presented as verified when the server is unavailable or returns a
 * non-verified state.
 */
export function buildWizardVerificationResults(
    report: VerificationReport,
    server?: ServerVerificationOutcome,
): WizardCheckResult[] {
    const results = buildLocalVerificationResults(report);

    const verified = server?.ok === true && server.state === "verified";
    results.push({
        name: "Server Verification",
        ok: verified,
        detail: !server
            ? "Unavailable — the host was not verified or admitted"
            : verified
                ? "Verified by the server"
                : `Server state: ${server.state || "unknown"} — the host remains pending`,
    });
    return results;
}

// ── Helpers ──────────────────────────────────────────────────────────

/** @internal exported for testing */
export function parseVersion(raw: string): [number, number, number] {
    const m = raw.match(/(\d+)\.(\d+)\.(\d+)/);
    if (!m) return [0, 0, 0];
    return [Number(m[1]), Number(m[2]), Number(m[3])];
}

/** @internal exported for testing */
export function versionGte(actual: string, minimum: string): boolean {
    const a = parseVersion(actual);
    const b = parseVersion(minimum);
    for (let i = 0; i < 3; i++) {
        if (a[i] > b[i]) return true;
        if (a[i] < b[i]) return false;
    }
    return true;
}

async function run(cmd: string, args: string[], timeout = 10_000): Promise<string | null> {
    try {
        const { stdout } = await exec(cmd, args, { timeout });
        return stdout.trim();
    } catch {
        return null;
    }
}

/** XCU score divisor — normalizes TFLOPS to marketplace compute units */
const XCU_DIVISOR = 10;

// ── 1. Version checks ───────────────────────────────────────────────

export async function checkVersions(onItem?: (v: VersionCheck) => void): Promise<VersionCheck[]> {
    const results: VersionCheck[] = [];
    // Stream each component as it resolves (Part E — line-by-line status).
    const push = (v: VersionCheck) => { results.push(v); onItem?.(v); };

    // runc
    const runcOut = await run("runc", ["--version"]);
    const runcVer = runcOut?.match(/runc version (\S+)/)?.[1] ?? null;
    push({
        component: "runc",
        version: runcVer,
        minimum: MINIMUM_VERSIONS.runc,
        passed: runcVer !== null && versionGte(runcVer, MINIMUM_VERSIONS.runc),
    });

    // Docker
    const dockerOut = await run("docker", ["version", "--format", "{{.Server.Version}}"]);
    push({
        component: "docker",
        version: dockerOut || null,
        minimum: MINIMUM_VERSIONS.docker,
        passed: dockerOut !== null && versionGte(dockerOut, MINIMUM_VERSIONS.docker),
    });

    // NVIDIA driver
    const driverOut = await run("nvidia-smi", [
        "--query-gpu=driver_version", "--format=csv,noheader,nounits",
    ]);
    const driverVer = driverOut?.split("\n")[0]?.trim() ?? null;
    push({
        component: "nvidia_driver",
        version: driverVer,
        minimum: MINIMUM_VERSIONS.nvidia_driver,
        passed: driverVer !== null && versionGte(driverVer, MINIMUM_VERSIONS.nvidia_driver),
    });

    // NVIDIA Container Toolkit
    const ntkOut = await run("nvidia-container-toolkit", ["--version"]);
    const ntkVer = ntkOut?.match(/(\d+\.\d+\.\d+)/)?.[1] ?? null;
    // Fallback: nvidia-container-runtime
    let toolkitVer = ntkVer;
    if (!toolkitVer) {
        const ncrOut = await run("nvidia-container-runtime", ["--version"]);
        toolkitVer = ncrOut?.match(/(\d+\.\d+\.\d+)/)?.[1] ?? null;
    }
    push({
        component: "nvidia_toolkit",
        version: toolkitVer,
        minimum: MINIMUM_VERSIONS.nvidia_toolkit,
        passed: toolkitVer !== null && versionGte(toolkitVer, MINIMUM_VERSIONS.nvidia_toolkit),
    });

    return results;
}

// ── 2. Full GPU detection ───────────────────────────────────────────

/** One GPU on this machine, as the host picks which to rent out. */
export interface HostGpu {
    index: number;
    uuid: string;
    name: string;
    total_vram_gb: number;
}

export const GPU_UUID = /^GPU-[A-Za-z0-9-]{1,100}$/;

/** Every GPU `nvidia-smi` lists, in its order. Empty when none can be read. */
export function parseHostGpus(out: string | null): HostGpu[] {
    if (!out) return [];
    const gpus: HostGpu[] = [];
    for (const line of out.split("\n")) {
        const parts = line.split(",").map((s) => s.trim());
        if (parts.length < 4) continue;
        const index = Number(parts[0]);
        const memory = parseFloat(parts[3]);
        if (!Number.isInteger(index) || !GPU_UUID.test(parts[1]) || !parts[2]) continue;
        gpus.push({
            index,
            uuid: parts[1],
            name: parts[2],
            total_vram_gb: Number.isFinite(memory) ? Math.round(memory / 1024 * 10) / 10 : 0,
        });
    }
    return gpus;
}

export async function detectHostGpus(): Promise<HostGpu[]> {
    return parseHostGpus(await run("nvidia-smi", [
        "--query-gpu=index,uuid,name,memory.total",
        "--format=csv,noheader,nounits",
    ]));
}

/** Full detection of one GPU: the one with `uuid`, or the first one. */
export async function detectGpuFull(uuid?: string): Promise<GpuInfo | null> {
    const fields = [
        "name", "memory.total", "memory.free",
        "serial", "uuid", "pci.bus_id",
        "driver_version", "compute_cap",
    ].join(",");

    const out = await run("nvidia-smi", [
        `--query-gpu=${fields}`,
        "--format=csv,noheader,nounits",
        ...(uuid && GPU_UUID.test(uuid) ? [`--id=${uuid}`] : []),
    ]);

    if (!out) return null;

    const parts = out.split("\n")[0].split(",").map((s) => s.trim());
    if (parts.length < 8) return null;

    return {
        gpu_model: parts[0],
        total_vram_gb: Math.round(parseFloat(parts[1]) / 1024 * 100) / 100,
        free_vram_gb: Math.round(parseFloat(parts[2]) / 1024 * 100) / 100,
        serial: parts[3],
        uuid: parts[4],
        pci_bus_id: parts[5],
        driver_version: parts[6],
        compute_capability: parts[7],
    };
}

// ── 3. Compute benchmark (FP16 matmul + PCIe + thermal) ─────────────

const BENCHMARK_SCRIPT = `
import os, time, json, subprocess

report = {}
try:
    import torch
    if not torch.cuda.is_available():
        print(json.dumps({"error": "no_cuda"}))
        raise SystemExit

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)

    report["gpu_model"] = props.name
    report["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
    report["compute_capability"] = f"{props.major}.{props.minor}"
    report["cuda_version"] = torch.version.cuda or ""
    print("@progress Initializing CUDA on " + props.name, flush=True)

    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        report["driver_version"] = smi.stdout.strip().split("\\n")[0].strip() if smi.returncode == 0 else ""
    except Exception:
        report["driver_version"] = ""

    # FP16 Matmul
    print("@progress FP16 matmul (4096x4096) x50…", flush=True)
    a = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    b = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    for _ in range(5):
        torch.mm(a, b)
    torch.cuda.synchronize()
    iters = 50
    start = time.perf_counter()
    for _ in range(iters):
        torch.mm(a, b)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    flops_per_iter = 2 * 4096**3
    report["tflops"] = round((flops_per_iter * iters) / elapsed / 1e12, 2)
    report["elapsed_s"] = round(elapsed, 3)

    # PCIe Bandwidth
    print("@progress PCIe bandwidth (H2D / D2H)…", flush=True)
    try:
        size_mb = 256
        data_h = torch.randn(size_mb * 1024 * 256, dtype=torch.float32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        data_d = data_h.to(device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = data_d.to("cpu")
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        h2d_gbps = round(size_mb / 1024 / (t1 - t0), 2)
        d2h_gbps = round(size_mb / 1024 / (t2 - t1), 2)
        report["pcie_bandwidth_gbps"] = round((h2d_gbps + d2h_gbps) / 2, 2)
        report["pcie_h2d_gbps"] = h2d_gbps
        report["pcie_d2h_gbps"] = d2h_gbps
        del data_h, data_d
    except Exception as e:
        report["pcie_bandwidth_gbps"] = 0
        report["pcie_error"] = str(e)

    # Thermal Stability (15s sustained load)
    print("@progress Thermal soak (15s sustained load)…", flush=True)
    try:
        temps = []
        stress_start = time.perf_counter()
        while time.perf_counter() - stress_start < 15:
            torch.mm(a, b)
            torch.cuda.synchronize()
            try:
                tsmi = subprocess.run(
                    ["nvidia-smi", "--query-gpu=temperature.gpu",
                     "--format=csv,noheader,nounits",
                     "--id=" + (os.environ.get("CUDA_VISIBLE_DEVICES") or "0")],
                    capture_output=True, text=True, timeout=5,
                )
                if tsmi.returncode == 0:
                    temps.append(float(tsmi.stdout.strip()))
            except Exception:
                pass
            time.sleep(0.5)
        if temps:
            report["gpu_temp_celsius"] = max(temps)
            report["gpu_temp_avg_celsius"] = round(sum(temps) / len(temps), 1)
            report["gpu_temp_samples"] = len(temps)
        else:
            report["gpu_temp_celsius"] = 0
    except Exception as e:
        report["gpu_temp_celsius"] = 0
        report["thermal_error"] = str(e)

    del a, b
    torch.cuda.empty_cache()
    print(json.dumps(report))

except ImportError:
    print(json.dumps({"error": "no_torch"}))
`;

function emptyBenchmark(error: string): BenchmarkResult {
    return {
        tflops: 0, pcie_bandwidth_gbps: 0, pcie_h2d_gbps: 0, pcie_d2h_gbps: 0,
        gpu_temp_celsius: 0, gpu_temp_avg_celsius: 0, gpu_temp_samples: 0,
        gpu_model: "", total_vram_gb: 0, compute_capability: "",
        cuda_version: "", driver_version: "", xcu_score: 0, elapsed_s: 0,
        error,
    };
}

/** Parse the benchmark script's final JSON line into a BenchmarkResult. @internal */
export function parseBenchmarkOutput(stdout: string, stderr = ""): BenchmarkResult {
    const line = stdout
        .trim()
        .split("\n")
        .filter((l) => !l.startsWith("@progress"))
        .pop();
    if (!line) return emptyBenchmark(stderr.trim() || "No output from benchmark script");
    let data: Record<string, number | string>;
    try {
        data = JSON.parse(line);
    } catch {
        return emptyBenchmark(`Unparseable benchmark output: ${line.slice(0, 120)}`);
    }
    if (data.error) return { ...emptyBenchmark(String(data.error)), ...(data as object) } as BenchmarkResult;
    const tflops = Number(data.tflops ?? 0);
    return {
        tflops,
        pcie_bandwidth_gbps: Number(data.pcie_bandwidth_gbps ?? 0),
        pcie_h2d_gbps: Number(data.pcie_h2d_gbps ?? 0),
        pcie_d2h_gbps: Number(data.pcie_d2h_gbps ?? 0),
        gpu_temp_celsius: Number(data.gpu_temp_celsius ?? 0),
        gpu_temp_avg_celsius: Number(data.gpu_temp_avg_celsius ?? 0),
        gpu_temp_samples: Number(data.gpu_temp_samples ?? 0),
        gpu_model: String(data.gpu_model ?? ""),
        total_vram_gb: Number(data.total_vram_gb ?? 0),
        compute_capability: String(data.compute_capability ?? ""),
        cuda_version: String(data.cuda_version ?? ""),
        driver_version: String(data.driver_version ?? ""),
        xcu_score: Math.round(tflops / XCU_DIVISOR * 100) / 100,
        elapsed_s: Number(data.elapsed_s ?? 0),
    };
}

/**
 * Run the GPU compute benchmark. Streams phase markers ("@progress …") emitted
 * by the script to `onPhase` as they occur (FP16 matmul → PCIe → thermal),
 * then resolves with the parsed final result. Uses spawn so phases surface live
 * in the status pane instead of one buffered blob.
 */
export async function runComputeBenchmark(
    onPhase?: (msg: string) => void,
    gpuUuid?: string,
): Promise<BenchmarkResult | null> {
    const { spawn } = await import("node:child_process");
    return new Promise<BenchmarkResult>((resolve) => {
        let stdout = "";
        let stderr = "";
        let lineBuf = "";
        let settled = false;
        const finish = (r: BenchmarkResult) => { if (!settled) { settled = true; resolve(r); } };

        let child;
        try {
            // CUDA sees only the GPU being rented out; nvidia-smi reads the same one.
            const env = gpuUuid && GPU_UUID.test(gpuUuid)
                ? { ...process.env, CUDA_VISIBLE_DEVICES: gpuUuid }
                : process.env;
            child = spawn("python3", ["-c", BENCHMARK_SCRIPT], { timeout: 300_000, env });
        } catch (err) {
            finish(emptyBenchmark(err instanceof Error ? err.message : String(err)));
            return;
        }

        child.stdout?.on("data", (d: Buffer) => {
            const s = d.toString();
            stdout += s;
            lineBuf += s;
            let idx: number;
            while ((idx = lineBuf.indexOf("\n")) >= 0) {
                const line = lineBuf.slice(0, idx);
                lineBuf = lineBuf.slice(idx + 1);
                if (line.startsWith("@progress ")) onPhase?.(line.slice("@progress ".length).trim());
            }
        });
        child.stderr?.on("data", (d: Buffer) => { stderr += d.toString(); });
        child.on("error", (err: Error) => finish(emptyBenchmark(err.message)));
        child.on("close", () => finish(parseBenchmarkOutput(stdout, stderr)));
    });
}

// ── 4. Network benchmark ────────────────────────────────────────────

export async function runNetworkBenchmark(
    schedulerUrl: string,
    onPhase?: (msg: string) => void,
    apiToken?: string,
): Promise<NetworkBenchResult> {
    const result: NetworkBenchResult = {
        latency_avg_ms: 0,
        latency_min_ms: 0,
        latency_max_ms: 0,
        jitter_ms: 0,
        packet_loss_pct: 100,
        throughput_mbps: 0,
    };

    // Extract hostname
    let host: string;
    try {
        host = new URL(schedulerUrl).hostname;
    } catch {
        return result;
    }

    // Ping for latency + jitter + loss (Linux/macOS compatible)
    onPhase?.(`Pinging ${host} (20 packets)…`);
    const isLinux = process.platform === "linux";
    const pingArgs = isLinux
        ? ["-c", "20", "-i", "0.2", "-W", "2", host]
        : ["-c", "20", host]; // macOS: no -i/-W with these semantics
    const pingOut = await run("ping", pingArgs, 30_000);
    if (pingOut) {
        const lossMatch = pingOut.match(/(\d+(?:\.\d+)?)% packet loss/);
        if (lossMatch) result.packet_loss_pct = parseFloat(lossMatch[1]);

        // Linux: rtt min/avg/max/mdev   macOS: round-trip min/avg/max/stddev
        const rttMatch = pingOut.match(
            /(?:rtt|round-trip) min\/avg\/max\/(?:mdev|stddev) = ([\d.]+)\/([\d.]+)\/([\d.]+)\/([\d.]+)/,
        );
        if (rttMatch) {
            result.latency_min_ms = parseFloat(rttMatch[1]);
            result.latency_avg_ms = parseFloat(rttMatch[2]);
            result.latency_max_ms = parseFloat(rttMatch[3]);
            result.jitter_ms = parseFloat(rttMatch[4]);
        }
    }

    // Throughput estimate via HTTP — download a larger payload for meaningful measurement
    onPhase?.("Measuring throughput to the scheduler…");
    try {
        const url = new URL("/api/diagnostics/network-download", schedulerUrl);
        const totalStart = performance.now();
        let totalBytes = 0;
        const ITERATIONS = 2;
        for (let i = 0; i < ITERATIONS; i++) {
            const resp = await fetch(url.toString(), {
                signal: AbortSignal.timeout(20_000),
                headers: apiToken ? { Authorization: `Bearer ${apiToken}` } : {},
                cache: "no-store",
            });
            if (!resp.ok) throw new Error(`Network download returned HTTP ${resp.status}`);
            const body = await resp.arrayBuffer();
            if (body.byteLength !== 8 * 1024 * 1024) throw new Error("Incomplete network diagnostic payload");
            totalBytes += body.byteLength;
        }
        const totalTime = (performance.now() - totalStart) / 1000;
        if (totalTime > 0) {
            result.throughput_mbps = Math.round(totalBytes * 8 / totalTime / 1_000_000 * 100) / 100;
        }
    } catch {
        // throughput test failed — leave at 0
    }

    return result;
}

// ── 5. Run verification checks ──────────────────────────────────────

/** What a thermal sensor that returns nothing shows. Shared with useWizardFlow. */
export const THERMAL_UNREAD_DETAIL =
    "Temperature sensor returned no reading — the server will not verify a host without one";

export function runVerificationChecks(
    gpu: GpuInfo,
    bench: BenchmarkResult,
    network: NetworkBenchResult,
    versions: VersionCheck[],
): VerificationCheck[] {
    const T = VERIFICATION_THRESHOLDS;
    const checks: VerificationCheck[] = [];

    // 1. GPU Identity
    checks.push({
        name: "GPU Identity",
        passed: !!gpu.gpu_model && !!gpu.uuid && gpu.total_vram_gb > 0,
        detail: `${gpu.gpu_model} · ${gpu.total_vram_gb} GB · ${gpu.uuid.slice(0, 12)}...`,
    });

    // 2. CUDA Readiness
    const cc = parseFloat(gpu.compute_capability || bench.compute_capability || "0");
    checks.push({
        name: "CUDA Readiness",
        passed: cc >= T.min_cuda_compute_capability && !!gpu.driver_version,
        detail: `Compute ${cc} · Driver ${gpu.driver_version}`,
        threshold: `≥ ${T.min_cuda_compute_capability}`,
        actual: String(cc),
    });

    // 3. PCIe Bandwidth
    checks.push({
        name: "PCIe Bandwidth",
        passed: bench.pcie_bandwidth_gbps >= T.min_pcie_bandwidth_gbps,
        detail: `${bench.pcie_bandwidth_gbps} GB/s (H2D: ${bench.pcie_h2d_gbps}, D2H: ${bench.pcie_d2h_gbps})`,
        threshold: `≥ ${T.min_pcie_bandwidth_gbps} GB/s`,
        actual: `${bench.pcie_bandwidth_gbps} GB/s`,
    });

    // 4. Thermal Stability — a sensor that reads 0 is unknown, and unknown is
    //    not a pass: the server will not verify the host without a reading.
    const thermalMeasured = bench.gpu_temp_celsius > 0;
    checks.push({
        name: "Thermal Stability",
        passed: thermalMeasured && bench.gpu_temp_celsius <= T.max_gpu_temp_celsius,
        detail: thermalMeasured
            ? `Peak ${bench.gpu_temp_celsius}°C · Avg ${bench.gpu_temp_avg_celsius}°C (${bench.gpu_temp_samples} samples)`
            : THERMAL_UNREAD_DETAIL,
        threshold: `≤ ${T.max_gpu_temp_celsius}°C`,
        actual: thermalMeasured ? `${bench.gpu_temp_celsius}°C` : "N/A",
    });

    // 5. Network Quality
    const netPassed = network.packet_loss_pct <= T.max_network_loss_pct
        && network.jitter_ms <= T.max_network_jitter_ms
        && network.throughput_mbps >= T.min_network_throughput_mbps;
    checks.push({
        name: "Network Quality",
        passed: netPassed,
        detail: `Loss ${network.packet_loss_pct}% · Jitter ${network.jitter_ms}ms · ${network.throughput_mbps} Mbps`,
        threshold: `Loss ≤${T.max_network_loss_pct}%, Jitter ≤${T.max_network_jitter_ms}ms, ≥${T.min_network_throughput_mbps} Mbps`,
    });

    // 6. VRAM Match — the driver's figure against what CUDA sees, within 5%
    //    either way. The server compares against the listing instead, and
    //    adds an allocatable-VRAM probe the local check does not run.
    const vramDeviation = gpu.total_vram_gb > 0
        ? (Math.abs(bench.total_vram_gb - gpu.total_vram_gb) / gpu.total_vram_gb) * 100
        : Infinity;
    checks.push({
        name: "VRAM Match",
        passed: vramDeviation <= T.max_vram_deviation_pct,
        detail: `Driver ${gpu.total_vram_gb} GB · CUDA ${bench.total_vram_gb} GB (${Number.isFinite(vramDeviation) ? vramDeviation.toFixed(1) : "—"}% apart)`,
        threshold: `within ${T.max_vram_deviation_pct}%`,
        actual: Number.isFinite(vramDeviation) ? `${vramDeviation.toFixed(1)}%` : "N/A",
    });

    // 7. Security Posture (all versions meet minimums)
    const allVersionsPass = versions.every((v) => v.passed);
    const failedVersions = versions.filter((v) => !v.passed);
    checks.push({
        name: "Security Posture",
        passed: allVersionsPass,
        detail: allVersionsPass
            ? "All components meet minimum versions"
            : `Failed: ${failedVersions.map((v) => `${v.component} (${v.version ?? "missing"} < ${v.minimum})`).join(", ")}`,
    });

    return checks;
}

// ── 6. Build verification report for POST /agent/verify ─────────────

export function buildVerificationReport(
    gpu: GpuInfo,
    bench: BenchmarkResult,
    network: NetworkBenchResult,
    versions: VersionCheck[],
): VerificationReport {
    const checks = runVerificationChecks(gpu, bench, network, versions);

    return {
        checks,
        allPassed: checks.every((c) => c.passed),
        gpu_fingerprint: `${gpu.gpu_model}:${gpu.uuid}:${gpu.pci_bus_id}`,
        benchmark: bench,
        network,
        versions,
    };
}


// ── 7. Network setup — detect and configure mesh networking ─────────

export interface NetworkSetupResult {
    method: "tailscale" | "headscale" | "public" | "none";
    ip: string;
    detail: string;
}

export async function setupNetworking(): Promise<NetworkSetupResult> {
    const { execSync } = await import("node:child_process");

    // Check if Headscale/Tailscale mesh is available
    const meshResult = detectTailscaleMesh(execSync);
    if (meshResult) return meshResult;

    // Tailscale not found or not connected — offer to install it.
    // The official install script supports Debian/Ubuntu, Fedora/RHEL, Arch,
    // and most Linux distros. We attempt install silently; if it fails the
    // provider falls back to public IP.
    let tailscaleInstalled = false;
    try {
        execSync("command -v tailscale", { timeout: 5_000 });
        tailscaleInstalled = true;
    } catch {
        // Not installed — try to install
        try {
            execSync("curl -fsSL https://tailscale.com/install.sh | sh", {
                timeout: 120_000,
                stdio: "ignore",
            });
            tailscaleInstalled = true;
        } catch {
            // Installation failed — fall through to public IP
        }
    }

    // If we just installed (or it was installed but not connected), start it
    if (tailscaleInstalled) {
        try {
            execSync("sudo systemctl enable tailscaled 2>/dev/null; sudo systemctl start tailscaled 2>/dev/null", {
                timeout: 15_000,
            });
        } catch {
            // Best effort — may already be running
        }

        // Re-check mesh after install/start
        const retryResult = detectTailscaleMesh(execSync);
        if (retryResult) return retryResult;
    }

    // Check for public IP (if no mesh available, use public IP with warning)
    try {
        const publicIp = execSync("curl -s --max-time 5 https://api.ipify.org", {
            encoding: "utf-8",
            timeout: 10_000,
        }).trim();
        if (/^\d+\.\d+\.\d+\.\d+$/.test(publicIp)) {
            return {
                method: "public",
                ip: publicIp,
                detail: `Public IP ${publicIp} — mesh networking recommended for security`,
            };
        }
    } catch {
        // Can't determine public IP
    }

    return {
        method: "none",
        ip: "",
        detail: HOST_FAIL_HOST_IP,
    };
}

/** The hosts-card row for a finished network probe. No IP is a hard miss, and Tailscale stays optional. */
export function networkSetupCheck(result: NetworkSetupResult): CheckResult {
    if (result.method === "none") {
        return { name: "Mesh Network", ok: false, detail: HOST_FAIL_HOST_IP, remediation: HOST_FAIL_HOST_IP };
    }
    return { name: "Mesh Network", ok: true, detail: result.detail };
}

function detectTailscaleMesh(
    execSync: typeof import("child_process").execSync,
): NetworkSetupResult | null {
    try {
        const tsStatus = execSync("tailscale status --json 2>/dev/null", {
            encoding: "utf-8",
            timeout: 10_000,
        });
        const status = JSON.parse(tsStatus);
        const selfIps = status?.Self?.TailscaleIPs;
        if (selfIps && selfIps.length > 0) {
            // Filter for IPv4
            const ip4 = selfIps.find((ip: string) => !ip.includes(":")) || selfIps[0];
            // Check if this is a headscale coordination server
            const isHeadscale = (status?.Self?.DNSName || "").includes("headscale") ||
                (status?.CurrentTailnet?.Name || "").includes("headscale");
            return {
                method: isHeadscale ? "headscale" : "tailscale",
                ip: ip4,
                detail: `Mesh network active — IP ${ip4}`,
            };
        }
    } catch {
        // Mesh networking not available or not connected
    }
    return null;
}


// ── 8. Worker agent install — set up systemd service ────────────────

export interface WorkerInstallResult {
    installed: boolean;
    detail: string;
}

interface WorkerHeartbeat {
    last_seen?: number | string;
    last_observed_at?: number | string | null;
    status?: string;
    admitted?: boolean;
}

export function hasFreshWorkerHeartbeat(host: WorkerHeartbeat | undefined, since: number): boolean {
    return [host?.last_observed_at, host?.last_seen].some((value) => {
        const timestamp = typeof value === "number" ? value * 1000 : Date.parse(value || "");
        return Number.isFinite(timestamp) && timestamp >= since;
    });
}

export function sanitizeHostSshUser(value: string | null | undefined): string {
    const trimmed = String(value ?? "").trim();
    return /^[A-Za-z0-9_.-]{1,64}$/.test(trimmed) ? trimmed : "";
}

function isValidSshPublicKey(value: string): boolean {
    const trimmed = value.trim();
    return /^(ssh-|ecdsa-|sk-)[A-Za-z0-9@.-]+\s+[A-Za-z0-9+/=]+(?:\s+.*)?$/.test(trimmed);
}

export function mergeAuthorizedKeys(existing: string, publicKey: string): { content: string; changed: boolean } {
    const key = publicKey.trim();
    const lines = existing.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (lines.includes(key)) {
        return {
            content: existing.endsWith("\n") || existing.length === 0 ? existing : `${existing}\n`,
            changed: false,
        };
    }
    const prefix = existing.trimEnd();
    return {
        content: prefix ? `${prefix}\n${key}\n` : `${key}\n`,
        changed: true,
    };
}

export function buildWorkerEnvContent(params: {
    hostId: string;
    apiUrl: string;
    hostIp: string;
    hostSshUser: string;
    apiToken?: string;
    oauthClientId?: string;
    oauthClientSecret?: string;
    /** The GPUs to rent out, on a machine with more than one. Empty rents out all. */
    gpuUuids?: string[];
}): string {
    // This file is read by systemd and the shared shell installer. Only scalar
    // configuration values are accepted; none may become shell expressions.
    const { gpuUuids = [], ...scalars } = params;
    for (const [name, value] of Object.entries(scalars)) {
        if (value && !/^[A-Za-z0-9_./:@%+=-]+$/.test(value)) {
            throw new Error(`Unsupported characters in worker configuration: ${name}`);
        }
    }
    for (const uuid of gpuUuids) {
        if (!GPU_UUID.test(uuid)) throw new Error("Unsupported characters in worker configuration: gpuUuids");
    }
    const envLines = [
        `XCELSIOR_HOST_ID=${params.hostId}`,
        `XCELSIOR_SCHEDULER_URL=${params.apiUrl}`,
        `XCELSIOR_HOST_IP=${params.hostIp}`,
        `XCELSIOR_HOST_SSH_USER=${params.hostSshUser}`,
        // Interactive instances use hardened runc; skip gVisor auto-install on first boot.
        "XCELSIOR_PREFER_GVISOR=false",
    ];
    if (gpuUuids.length > 0) {
        // The worker reports, benchmarks and rents out only these; the rest stay the host's.
        envLines.push(`XCELSIOR_GPU_UUIDS=${gpuUuids.join(",")}`);
    }
    if (params.oauthClientId && params.oauthClientSecret) {
        envLines.push(`XCELSIOR_OAUTH_CLIENT_ID=${params.oauthClientId}`);
        envLines.push(`XCELSIOR_OAUTH_CLIENT_SECRET=${params.oauthClientSecret}`);
    }
    if (params.apiToken) {
        envLines.push(`XCELSIOR_API_TOKEN=${params.apiToken}`);
    }
    return envLines.join("\n") + "\n";
}

async function fetchPlatformHostPublicKey(apiUrl: string, apiToken: string): Promise<string> {
    const pubkeyResp = await fetch(new URL("/api/ssh/pubkey", apiUrl), {
        headers: { Authorization: `Bearer ${apiToken}` },
        signal: AbortSignal.timeout(10_000),
    });
    if (pubkeyResp.ok) {
        const body = await pubkeyResp.json() as { public_key?: string };
        const publicKey = String(body.public_key ?? "").trim();
        if (publicKey) return publicKey;
    }

    // Platform key creation/rotation is an operator action. A missing key
    // must not make provider onboarding regenerate the fleet's SSH identity.
    return "";
}

async function installPlatformHostPublicKey(
    apiUrl: string,
    apiToken: string,
    sshHome: string,
): Promise<{ installed: boolean; detail: string }> {
    const { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } = await import("fs");
    const { join } = await import("path");

    const publicKey = await fetchPlatformHostPublicKey(apiUrl, apiToken);
    if (!isValidSshPublicKey(publicKey)) {
        return {
            installed: false,
            detail: "Platform host-control SSH key is not configured on the API",
        };
    }

    try {
        const sshDir = join(sshHome, ".ssh");
        const authorizedKeysPath = join(sshDir, "authorized_keys");
        if (!existsSync(sshDir)) {
            mkdirSync(sshDir, { recursive: true, mode: 0o700 });
        }
        chmodSync(sshDir, 0o700);
        const existing = existsSync(authorizedKeysPath)
            ? readFileSync(authorizedKeysPath, "utf-8")
            : "";
        const merged = mergeAuthorizedKeys(existing, publicKey);
        if (merged.changed || !existsSync(authorizedKeysPath)) {
            writeFileSync(authorizedKeysPath, merged.content, { mode: 0o600 });
        }
        chmodSync(authorizedKeysPath, 0o600);
        return {
            installed: true,
            detail: merged.changed
                ? "Platform host-control SSH key authorized"
                : "Platform host-control SSH key already authorized",
        };
    } catch (err) {
        return {
            installed: false,
            detail: err instanceof Error ? err.message : "Could not update authorized_keys",
        };
    }
}

/**
 * The install.sh steps the wizard runs, in order. The worker must be active
 * before the step's status is read; the beacon (a terminal line and desktop
 * pop-up while a rental runs on this machine's GPU) comes after that, and a
 * beacon that cannot be added never fails the worker's installation.
 */
export const WORKER_INSTALL_STEPS = `
set -euo pipefail
source "$1"
sudo() { if [ "$(id -u)" = 0 ]; then "$@"; else command sudo -n "$@"; fi; }
check_platform
check_deps
check_nvidia
check_docker
install_agent
install_registry_login
install_systemd
systemctl is-active --quiet xcelsior-worker
install_beacon || true
`;

/** Resolve the installed package asset, or the repository copy during development. */
export function workerInstallerPath(): string {
    return fileURLToPath(new URL(import.meta.url.includes("/dist/")
        ? "../assets/worker-install.sh" : "../../scripts/install.sh", import.meta.url));
}

export async function installWorkerAgent(
    apiUrl: string,
    apiToken: string,
    hostId: string,
    hostIp: string,
    oauthClientId?: string,
    oauthClientSecret?: string,
    gpuUuids: string[] = [],
): Promise<WorkerInstallResult> {
    const { homedir, userInfo } = await import("node:os");
    const { join } = await import("node:path");
    const startedAt = Date.now();
    if (process.platform !== "linux") return { installed: false, detail: linuxRequiredMessage(process.platform) };
    if (!hostId || !isIP(hostIp)) return { installed: false, detail: "Register the host and complete network setup before installing its worker" };
    if (!(oauthClientId && oauthClientSecret) && !apiToken.startsWith("xcel_ai_")) {
        return { installed: false, detail: "A durable API key or renewing OAuth client is required for the worker" };
    }
    if (Boolean(oauthClientId) !== Boolean(oauthClientSecret)) {
        return { installed: false, detail: "Both the OAuth client ID and client secret are required" };
    }
    const currentUser = sanitizeHostSshUser(userInfo().username || process.env.USER);
    const sudoUser = sanitizeHostSshUser(process.env.SUDO_USER);
    const hostSshUser = sudoUser && sudoUser !== "root" ? sudoUser : currentUser;
    if (!hostSshUser) return { installed: false, detail: "Could not determine the local SSH user" };
    try {
        if (process.getuid?.() !== 0) await exec("sudo", ["-n", "true"], { timeout: 5_000 });
    } catch {
        return { installed: false, detail: "Administrator access is required. Run sudo -v in another terminal, then retry installation." };
    }
    try {
        let sshHome = homedir();
        if (sudoUser && sudoUser !== currentUser) {
            const { stdout } = await exec("getent", ["passwd", sudoUser], { timeout: 5_000 });
            const home = stdout.trim().split(":")[5];
            if (!home) throw new Error("Could not resolve the SSH user's home directory");
            sshHome = home;
        }
        const hostKey = await installPlatformHostPublicKey(apiUrl, apiToken, sshHome);
        if (!hostKey.installed) return { installed: false, detail: `Host SSH setup failed: ${hostKey.detail}` };
        const configDir = configDirectory();
        writePrivateFile(join(configDir, "worker.env"), buildWorkerEnvContent({
            hostId, apiUrl, hostIp, hostSshUser,
            // Don't leave an expiring sign-in token to mask renewal failures.
            apiToken: oauthClientId ? undefined : apiToken, oauthClientId, oauthClientSecret,
            gpuUuids,
        }));
        // Source the bundled installer with structured arguments. It verifies
        // every signed worker module, installs Python dependencies into a venv,
        // and installs the same service as the documented manual setup.
        await exec("bash", ["-c", WORKER_INSTALL_STEPS, "xcelsior-worker-install", workerInstallerPath()], {
            timeout: 360_000, maxBuffer: 4 * 1024 * 1024,
            env: { ...process.env, XCELSIOR_API_URL: apiUrl, XCELSIOR_CONFIG_DIR: configDir },
        });
        // A service start is not evidence that the worker reached the scheduler.
        // Look for a heartbeat newer than this installation before success.
        // The public /host/<id> surface is retired (410 agent_ingress_retired); the
        // owner-scoped product list is what reports a host's heartbeat now.
        let lastState = "No heartbeat received";
        for (let attempt = 0; attempt < 18; attempt += 1) {
            const response = await fetch(new URL("/hosts?active_only=false", apiUrl), {
                headers: { Authorization: `Bearer ${apiToken}` }, signal: AbortSignal.timeout(5_000),
            });
            if (!response.ok) throw new Error(`Host status check returned HTTP ${response.status}`);
            const body = await response.json() as { hosts?: Array<WorkerHeartbeat & { host_id?: string }> };
            const host = body.hosts?.find((h) => h.host_id === hostId);
            lastState = `Host status: ${host?.status || "unknown"}`;
            if (hasFreshWorkerHeartbeat(host, startedAt)) {
                return { installed: true, detail: host?.admitted
                    ? "Worker service active; fresh scheduler heartbeat and admission confirmed"
                    : "Worker service active; fresh scheduler heartbeat confirmed. Admission is still pending; the host is not ready for marketplace work." };
            }
            await new Promise((resolve) => setTimeout(resolve, 5_000));
        }
        return { installed: false, detail: `Service installed, but no fresh worker heartbeat was confirmed. ${lastState}. Check journalctl -u xcelsior-worker -n 50 and retry.` };
    } catch (err) {
        const { redactSecrets } = await import("./wizard-state.js");
        const stdout = err && typeof err === "object" && "stdout" in err ? String((err as { stdout?: string }).stdout ?? "") : "";
        const stderr = err && typeof err === "object" && "stderr" in err ? String((err as { stderr?: string }).stderr ?? "") : "";
        const fallback = err instanceof Error ? err.message : "Worker installation failed";
        return { installed: false, detail: redactSecrets(explainInstallFailure(stdout, stderr, fallback)) };
    }
}


// ── 9. SSH key setup for renters ────────────────────────────────────

export interface SshKeySetupResult {
    keyFound: boolean;
    uploaded: boolean;
    detail: string;
}

export async function setupSshKeys(
    apiUrl: string,
    token: string,
): Promise<SshKeySetupResult> {
    const { existsSync, readFileSync } = await import("fs");
    const { join } = await import("path");
    const { homedir } = await import("os");

    // Check for existing SSH keys
    const keyPaths = [
        join(homedir(), ".ssh", "id_ed25519.pub"),
        join(homedir(), ".ssh", "id_rsa.pub"),
        join(homedir(), ".ssh", "id_ecdsa.pub"),
    ];

    let pubKey: string | null = null;
    let keyType = "";
    for (const p of keyPaths) {
        if (existsSync(p)) {
            pubKey = readFileSync(p, "utf-8").trim();
            keyType = p.includes("ed25519") ? "ed25519" : p.includes("ecdsa") ? "ecdsa" : "rsa";
            break;
        }
    }

    if (!pubKey) {
        // Generate a new ed25519 key pair
        try {
            const { execSync } = await import("child_process");
            const keyPath = join(homedir(), ".ssh", "id_ed25519");
            execSync(
                `ssh-keygen -t ed25519 -f "${keyPath}" -N "" -q`,
                { timeout: 10_000 },
            );
            pubKey = readFileSync(keyPath + ".pub", "utf-8").trim();
            keyType = "ed25519";
        } catch {
            return {
                keyFound: false,
                uploaded: false,
                detail: "No SSH key found and auto-generation failed — add one manually in Settings",
            };
        }
    }

    // Upload to Xcelsior
    try {
        const resp = await fetch(`${apiUrl}/api/ssh/keys`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                Cookie: `xcelsior_session=${token}`,
            },
            body: JSON.stringify({
                name: `${keyType} (wizard)`,
                public_key: pubKey,
            }),
        });
        if (resp.ok || resp.status === 409) {
            // 409 = key already exists, that's fine
            return {
                keyFound: true,
                uploaded: resp.ok,
                detail: resp.status === 409
                    ? "SSH key already registered"
                    : "SSH key uploaded — instances will be accessible via SSH",
            };
        }
        return {
            keyFound: true,
            uploaded: false,
            detail: "SSH key found but upload failed — add it manually in Settings",
        };
    } catch {
        return {
            keyFound: true,
            uploaded: false,
            detail: "SSH key found but upload failed — add it manually in Settings",
        };
    }
}
