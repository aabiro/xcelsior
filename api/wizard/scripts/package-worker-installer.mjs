import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

// Ship the same signed-module installer used by the documented shell path.
// The wizard must not maintain a second, incomplete list of worker modules.
mkdirSync(new URL("../dist/assets/", import.meta.url), { recursive: true });
copyFileSync(new URL("../../scripts/install.sh", import.meta.url), new URL("../dist/assets/worker-install.sh", import.meta.url));
const requirements = readFileSync(new URL("../../frontend/src/lib/host-setup-requirements.ts", import.meta.url), "utf8");
const major = requirements.match(/export const MIN_NVIDIA_DRIVER_MAJOR = (\d+)/);
if (!major) throw new Error("host-setup-requirements.ts no longer exports MIN_NVIDIA_DRIVER_MAJOR");
writeFileSync(new URL("../dist/nvidia-driver-major.json", import.meta.url), JSON.stringify({ major: Number(major[1]) }) + "\n");
