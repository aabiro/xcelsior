import { defineConfig } from "vitest/config";

// The wizard runs in a person's terminal, and these tests drive Ink as one.
// Ink switches to a different render mode when it sees CI (`is-in-ci`, read
// once at import): it stops redrawing frames and prints only the last one on
// exit. CI runners set CI=true, so without this the same tests assert one
// mode locally and another in CI. `repaint-on-narrow` failed only there,
// because the frame Ink draws after a screen clear never came.
const interactiveTerminal = { CI: "false" };

export default defineConfig({
    test: {
        environment: "node",
        globals: true,
        setupFiles: ["./src/__tests__/setup.ts"],
        projects: [
            {
                test: {
                    name: "unit",
                    env: interactiveTerminal,
                    setupFiles: ["./src/__tests__/setup.ts"],
                    // Full-App Ink renders + async gate/service checks are slow
                    // under host load; the 5s default flakes. Give real headroom.
                    testTimeout: 20000,
                    hookTimeout: 30000,
                    include: ["src/__tests__/**/*.test.{ts,tsx}"],
                    exclude: ["src/__tests__/api-client-hardening.test.ts"],
                },
            },
            {
                test: {
                    name: "integration",
                    env: interactiveTerminal,
                    setupFiles: ["./src/__tests__/setup.ts"],
                    include: ["src/__tests__/api-client-hardening.test.ts"],
                },
            },
        ],
    },
});
