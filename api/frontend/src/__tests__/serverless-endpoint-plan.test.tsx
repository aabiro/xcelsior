import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import LaunchPlanApprovalPage from "@/app/(dashboard)/dashboard/launch-plans/[planId]/page";
import { LocaleProvider } from "@/lib/locale";

const api = vi.hoisted(() => ({
  ApiError: class ApiError extends Error {
    constructor(public status: number, message: string) { super(message); }
  },
  approveLaunchPlan: vi.fn(),
  fetchLaunchPlan: vi.fn(),
  fetchPipeline: vi.fn(),
}));

vi.mock("@/lib/api", () => api);
vi.mock("next/navigation", () => ({
  useParams: () => ({ planId: "model-plan" }),
  usePathname: () => "/dashboard/launch-plans/model-plan",
  useRouter: () => ({}),
}));

it.each([
  { locale: "en", gpuLabel: "First-hour GPU estimate", title: "Model cache storage", charge: /\$1\.50 per month/ },
  { locale: "fr", gpuLabel: "Estimation GPU pour la première heure", title: "Stockage du cache de modèle", charge: /1,50\s*\$ par mois/ },
])("shows the recurring cache charge before endpoint approval in $locale", async ({ locale, gpuLabel, title, charge }) => {
  localStorage.setItem("xcelsior-locale", locale);
  api.approveLaunchPlan.mockClear();
  api.fetchLaunchPlan.mockResolvedValue({
    ok: true,
    plan: {
      plan_id: "model-plan",
      action_type: "create_serverless_endpoint",
      status: "quoted",
      estimate_micros: 400_000,
      expires_at: "2099-12-03T16:00:00Z",
      version: 1,
      canonical_spec: { model_ref: "Qwen/Qwen3-8B-AWQ" },
      model_cache_storage: {
        volume_size_gb: 50,
        max_new_volumes: 1,
        monthly_micros_per_volume: 1_500_000,
      },
    },
  });

  try {
    render(<LocaleProvider><LaunchPlanApprovalPage /></LocaleProvider>);
    expect(await screen.findByRole("heading", { name: title })).toBeInTheDocument();
    expect(screen.getByText(gpuLabel)).toBeInTheDocument();
    expect(screen.getByText(charge)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: locale === "fr" ? "Approuver" : "Approve" })).toBeInTheDocument();
    expect(api.approveLaunchPlan).not.toHaveBeenCalled();
  } finally {
    localStorage.removeItem("xcelsior-locale");
  }
});
