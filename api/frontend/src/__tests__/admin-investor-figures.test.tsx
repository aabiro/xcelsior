import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AdminOverviewPage from "../app/(dashboard)/dashboard/admin/overview-content";
import AdminRevenuePage from "../app/(dashboard)/dashboard/admin/revenue/page";
import AdminUnitEconomicsPage from "../app/(dashboard)/dashboard/admin/unit-economics/page";
import AdminUsersPage from "../app/(dashboard)/dashboard/admin/users/page";

const mocks = vi.hoisted(() => ({
  fetchAdminOverview: vi.fn(),
  fetchAdminRevenue: vi.fn(),
  fetchAdminUnitEconomics: vi.fn(),
  fetchAdminUsers: vi.fn(),
  fetchAdminTeams: vi.fn(async () => ({ teams: [] })),
  fetchAdminWithdrawals: vi.fn(async () => ({ withdrawals: [] })),
  fetchAdminHeldEarnings: vi.fn(async () => ({ held: [] })),
  adminRemoveTeamMember: vi.fn(),
  adminToggleAdmin: vi.fn(),
  adminSuspendUser: vi.fn(),
  adminUnsuspendUser: vi.fn(),
  adminDeleteUser: vi.fn(),
  adminSetUserRole: vi.fn(),
  setProviderPayoutMinimum: vi.fn(),
}));

vi.mock("@/lib/api", () => ({
  fetchAdminOverview: mocks.fetchAdminOverview,
  fetchAdminRevenue: mocks.fetchAdminRevenue,
  fetchAdminUnitEconomics: mocks.fetchAdminUnitEconomics,
  fetchAdminUsers: mocks.fetchAdminUsers,
  fetchAdminTeams: mocks.fetchAdminTeams,
  fetchAdminWithdrawals: mocks.fetchAdminWithdrawals,
  fetchAdminHeldEarnings: mocks.fetchAdminHeldEarnings,
  adminRemoveTeamMember: mocks.adminRemoveTeamMember,
  adminToggleAdmin: mocks.adminToggleAdmin,
  adminSuspendUser: mocks.adminSuspendUser,
  adminUnsuspendUser: mocks.adminUnsuspendUser,
  adminDeleteUser: mocks.adminDeleteUser,
  adminSetUserRole: mocks.adminSetUserRole,
  setProviderPayoutMinimum: mocks.setProviderPayoutMinimum,
}));

// The live count keeps its own clock and has its own test.
vi.mock("@/components/admin/people-online", () => ({
  PeopleOnline: () => null,
}));

// The revenue page also holds the Wise payouts card, which has its own test;
// these figures do not depend on it.
vi.mock("@/components/admin/wise-payouts-admin-card", () => ({
  WisePayoutsAdminCard: () => null,
}));

vi.mock("@/hooks/useEventStream", () => ({
  useEventStream: () => ({ status: "disconnected" }),
}));

vi.mock("sonner", () => ({
  toast: { error: vi.fn(), success: vi.fn() },
}));

const money = (cad: number, extra: Record<string, unknown> = {}) => ({
  status: cad === 0 ? "empty" : "ok",
  micros: Math.round(cad * 1_000_000),
  cad,
  note: cad === 0 ? "No real-customer amount in this window." : "",
  definition: "Charged usage for real customers.",
  billed_jobs: cad === 0 ? 0 : 2,
  ...extra,
});

const surface = (accounts: number) => ({
  status: accounts === 0 ? "empty" : "ok",
  accounts,
  history: "unknown",
  definition: "Recorded use in this window.",
  note: "Periods before these records existed are unknown, not zero.",
});

function overviewPayload(kind: "full" | "empty" | "unavailable") {
  const usage = kind === "unavailable"
    ? { status: "unavailable", note: "Charged usage could not be read." }
    : money(kind === "empty" ? 0 : 8, {
      previous: kind === "empty"
        ? { status: "empty", micros: 0, cad: 0, billed_jobs: 0, change_pct: null, note: "The previous window has no amount, so there is no percent change." }
        : { status: "ok", micros: 4_000_000, cad: 4, billed_jobs: 1, change_pct: 100, note: "" },
    });
  return {
    ok: true,
    population: "real_customers",
    days: 30,
    definition: "Charged usage for real customers. Deposits are not included.",
    kpis: {
      total_users: kind === "unavailable" ? null : kind === "empty" ? 0 : 2,
      active_hosts: 1,
      running_jobs: 0,
      job_failure_rate: kind === "full" ? 0 : null,
      ...(kind === "full" ? { charged_usage_cad: 8, jobs_window: 2, paying_customers: 2, arpu: 4, revenue_mtd: 8, signups_window: 2 } : {}),
    },
    trends: {
      users_pct: null as number | null,
      hosts_pct: null,
      jobs_pct: null,
      revenue_pct: kind === "full" ? 100 : null,
      note: "A missing percent means the previous window was zero or could not be read. That is not a 100% increase.",
    },
    charged_usage: usage,
    series: {
      charged_usage: usage,
      signups: {
        status: kind === "unavailable" ? "unavailable" : kind === "empty" ? "empty" : "ok",
        count: kind === "full" ? 2 : kind === "empty" ? 0 : undefined,
        note: kind === "unavailable" ? "Signups could not be read." : "No real customers signed up in this window.",
        definition: "Real customer accounts created in this window.",
        daily: kind === "full" ? [{ date: "2026-12-01", signups: 2 }] : [],
      },
      deposits: kind === "unavailable" ? { status: "unavailable", note: "Wallet movements could not be read." } : money(0, { definition: "Wallet deposits. Not revenue.", note: "Money added to a wallet. It is not charged usage." }),
      credits: kind === "unavailable" ? { status: "unavailable", note: "Wallet movements could not be read." } : money(0, { definition: "Admin credits. Not revenue." }),
      arpu: kind === "full"
        ? { status: "ok", cad: 4, denominator: "paying_customers_in_window", denominator_count: 2, definition: "Charged usage divided by paying customers.", note: "" }
        : { status: kind === "unavailable" ? "unavailable" : "empty", note: kind === "unavailable" ? "Charged usage could not be read." : "No paying customers in this window.", definition: "Charged usage divided by paying customers.", denominator: "paying_customers_in_window", denominator_count: 0 },
      adoption: {
        history: "unknown",
        note: "Periods before these records existed are unknown, not zero.",
        worker: surface(kind === "full" ? 1 : 0),
        cli: surface(kind === "full" ? 1 : 0),
        api: surface(kind === "full" ? 1 : 0),
        mcp: surface(kind === "full" ? 1 : 0),
      },
      revenue_mtd: kind === "unavailable" ? { status: "unavailable", note: "Charged usage could not be read." } : money(kind === "full" ? 8 : 0),
    },
    daily_revenue: kind === "unavailable" ? null : kind === "full" ? [{ date: "2026-12-01", revenue: 8, jobs: 2 }] : [],
    daily_signups: kind === "unavailable" ? null : kind === "full" ? [{ date: "2026-12-01", signups: 2 }] : [],
    daily_jobs: kind === "unavailable" ? null : [],
    daily_deposits: kind === "unavailable" ? null : [],
    product_mix: null,
  };
}

function revenuePayload(kind: "full" | "empty" | "unavailable") {
  const usage = kind === "unavailable"
    ? { status: "unavailable", note: "Charged usage could not be read." }
    : money(kind === "empty" ? 0 : 8, {
      previous: { status: "empty", micros: 0, cad: 0, billed_jobs: 0, change_pct: null, note: "The previous window has no amount, so there is no percent change." },
    });
  const products = ["on_demand", "serverless", "storage"].map((product) => ({
    product,
    label: product,
    micros: product === "on_demand" && kind === "full" ? 8_000_000 : 0,
    revenue: product === "on_demand" && kind === "full" ? 8 : 0,
    jobs: product === "on_demand" && kind === "full" ? 1 : 0,
  }));
  return {
    ok: true,
    population: "real_customers",
    days: 90,
    definition: "definition" in usage ? usage.definition : "Charged usage for real customers.",
    charged_usage: usage,
    product_mix: kind === "unavailable"
      ? { status: "unavailable", note: "Charged usage could not be read." }
      : { status: kind === "empty" ? "empty" : "ok", products, definition: "Charged usage split into on-demand, serverless, and storage.", note: "" },
    daily: kind === "unavailable" ? null : kind === "full" ? [{ date: "2026-12-01", revenue: 8, jobs: 1, gpu_hours: 1 }] : [],
    daily_deposits: kind === "unavailable" ? null : [],
    deposits: kind === "unavailable"
      ? { status: "unavailable", note: "Wallet movements could not be read." }
      : { status: "ok", micros: 50_000_000, cad: 50, definition: "Wallet deposits. Not revenue.", note: "Money added to a wallet. It is not charged usage." },
    credits: kind === "unavailable"
      ? { status: "unavailable", note: "Wallet movements could not be read." }
      : { status: "empty", micros: 0, cad: 0, definition: "Admin credits. Not revenue.", note: "Credit an operator granted. It is not charged usage." },
    by_gpu: kind === "unavailable" ? { status: "unavailable", note: "Charged usage could not be read." } : { status: "empty", gpus: [], note: "No GPU charged usage in this window." },
    by_host_location: kind === "unavailable"
      ? { status: "unavailable", note: "Charged usage could not be read." }
      : {
        status: kind === "full" ? "ok" : "empty",
        places: kind === "full" ? [{ country: "Canada", region: "Quebec", label: "Canada, Quebec", revenue: 5, jobs: 1, micros: 5_000_000 }] : [],
        note: "Host location is where the machine ran, not where the customer is.",
      },
    top_customers: kind === "unavailable"
      ? { status: "unavailable", note: "Charged usage could not be read." }
      : { status: kind === "full" ? "ok" : "empty", customers: kind === "full" ? [{ email: "ada@example.com", total_spend: 8, billed_jobs: 1, label: "Canada, Ontario" }] : [], definition: "Real customers by charged usage.", note: "" },
    top_providers: { status: "empty", providers: [], definition: "Provider settlement is not customer revenue.", note: "No provider settlement in this window." },
  };
}

const journeyStages = [
  { id: "signed_up", label: "Signed up", definition: "Real customer accounts created in this window.", count: 0, accounts: [] as string[] },
  { id: "used_product", label: "Used the product", definition: "Signed up in this window, and have a job, a volume, a serverless endpoint, a usage meter, or a billing cycle.", count: 0, accounts: [] as string[] },
  { id: "billed", label: "Billed", definition: "Used the product, and have a usage meter or a charged billing cycle.", count: 0, accounts: [] as string[] },
  { id: "paid", label: "Paid", definition: "Billed, and the charges sum to more than zero.", count: 0, accounts: [] as string[] },
];

function unitPayload(kind: "empty" | "unavailable") {
  const missing = { status: "unavailable", note: "Charged usage could not be read." };
  return {
    ok: true,
    population: "real_customers",
    days: 30,
    definition: "Charged usage for real customers.",
    charged_usage: kind === "unavailable" ? missing : money(0),
    marketplace: kind === "unavailable" ? missing : {
      status: "empty",
      definition: "Platform fee on settled marketplace jobs. Not charged usage, and not the sum of the product mix.",
      gross_cad: 0, provider_payout_cad: 0, platform_margin_cad: 0, margin_pct: null, payouts: 0,
    },
    serverless: kind === "unavailable" ? missing : {
      status: "empty",
      definition: "Cycles that already have a usage meter are already inside charged usage, so this is a comparison, not a second total.",
      note: "No charged serverless cycles for real customers in this window.",
      revenue_cad: 0, token_revenue_cad: 0, gpu_hours: 0, billed_cycles: 0, gpu_seconds: 0,
    },
    serverless_by_model_size: kind === "unavailable" ? missing : [],
    journey: kind === "unavailable" ? missing : {
      status: "empty",
      note: "No real customers signed up in this window.",
      activation_pct: null,
      paid_pct: null,
      stages: journeyStages,
    },
    liquidity: kind === "unavailable" ? missing : {
      status: "empty",
      definition: "Fleet supply, not a customer count.",
      requested: 0, fulfilled: 0, liquidity_pct: null,
      note: "No fleet jobs in this window.",
    },
    weekly: kind === "unavailable" ? missing : { status: "empty", weeks: [], definition: "The same charged usage, by ISO week.", note: "No charged usage from real customers in this window." },
  };
}

function usersPayload() {
  return {
    ok: true,
    population: "real_customers",
    days: 30,
    headline: { real_customers: 1, test_accounts: 1 },
    enrichment_failed: false,
    users: [
      {
        email: "ada@example.com", customer_id: "cust-ada", role: "submitter", is_admin: false,
        is_active: true, is_suspended: false, is_test: false, test_kind: null,
        created_at: "2026-12-01T00:00:00Z", wallet_balance_cad: 12.5, total_jobs: 1,
        jobs_status: "ok", province: "ON", country: "CA", country_name: "Canada", region_name: "Ontario", team_id: null,
      },
      {
        email: "synthetic-canary+abc123@example.com", customer_id: "cust-syn", role: "submitter", is_admin: false,
        is_active: false, is_suspended: false, is_test: true, test_kind: "synthetic",
        created_at: "2026-12-01T00:00:00Z", wallet_balance_cad: 99, total_jobs: 4,
        jobs_status: "ok", province: "QC", country: "CA", country_name: "Canada", region_name: "Quebec", team_id: null,
      },
    ],
    geography: {
      status: "ok",
      note: "Account country and region. An unresolved place is Unknown.",
      places: [{ country: "Canada", region: "Ontario", label: "Canada, Ontario", customers: 1, accounts: ["ada@example.com"] }],
    },
    segments: {
      status: "ok",
      note: "Host and renter describe the account as it is now. Paying and product use the selected window.",
      role: [
        { id: "renter_only", label: "Renter only", definition: "Has rented or been billed and owns no host.", customers: 1, accounts: ["ada@example.com"] },
      ],
      paying: [
        { id: "paying", label: "Paying", definition: "Charged usage in this window is above zero.", customers: 1, accounts: ["ada@example.com"] },
      ],
      product: [
        { id: "on_demand", label: "on demand", definition: "Real customers charged for on demand in this window.", customers: 1, accounts: ["ada@example.com"] },
      ],
    },
  };
}

describe("admin investor figures", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.history.replaceState(null, "", "/dashboard/admin/users");
  });

  afterEach(() => cleanup());

  it("shows real-customer headlines, adoption, and cents on the overview", async () => {
    mocks.fetchAdminOverview.mockResolvedValue(overviewPayload("full"));
    render(<AdminOverviewPage />);
    await screen.findByText("Real customers");
    expect(document.querySelector('[data-series="charged-usage"]')?.textContent).toContain("$8.00");
    expect(screen.getByText("Real customers")).toBeInTheDocument();
    expect(screen.getByText("Worker")).toBeInTheDocument();
    expect(screen.getByText("CLI")).toBeInTheDocument();
    expect(screen.getByText("API")).toBeInTheDocument();
    expect(screen.getByText("MCP")).toBeInTheDocument();
    expect(screen.getByText("Fleet failure rate")).toBeInTheDocument();
    expect(document.querySelector('[data-series="fleet-failure-rate"]')?.textContent).toContain("0%");
    expect(document.querySelector('[data-series="real-customers"]')?.textContent).not.toMatch(/[+-]\d+%/);
    expect(document.querySelector('[data-series="signups"]')?.getAttribute("data-signup-change")).toBe("");
    expect(document.body.textContent).not.toMatch(/apk/i);
    expect(screen.queryByText(/GPU Utilization/i)).toBeNull();
    expect(screen.queryByText(/No platform data yet/i)).toBeNull();
    expect(document.querySelector("[data-window-control]")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "7d" }));
    await waitFor(() => expect(mocks.fetchAdminOverview).toHaveBeenCalledWith(7));
  });

  it("keeps the overview questions visible when real customers have no activity", async () => {
    mocks.fetchAdminOverview.mockResolvedValue(overviewPayload("empty"));
    render(<AdminOverviewPage />);
    await screen.findByText("Real customers");
    expect(document.querySelector('[data-series="charged-usage"]')?.textContent).toContain("$0.00");
    expect(screen.getByText(/No paying customers in this window/i)).toBeInTheDocument();
    expect(screen.getByText(/unknown, not zero/i)).toBeInTheDocument();
    expect(screen.getByText("Who and where")).toBeInTheDocument();
    const fleet = document.querySelector('[data-series="fleet-failure-rate"]');
    expect(fleet?.getAttribute("data-status")).toBe("unavailable");
    expect(fleet?.textContent).toContain("Unavailable");
    expect(fleet?.textContent).not.toMatch(/0%/);
    expect(screen.queryByText(/No platform data yet/i)).toBeNull();
    expect(document.body.textContent).not.toMatch(/apk/i);
  });

  it("puts the signup change on signups, not on the all-time customer count", async () => {
    const payload = overviewPayload("full");
    payload.kpis.total_users = 100;
    payload.trends.users_pct = 100;
    payload.series.signups.count = 2;
    mocks.fetchAdminOverview.mockResolvedValue(payload);
    render(<AdminOverviewPage />);
    await screen.findByText("Real customers");
    const customers = document.querySelector('[data-series="real-customers"]');
    expect(customers?.textContent).toContain("100");
    expect(customers?.textContent).not.toMatch(/[+-]\d+%/);
    const signups = document.querySelector('[data-series="signups"]');
    expect(signups?.textContent).toContain("2");
    expect(signups?.getAttribute("data-signup-change")).toBe("+100%");
    expect(signups?.textContent).toContain("+100%");
  });

  it("does not draw a failed charged-usage read as zero", async () => {
    mocks.fetchAdminOverview.mockResolvedValue(overviewPayload("unavailable"));
    render(<AdminOverviewPage />);
    await screen.findByText("Real customers");
    const series = document.querySelector('[data-series="charged-usage"]');
    expect(series?.getAttribute("data-status")).toBe("unavailable");
    expect(series?.textContent).toContain("Unavailable");
    expect(series?.textContent).not.toMatch(/\$0/);
    const month = document.querySelector('[data-series="revenue-mtd"]');
    expect(month?.textContent).not.toMatch(/\$0/);
  });

  it("opens a geography total onto the accounts in it and marks test accounts", async () => {
    mocks.fetchAdminUsers.mockResolvedValue(usersPayload());
    render(<AdminUsersPage />);
    expect(await screen.findByText("ada@example.com")).toBeInTheDocument();
    expect(screen.getByText(/Last charge within 30 days/i)).toBeInTheDocument();
    expect(screen.getByText("Yes")).toBeInTheDocument();
    expect(screen.getByText(/Test · synthetic/i)).toBeInTheDocument();
    expect(screen.getAllByText("Canada, Ontario").length).toBeGreaterThan(0);
    fireEvent.click(document.querySelector('[data-place="Canada|Ontario"]') as HTMLButtonElement);
    expect(screen.getByText("ada@example.com")).toBeInTheDocument();
    expect(screen.queryByText("synthetic-canary+abc123@example.com")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Paying/ }));
    expect(screen.getByText("ada@example.com")).toBeInTheDocument();
    expect(document.querySelector("[data-window-control]")).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/\bca-on\b/);
  });

  it("keeps revenue mix, host location, and the previous window honest", async () => {
    mocks.fetchAdminRevenue.mockResolvedValue(revenuePayload("full"));
    render(<AdminRevenuePage />);
    expect(await screen.findByText("On-demand")).toBeInTheDocument();
    expect(screen.getByText("Host location")).toBeInTheDocument();
    expect(screen.getByText(/not where the customer is/i)).toBeInTheDocument();
    expect(document.querySelector('[data-series="deposits"]')?.textContent).toMatch(/Not revenue/i);
    expect(screen.getByText("Previous window")).toBeInTheDocument();
    expect(screen.getByText(/no percent change/i)).toBeInTheDocument();
    expect(screen.queryByText(/Revenue by Province/i)).toBeNull();
    expect(document.querySelector("[data-window-control]")).toBeTruthy();
  });

  it("does not draw an unavailable revenue series as zero", async () => {
    mocks.fetchAdminRevenue.mockResolvedValue(revenuePayload("unavailable"));
    render(<AdminRevenuePage />);
    await screen.findByText("Previous window");
    const usage = document.querySelector('[data-series="charged-usage"]');
    const deposits = document.querySelector('[data-series="deposits"]');
    expect(usage?.getAttribute("data-status")).toBe("unavailable");
    expect(usage?.textContent).not.toMatch(/\$0/);
    expect(deposits?.textContent).not.toMatch(/\$0/);
    expect(screen.getByText("Product mix")).toBeInTheDocument();
  });

  it("shows the journey definitions and does not add settlement to serverless", async () => {
    mocks.fetchAdminUnitEconomics.mockResolvedValue(unitPayload("empty"));
    render(<AdminUnitEconomicsPage />);
    expect(await screen.findByText("Real customer accounts created in this window.")).toBeInTheDocument();
    expect(screen.getByText(/not a second total/i)).toBeInTheDocument();
    expect(screen.getByText(/Not charged usage/i)).toBeInTheDocument();
    expect(screen.queryByText(/platform margin \+ serverless/i)).toBeNull();
    expect(document.querySelector("[data-window-control]")).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/apk/i);
  });

  it("does not draw an unavailable unit-economics total as zero", async () => {
    mocks.fetchAdminUnitEconomics.mockResolvedValue(unitPayload("unavailable"));
    render(<AdminUnitEconomicsPage />);
    await screen.findByText("Unit economics");
    const usage = document.querySelector('[data-series="charged-usage"]');
    expect(usage?.getAttribute("data-status")).toBe("unavailable");
    expect(usage?.textContent).toContain("Unavailable");
    expect(usage?.textContent).not.toMatch(/\$0/);
  });
});
