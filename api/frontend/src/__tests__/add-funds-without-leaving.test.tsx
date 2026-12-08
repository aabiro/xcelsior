/**
 * Adding funds opens over the current flow instead of sending people away.
 *
 * Someone who runs short while setting up a launch or an endpoint used to be
 * sent to Billing and lost what they had set up; someone who can't top up
 * right there doesn't come back.
 */
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useInlineAddFunds } from "@/components/billing/use-inline-add-funds";
import { LocaleProvider } from "@/lib/locale";

const deposit = vi.hoisted(() => ({ onSuccess: null as null | ((b: number) => void) }));
vi.mock("@/components/billing/deposit-modal", () => ({
  DepositModal: ({ customerId, onSuccess }: { customerId: string; onSuccess: (b: number) => void }) => {
    deposit.onSuccess = onSuccess;
    return <div role="dialog">Deposit for {customerId}</div>;
  },
}));
vi.mock("@/lib/auth", () => ({ useAuth: () => ({ user: { customer_id: "cust-1", user_id: "u1" } }) }));
vi.mock("@/lib/team-context", () => ({ getBillingCustomerId: () => "cust-1" }));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock("next/navigation", () => ({
  usePathname: () => "/dashboard/inference/new",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

function Flow({ onFunded }: { onFunded: (b: number) => void }) {
  const { openAddFunds, addFundsDialog } = useInlineAddFunds(onFunded);
  return (
    <div>
      <input aria-label="model" defaultValue="Qwen/Qwen3-8B" />
      <button onClick={openAddFunds}>Add funds here</button>
      {addFundsDialog}
    </div>
  );
}

describe("useInlineAddFunds", () => {
  it("opens the deposit window over the flow, and the flow is still there after paying", () => {
    const onFunded = vi.fn();
    render(<LocaleProvider><Flow onFunded={onFunded} /></LocaleProvider>);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Add funds here" }));
    expect(screen.getByRole("dialog")).toHaveTextContent("Deposit for cust-1");
    deposit.onSuccess?.(25);
    expect(onFunded).toHaveBeenCalledWith(25);
    expect(screen.getByLabelText("model")).toHaveValue("Qwen/Qwen3-8B");
  });
});
