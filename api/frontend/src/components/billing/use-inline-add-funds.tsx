"use client";

/**
 * Add funds without leaving what you are doing.
 *
 * Launching an instance or deploying an endpoint with too little in the
 * wallet used to send people to Billing, and what they had set up was gone
 * or broken when they came back; someone who can't top up right there
 * doesn't come back. This opens the same deposit window on top of the
 * current flow; once funds are in, the flow is still there to retry.
 */
import { useState, type ReactNode } from "react";
import { toast } from "sonner";
import { DepositModal } from "@/components/billing/deposit-modal";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { getBillingCustomerId } from "@/lib/team-context";

export function useInlineAddFunds(onFunded?: (newBalance: number) => void): {
  openAddFunds: () => void;
  addFundsDialog: ReactNode;
} {
  const { user } = useAuth();
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const customerId = getBillingCustomerId(user);

  const addFundsDialog = open && customerId ? (
    <DepositModal
      customerId={customerId}
      onClose={() => setOpen(false)}
      onSuccess={(newBalance) => {
        setOpen(false);
        toast.success(t("dash.billing.inline_funded"));
        onFunded?.(newBalance);
      }}
    />
  ) : null;

  return { openAddFunds: () => setOpen(true), addFundsDialog };
}
