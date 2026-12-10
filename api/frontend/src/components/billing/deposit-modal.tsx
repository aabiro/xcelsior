"use client";

import { createPortal } from "react-dom";
import { useState, useCallback, useEffect } from "react";
import { Elements, PaymentElement, useStripe, useElements } from "@stripe/react-stripe-js";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import {
  createPaymentIntent,
  fetchWallet,
  checkPayPalEnabled,
  createPayPalOrder,
  capturePayPalOrder,
  updateProfile,
} from "@/lib/api";
import { getStripeElementsOptions, STRIPE_PAYMENT_ELEMENT_OPTIONS } from "@/lib/stripe-appearance";
import { getStripePromise } from "@/lib/stripe-client";
import { useAuth } from "@/lib/auth";
import { PillToggle } from "@/components/dashboard/pill-toggle";
import { useStaticBackdrop } from "@/components/ui/use-static-backdrop";
import { ModalFooter } from "@/components/billing/modal-footer";
import { AdminCreditForm } from "@/components/billing/admin-credit";
import { toast } from "sonner";
import { X, CreditCard, Loader2, CheckCircle, ShieldCheck } from "lucide-react";

interface DepositModalProps {
  customerId: string;
  onClose: () => void;
  onSuccess: (newBalance: number) => void;
}

type DepositFormProps = DepositModalProps & {
  /** Admin-only pay/credit switch, shown where switching cannot lose a payment in progress. */
  toolbar?: React.ReactNode;
};

const PRESETS = [10, 25, 50, 100, 250, 500];
/** The server refuses less (api/routes/billing.py `_MIN_TOPUP_CAD`); a test holds the two equal. */
export const MIN_TOPUP_CAD = 5;
export const MAX_TOPUP_CAD = 10000;

const money = (n: number) => n.toLocaleString("en-CA", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** What is wrong with a typed amount, said as soon as it is typed; null when it is fine or empty. */
export function topupAmountProblem(raw: string, min = MIN_TOPUP_CAD, max = MAX_TOPUP_CAD): string | null {
  const text = raw.trim();
  if (!text) return null;
  const n = Number(text);
  if (!Number.isFinite(n)) return "Enter an amount in dollars, like 25.";
  if (n < min) return `The minimum top-up is $${money(min)}.`;
  if (n > max) return `The most you can add at once is $${money(max)}.`;
  return null;
}

async function pollWalletBalance(
  customerId: string,
  previousBalance: number,
  expectedIncrease: number,
  maxAttempts = 24,
): Promise<number> {
  for (let i = 0; i < maxAttempts; i++) {
    const { wallet } = await fetchWallet(customerId);
    if (wallet.balance_cad >= previousBalance + expectedIncrease - 0.01) {
      return wallet.balance_cad;
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error("Payment received but wallet not credited yet. Please refresh in a moment.");
}

function AmountStep({
  amount,
  setAmount,
  isValid,
  numericAmount,
  onCancel,
  onContinue,
  continueLabel,
  minAmount = MIN_TOPUP_CAD,
  maxAmount = MAX_TOPUP_CAD,
}: {
  amount: string;
  setAmount: (v: string) => void;
  isValid: boolean;
  numericAmount: number;
  onCancel: () => void;
  onContinue: () => void;
  continueLabel?: string;
  minAmount?: number;
  maxAmount?: number;
}) {
  const { user } = useAuth();
  const [showAmountError, setShowAmountError] = useState(false);
  const [businessName, setBusinessName] = useState(user?.business_name || "");
  const [gstNumber, setGstNumber] = useState(user?.gst_hst_number || "");
  const [savingProfile, setSavingProfile] = useState(false);
  // Said as soon as the amount is typed; an empty box is asked for on Continue.
  const amountProblem =
    topupAmountProblem(amount, minAmount, maxAmount) ??
    (showAmountError && !isValid ? `Enter an amount from $${money(minAmount)} to $${money(maxAmount)}.` : null);

  const handleContinue = async () => {
    if (!isValid) {
      setShowAmountError(true);
      return;
    }
    setShowAmountError(false);
    const nextBusiness = businessName.trim();
    const nextGst = gstNumber.trim();
    const savedBusiness = (user?.business_name || "").trim();
    const savedGst = (user?.gst_hst_number || "").trim();
    if (nextBusiness !== savedBusiness || nextGst !== savedGst) {
      setSavingProfile(true);
      try {
        await updateProfile({ business_name: nextBusiness, gst_hst_number: nextGst });
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Could not save business details");
        setSavingProfile(false);
        return;
      }
      setSavingProfile(false);
    }
    onContinue();
  };

  return (
    <>
      <div className="mb-4">
        <Label className="mb-2 block text-text-secondary text-xs">Quick select</Label>
        <div className="grid grid-cols-3 gap-2">
          {PRESETS.map((p) => (
            <button
              key={p}
              onClick={() => setAmount(String(p))}
              className={`rounded-lg border px-3 py-2.5 text-sm font-mono transition-colors ${
                amount === String(p)
                  ? "border-emerald bg-emerald/10 text-emerald"
                  : "border-border bg-background text-text-secondary hover:border-text-muted"
              }`}
            >
              ${p}
            </button>
          ))}
        </div>
      </div>
      <div className="mb-6">
        <Label htmlFor="amount" className="mb-1.5 block text-text-secondary text-xs">
          Custom amount (CAD)
        </Label>
        <div className="relative">
          <span className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted font-mono text-sm">$</span>
          <Input
            id="amount"
            type="text"
            inputMode="decimal"
            placeholder="0.00"
            value={amount}
            onChange={(e) => {
              setAmount(e.target.value);
              setShowAmountError(false);
            }}
            aria-invalid={amountProblem ? true : undefined}
            aria-describedby={amountProblem ? "amount-problem" : undefined}
            className={`pl-8 font-mono ${amountProblem ? "border-accent-red/60 focus-visible:ring-accent-red/40" : ""}`}
          />
        </div>
        {amountProblem ? (
          <p id="amount-problem" role="alert" className="mt-1.5 text-xs text-accent-red" data-testid="amount-problem">
            {amountProblem}
          </p>
        ) : (
          <p className="mt-1.5 text-[11px] text-text-muted">
            From ${money(minAmount)} to ${money(maxAmount)}.
          </p>
        )}
      </div>
      <div className="space-y-3 rounded-xl border border-border/70 bg-background/50 p-3">
        <p className="text-[11px] leading-relaxed text-text-muted">
          Optional. Add these if you are buying for a business. Individuals can leave them blank.
        </p>
        <div>
          <Label htmlFor="business-name" className="mb-1.5 block text-text-secondary text-xs">
            Business name
          </Label>
          <Input autoComplete="organization"
            id="business-name"
            value={businessName}
            onChange={(event) => setBusinessName(event.target.value)}
            placeholder="Registered business name"
            maxLength={200}
          />
        </div>
        <div>
          <Label htmlFor="gst-number" className="mb-1.5 block text-text-secondary text-xs">
            GST/HST number
          </Label>
          <Input autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false}
            id="gst-number"
            value={gstNumber}
            onChange={(event) => setGstNumber(event.target.value)}
            placeholder="123456789RT0001"
            maxLength={20}
          />
        </div>
      </div>
      <ModalFooter>
        <Button variant="outline" className="flex-1" onClick={onCancel} disabled={savingProfile}>Cancel</Button>
        <Button variant="success" className="flex-1" onClick={handleContinue} disabled={savingProfile}>
          {savingProfile ? "Saving…" : (continueLabel ?? (isValid ? `Continue, $${numericAmount.toFixed(2)}` : "Continue"))}
        </Button>
      </ModalFooter>
    </>
  );
}

function ModalShell({
  onClose,
  subtitle,
  toolbar,
  children,
}: {
  onClose: () => void;
  subtitle: string;
  toolbar?: React.ReactNode;
  children: React.ReactNode;
}) {
  const { panel, onBackdropClick } = useStaticBackdrop(onClose);
  // Portalled to <body> like the shared Dialog: rendered inside <main>, the
  // overlay's z-index was trapped below the dashboard top bar, which then
  // drew over the modal's title, undimmed.
  return createPortal(
    <div className="dashboard-site-modal-overlay fixed inset-0 z-[300] flex items-center justify-center" onClick={onBackdropClick}>
      {/* Capped to the viewport and scrolls inside: centred in a fixed overlay, a
          taller panel was clipped at both edges, hiding the title and the buttons. */}
      <div
        ref={panel}
        role="dialog"
        aria-modal="true"
        aria-label="Add Credits"
        className="dashboard-site-modal-panel brand-top-accent mx-4 max-h-[calc(100dvh-2rem)] w-full max-w-md overflow-y-auto overscroll-contain rounded-2xl border p-6 shadow-2xl animate-in fade-in zoom-in-95 duration-200"
      >
        <div className="flex items-center justify-between mb-5">
          <div className="flex items-center gap-2">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald/20 to-accent-cyan/10 ring-1 ring-emerald/20">
              <CreditCard className="h-5 w-5 text-emerald" />
            </div>
            <div>
              <h2 className="text-lg font-semibold">Add Credits</h2>
              <p className="text-xs text-text-muted">{subtitle}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-lg p-1.5 text-text-muted hover:bg-background hover:text-text-primary transition-colors"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        {toolbar && <div className="mb-5 flex justify-center">{toolbar}</div>}
        {children}
      </div>
    </div>,
    document.body,
  );
}

function PayPalButton({
  customerId,
  amountCad,
  onSuccess,
  disabled,
}: {
  customerId: string;
  amountCad: number;
  onSuccess: (balance: number) => void;
  disabled?: boolean;
}) {
  const [loading, setLoading] = useState(false);

  const handlePayPal = async () => {
    setLoading(true);
    try {
      const { order_id } = await createPayPalOrder(customerId, amountCad);
      const approvalUrl = `https://www.${
        process.env.NEXT_PUBLIC_PAYPAL_MODE === "live" ? "" : "sandbox."
      }paypal.com/checkoutnow?token=${order_id}`;
      const popup = window.open(approvalUrl, "paypal_checkout", "width=500,height=700,left=200,top=100");
      if (!popup) {
        toast.error("Please allow popups for PayPal checkout");
        setLoading(false);
        return;
      }
      const poll = setInterval(async () => {
        if (!popup.closed) return;
        clearInterval(poll);
        try {
          const result = await capturePayPalOrder(customerId, order_id);
          toast.success(`$${result.amount_cad.toFixed(2)} CAD added via PayPal`);
          onSuccess(result.balance_cad);
        } catch {
          toast.info("PayPal payment was not completed");
        } finally {
          setLoading(false);
        }
      }, 500);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "PayPal checkout failed");
      setLoading(false);
    }
  };

  return (
    <button
      onClick={handlePayPal}
      disabled={disabled || loading}
      className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#ffc439] bg-[#ffc439] px-4 py-2.5 text-sm font-semibold text-[#003087] transition-colors hover:bg-[#f0b929] disabled:opacity-50"
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
      {loading ? "Processing…" : "Pay with PayPal"}
    </button>
  );
}

function PayPalOnlyDepositForm({ customerId, onClose, onSuccess, toolbar }: DepositFormProps) {
  const [amount, setAmount] = useState("");
  const [step, setStep] = useState<"amount" | "pay" | "success" | "unavailable">("amount");
  const [paypalAvailable, setPaypalAvailable] = useState<boolean | null>(null);
  const numericAmount = Number(amount.trim());
  const isValid = amount.trim() !== "" && topupAmountProblem(amount) === null;

  useEffect(() => {
    checkPayPalEnabled()
      .then((r) => {
        setPaypalAvailable(r.enabled);
        if (!r.enabled) setStep("unavailable");
      })
      .catch(() => {
        setPaypalAvailable(false);
        setStep("unavailable");
      });
  }, []);

  if (step === "unavailable" || paypalAvailable === false) {
    return (
      <ModalShell onClose={onClose} subtitle="Payments unavailable" toolbar={toolbar}>
        <p className="text-sm text-text-secondary mb-4">
          Card payments are not configured and PayPal is unavailable. Please contact support to add credits.
        </p>
        <Button variant="outline" className="w-full" onClick={onClose}>Close</Button>
      </ModalShell>
    );
  }

  if (paypalAvailable === null) {
    return (
      <ModalShell onClose={onClose} subtitle="Loading payment options">
        <div className="flex justify-center py-8">
          <Loader2 className="h-8 w-8 animate-spin text-text-muted" />
        </div>
      </ModalShell>
    );
  }

  return (
    <ModalShell
      onClose={onClose}
      subtitle={step === "success" ? "Payment complete" : "Pay with PayPal"}
      toolbar={step === "amount" ? toolbar : undefined}
    >
      {step === "success" ? (
        <div className="flex flex-col items-center py-8">
          <div className="flex h-16 w-16 items-center justify-center rounded-full bg-emerald/10 mb-4">
            <CheckCircle className="h-8 w-8 text-emerald" />
          </div>
          <p className="text-lg font-semibold">Payment Successful</p>
          <p className="text-sm text-text-muted mt-1">${numericAmount.toFixed(2)} CAD has been added to your wallet</p>
        </div>
      ) : step === "amount" ? (
        <AmountStep
          amount={amount}
          setAmount={setAmount}
          isValid={isValid}
          numericAmount={numericAmount}
          onCancel={onClose}
          onContinue={() => setStep("pay")}
        />
      ) : (
        <>
          <div className="mb-4 rounded-lg border border-border bg-background p-3 flex items-center justify-between">
            <span className="text-sm text-text-secondary">Deposit amount</span>
            <span className="text-lg font-bold font-mono">${numericAmount.toFixed(2)} CAD</span>
          </div>
          <PayPalButton
            customerId={customerId}
            amountCad={numericAmount}
            onSuccess={(balance) => {
              setStep("success");
              setTimeout(() => onSuccess(balance), 1200);
            }}
          />
          <p className="mt-2 text-[11px] leading-relaxed text-text-muted">
            PayPal here adds credits to your wallet only. GPU jobs always spend wallet balance.
          </p>
          <Button variant="outline" className="w-full mt-3" onClick={() => setStep("amount")}>Back</Button>
        </>
      )}
    </ModalShell>
  );
}

function DepositPaymentStep({
  customerId,
  numericAmount,
  chargeAmount,
  taxAmount,
  taxEnabled,
  onBack,
  onSuccess,
  paypalAvailable,
}: {
  customerId: string;
  numericAmount: number;
  chargeAmount: number;
  taxAmount: number;
  taxEnabled: boolean;
  onBack: () => void;
  onSuccess: (balance: number) => void;
  paypalAvailable: boolean;
}) {
  const stripe = useStripe();
  const elements = useElements();
  const [submitting, setSubmitting] = useState(false);
  const [paymentReady, setPaymentReady] = useState(false);
  const payTotal = chargeAmount > 0 ? chargeAmount : numericAmount;

  const handlePayment = useCallback(async () => {
    if (!stripe || !elements || submitting) return;
    setSubmitting(true);
    try {
      const baseline = await fetchWallet(customerId);
      const previousBalance = baseline.wallet.balance_cad;
      const { error, paymentIntent } = await stripe.confirmPayment({
        elements,
        confirmParams: { return_url: window.location.href },
        redirect: "if_required",
      });
      if (error) {
        toast.error(error.message || "Payment failed");
        return;
      }
      if (paymentIntent?.status === "succeeded") {
        // Wallet is credited pretax credit amount, not charged total.
        const newBalance = await pollWalletBalance(customerId, previousBalance, numericAmount);
        toast.success(`$${numericAmount.toFixed(2)} CAD credits added to wallet`);
        onSuccess(newBalance);
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Payment failed");
    } finally {
      setSubmitting(false);
    }
  }, [stripe, elements, customerId, numericAmount, submitting, onSuccess]);

  return (
    <>
      <div className="mb-4 space-y-2 rounded-xl border border-border/80 bg-background/80 p-3.5">
        <div className="flex items-center justify-between text-sm">
          <span className="text-text-secondary">Credits</span>
          <span className="font-mono font-medium">${numericAmount.toFixed(2)} CAD</span>
        </div>
        {taxEnabled && taxAmount > 0 && (
          <div className="flex items-center justify-between text-sm">
            <span className="text-text-secondary">Tax (from account location)</span>
            <span className="font-mono font-medium">${taxAmount.toFixed(2)} CAD</span>
          </div>
        )}
        <div className="flex items-center justify-between border-t border-border/60 pt-2 text-sm">
          <span className="font-medium text-text-primary">You pay</span>
          <div className="flex items-center gap-2">
            <span className="text-lg font-bold font-mono">${payTotal.toFixed(2)}</span>
            <span className="text-xs text-text-muted">CAD</span>
            <button type="button" onClick={onBack} className="text-xs text-accent-cyan hover:underline ml-1">
              Change
            </button>
          </div>
        </div>
        <p className="text-[11px] text-text-muted leading-relaxed">
          Tax uses your account country/province (Settings, Account tab). Wallet receives credits only;
          tax is remitted via Stripe Tax.
        </p>
      </div>

      <div className="mb-4 rounded-xl border border-border bg-background/60 p-4">
        <div className="mb-3 flex items-center gap-2 text-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          <ShieldCheck className="h-3.5 w-3.5 text-accent-cyan" />
          Secure payment, processed by Stripe
        </div>
        <PaymentElement
          onChange={(e) => setPaymentReady(e.complete)}
          options={STRIPE_PAYMENT_ELEMENT_OPTIONS}
        />
      </div>

      {paypalAvailable && (
        <div className="rounded-xl border border-border/70 bg-background/70 p-4">
          <div className="mb-3 flex items-center gap-3">
            <div className="h-px flex-1 bg-border" />
            <span className="text-[11px] font-medium uppercase tracking-[0.18em] text-text-muted">Or use PayPal</span>
            <div className="h-px flex-1 bg-border" />
          </div>
          <PayPalButton customerId={customerId} amountCad={numericAmount} onSuccess={onSuccess} disabled={submitting} />
          <p className="mt-2 text-[11px] text-text-muted">
            PayPal tops up credits only (tax not applied on this path yet).
          </p>
        </div>
      )}

      <ModalFooter>
        <Button variant="outline" className="flex-1" onClick={onBack} disabled={submitting}>Back</Button>
        <Button variant="success" className="flex-1" onClick={handlePayment} disabled={!paymentReady || submitting}>
          {submitting ? (
            <><Loader2 className="h-4 w-4 animate-spin" /> Processing…</>
          ) : (
            <>Pay ${payTotal.toFixed(2)} CAD</>
          )}
        </Button>
      </ModalFooter>
    </>
  );
}

function DepositForm({ customerId, onClose, onSuccess, toolbar }: DepositFormProps) {
  const [amount, setAmount] = useState("");
  const [step, setStep] = useState<"amount" | "pay" | "success">("amount");
  const [clientSecret, setClientSecret] = useState<string | null>(null);
  const [intentLoading, setIntentLoading] = useState(false);
  const [paypalAvailable, setPaypalAvailable] = useState(false);
  const [taxAmount, setTaxAmount] = useState(0);
  const [chargeAmount, setChargeAmount] = useState(0);
  const [taxEnabled, setTaxEnabled] = useState(false);

  const numericAmount = Number(amount.trim());
  const isValid = amount.trim() !== "" && topupAmountProblem(amount) === null;

  useEffect(() => {
    checkPayPalEnabled().then((r) => setPaypalAvailable(r.enabled)).catch(() => {});
  }, []);

  const handleProceedToPay = useCallback(async () => {
    if (!isValid || intentLoading) return;
    setIntentLoading(true);
    try {
      // Tax location comes from account profile (country/province) server-side.
      const { intent } = await createPaymentIntent(customerId, numericAmount);
      if (!intent.client_secret) {
        toast.error("Card payments are temporarily unavailable on the server.");
        return;
      }
      setClientSecret(intent.client_secret);
      setTaxAmount(Number(intent.tax_amount_cad || 0));
      setChargeAmount(Number(intent.charge_amount_cad || numericAmount));
      setTaxEnabled(Boolean(intent.tax_enabled));
      setStep("pay");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Could not start checkout");
    } finally {
      setIntentLoading(false);
    }
  }, [customerId, numericAmount, isValid, intentLoading]);

  const stripePromise = getStripePromise();

  return (
    <ModalShell
      onClose={onClose}
      subtitle={
        step === "amount" ? "Choose deposit amount" : step === "pay" ? "Enter payment details" : "Payment complete"
      }
      toolbar={step === "amount" ? toolbar : undefined}
    >
      {step === "success" ? (
        <div className="flex flex-col items-center py-8">
          <div className="flex h-16 w-16 items-center justify-center rounded-full bg-emerald/10 mb-4">
            <CheckCircle className="h-8 w-8 text-emerald" />
          </div>
          <p className="text-lg font-semibold">Payment Successful</p>
          <p className="text-sm text-text-muted mt-1">${numericAmount.toFixed(2)} CAD has been added to your wallet</p>
        </div>
      ) : step === "amount" ? (
        <AmountStep
          amount={amount}
          setAmount={setAmount}
          isValid={isValid}
          numericAmount={numericAmount}
          onCancel={onClose}
          onContinue={handleProceedToPay}
          continueLabel={intentLoading ? "Preparing checkout…" : undefined}
        />
      ) : clientSecret && stripePromise ? (
        <Elements stripe={stripePromise} options={getStripeElementsOptions(clientSecret)}>
          <DepositPaymentStep
            customerId={customerId}
            numericAmount={numericAmount}
            chargeAmount={chargeAmount}
            taxAmount={taxAmount}
            taxEnabled={taxEnabled}
            onBack={() => {
              setStep("amount");
              setClientSecret(null);
            }}
            onSuccess={(balance) => {
              setStep("success");
              setTimeout(() => onSuccess(balance), 1200);
            }}
            paypalAvailable={paypalAvailable}
          />
        </Elements>
      ) : (
        <div className="flex justify-center py-8">
          <Loader2 className="h-8 w-8 animate-spin text-text-muted" />
        </div>
      )}
    </ModalShell>
  );
}

export function DepositModal(props: DepositModalProps) {
  const { user } = useAuth();
  const isAdmin = Boolean(user?.is_admin);
  // Platform admins can also credit without paying — in test and production —
  // so a paid flow can be exercised end to end without a card. Admins start on
  // the credit: defaulting to Pay sent an admin topping up their own wallet
  // straight into a live card charge. Null until a side is picked, so the
  // default follows `user` if it resolves after the modal mounts.
  const [picked, setMode] = useState<"pay" | "admin" | null>(null);
  const mode = picked ?? (isAdmin ? "admin" : "pay");
  const stripe = getStripePromise();
  const toolbar = isAdmin ? (
    <div className="flex flex-col items-center gap-2">
      <PillToggle
        value={mode}
        onChange={(id) => setMode(id as "pay" | "admin")}
        options={[
          { id: "admin", label: "Admin credit" },
          { id: "pay", label: "Real payment" },
        ]}
      />
      {mode === "pay" && (
        <p className="text-center text-[11px] leading-relaxed text-accent-gold">
          This charges a real card. Switch to Admin credit to add credits without paying.
        </p>
      )}
    </div>
  ) : undefined;
  if (isAdmin && mode === "admin") {
    return (
      <ModalShell onClose={props.onClose} subtitle="Credit without payment" toolbar={toolbar}>
        <AdminCreditForm
          customerId={props.customerId}
          onCancel={props.onClose}
          onCredited={(balance) => props.onSuccess(balance)}
        />
      </ModalShell>
    );
  }
  if (!stripe) {
    return <PayPalOnlyDepositForm {...props} toolbar={toolbar} />;
  }
  return <DepositForm {...props} toolbar={toolbar} />;
}
