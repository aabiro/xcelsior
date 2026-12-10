"use client";

import { createPortal } from "react-dom";
import { useCallback, useEffect, useState } from "react";
import { Elements, PaymentElement, useStripe, useElements } from "@stripe/react-stripe-js";
import { Button } from "@/components/ui/button";
import { createSetupIntent } from "@/lib/api";
import { getStripeElementsOptions, STRIPE_PAYMENT_ELEMENT_OPTIONS } from "@/lib/stripe-appearance";
import { getStripePromise } from "@/lib/stripe-client";
import { toast } from "sonner";
import { X, CreditCard, Loader2, ShieldCheck, Sparkles, CheckCircle2, AlertCircle } from "lucide-react";
import posthog from "posthog-js";
import { useStaticBackdrop } from "@/components/ui/use-static-backdrop";
import { ModalFooter } from "@/components/billing/modal-footer";

/** The account's auto-reload setting, which decides when a saved card is charged. */
export interface AutoReloadSetting {
  enabled: boolean;
  amount_cad: number;
  threshold_cad: number;
}

interface PaymentMethodModalProps {
  onClose: () => void;
  onSuccess: () => void | Promise<void>;
  autoReload?: AutoReloadSetting;
}

/**
 * When a saved card is charged, stated exactly.
 *
 * Stripe's own line for an off-session SetupIntent says the card may be charged
 * "for future payments", which read as a standing authorisation even with
 * auto-reload off. It is not one: the only off-session charges are the ones a
 * customer starts by adding credits, and the auto-reload sweep, which selects
 * only wallets with auto-reload on (billing.py, `auto_topup_enabled = true`).
 * So Stripe's line is off; with auto-reload on, this sentence states its terms.
 */
export function savedCardConsent(autoReload?: AutoReloadSetting): string {
  if (autoReload?.enabled) {
    return (
      `It is charged when you add credits, and by auto-reload: ` +
      `$${autoReload.amount_cad.toFixed(2)} whenever your balance falls below ` +
      `$${autoReload.threshold_cad.toFixed(2)}.`
    );
  }
  // With auto-reload off nothing charges the card unless the customer adds
  // credits, so nothing more is said (owner, 2026-12-09).
  return "";
}

function ModalShell({ onClose, children }: { onClose: () => void; children: React.ReactNode }) {
  const { panel, onBackdropClick } = useStaticBackdrop(onClose);
  // Portalled to <body> like the shared Dialog: rendered inside <main>, the
  // overlay's z-index was trapped below the dashboard top bar, which then
  // drew over the modal's title, undimmed.
  return createPortal(
    <div
      className="dashboard-site-modal-overlay fixed inset-0 z-[300] flex items-center justify-center"
      onClick={onBackdropClick}
    >
      {/* Capped to the viewport and scrolls inside: centred in a fixed overlay, a
          taller panel was clipped at both edges, hiding the title and the buttons. */}
      <div
        ref={panel}
        role="dialog"
        aria-modal="true"
        aria-label="Add a card"
        className="dashboard-site-modal-panel brand-top-accent mx-4 max-h-[calc(100dvh-2rem)] w-full max-w-md overflow-y-auto overscroll-contain rounded-2xl border p-6 shadow-2xl animate-in fade-in zoom-in-95 duration-200"
      >
        <div className="mb-5 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald/20 to-accent-cyan/10 ring-1 ring-emerald/20">
              <CreditCard className="h-5 w-5 text-emerald" />
            </div>
            <div>
              <h2 className="text-lg font-semibold">Add a card</h2>
              <p className="text-xs text-text-muted">Save a card for faster top-ups</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-lg p-1.5 text-text-muted transition-colors hover:bg-background hover:text-text-primary"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        {children}
      </div>
    </div>,
    document.body,
  );
}

/**
 * What the dialog shows once Stripe answers. It stays open on the result: it
 * used to close the instant the card saved, so the save read as a flash, with
 * nothing to say it had worked (owner, 2026-12-09).
 */
type SaveOutcome = { kind: "saved" } | { kind: "processing" };

function SavedState({ outcome, onDone }: { outcome: SaveOutcome; onDone: () => void }) {
  const saved = outcome.kind === "saved";
  return (
    <div className="flex flex-col items-center py-4 text-center" role="status" data-testid="card-saved">
      <div
        className={`mb-4 flex h-16 w-16 items-center justify-center rounded-full ring-1 animate-in zoom-in-50 duration-300 ${
          saved ? "bg-emerald/10 ring-emerald/30" : "bg-accent-cyan/10 ring-accent-cyan/30"
        }`}
      >
        {saved ? <CheckCircle2 className="h-8 w-8 text-emerald" /> : <Loader2 className="h-8 w-8 animate-spin text-accent-cyan" />}
      </div>
      <p className="text-lg font-semibold">{saved ? "Card saved" : "Your bank is still checking the card"}</p>
      <p className="mt-1 max-w-xs text-sm text-text-muted">
        {saved
          ? "It is ready for top-ups. It shows under Payment Methods."
          : "It shows under Payment Methods once your bank confirms it, usually within a minute."}
      </p>
      <Button className="mt-6 w-full" onClick={onDone}>
        Done
      </Button>
    </div>
  );
}

function AddCardForm({ onClose, onSuccess, autoReload }: PaymentMethodModalProps & { clientSecret: string }) {
  const stripe = useStripe();
  const elements = useElements();
  const [paymentReady, setPaymentReady] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<SaveOutcome | null>(null);

  const handleSave = useCallback(async () => {
    if (!stripe || !elements || submitting) return;
    setSubmitting(true);
    setProblem(null);
    try {
      const { error, setupIntent } = await stripe.confirmSetup({
        elements,
        confirmParams: { return_url: window.location.href },
        redirect: "if_required",
      });
      if (error) {
        // Stripe already marks a field it rejects inside the form; anything
        // else (a decline, a network fault) is said once, here, not in a toast.
        if (error.type !== "validation_error") setProblem(error.message || "The card could not be saved. Try again.");
        return;
      }
      if (setupIntent?.status === "succeeded" || setupIntent?.status === "processing") {
        if (setupIntent.status === "succeeded") posthog.capture("payment_method_added", { payment_type: "card" });
        setOutcome({ kind: setupIntent.status === "succeeded" ? "saved" : "processing" });
        // The list behind the dialog refreshes while the result shows.
        void Promise.resolve(onSuccess()).catch(() => {});
      }
    } catch (err) {
      posthog.captureException(err instanceof Error ? err : new Error(String(err)));
      setProblem(err instanceof Error ? err.message : "The card could not be saved. Try again.");
    } finally {
      setSubmitting(false);
    }
  }, [stripe, elements, submitting, onSuccess]);

  if (outcome) return <SavedState outcome={outcome} onDone={onClose} />;

  return (
    <>
      <div className="mb-4 rounded-xl border border-border bg-background/60 p-4">
        <div className="mb-3 flex items-center gap-2 text-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          <Sparkles className="h-3.5 w-3.5 text-accent-cyan" />
          Payment method
        </div>
        <PaymentElement
          onChange={(e) => setPaymentReady(e.complete)}
          // Stripe's generic "future payments" line is replaced by the exact
          // statement below, which follows the auto-reload setting.
          options={{ ...STRIPE_PAYMENT_ELEMENT_OPTIONS, terms: { card: "never" } }}
        />
      </div>
      {problem ? (
        <div role="alert" className="mb-4 flex items-start gap-2 rounded-lg border border-accent-red/30 bg-accent-red/5 p-3" data-testid="card-problem">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-accent-red" />
          <p className="text-xs text-text-primary">{problem}</p>
        </div>
      ) : null}
      <div className="flex items-start gap-2 rounded-lg border border-accent-cyan/15 bg-accent-cyan/5 p-3">
        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-accent-cyan" />
        <p className="text-xs text-text-secondary" data-testid="saved-card-consent">
          Your card is saved securely with Stripe.
          {savedCardConsent(autoReload) ? ` ${savedCardConsent(autoReload)}` : null}
        </p>
      </div>
      <ModalFooter>
        <Button variant="outline" className="flex-1" onClick={onClose} disabled={submitting}>
          Cancel
        </Button>
        <Button className="flex-1" onClick={handleSave} disabled={!paymentReady || submitting}>
          {submitting ? (
            <><Loader2 className="h-4 w-4 animate-spin" /> Saving…</>
          ) : (
            "Save card"
          )}
        </Button>
      </ModalFooter>
    </>
  );
}

export function PaymentMethodModal({ onClose, onSuccess, autoReload }: PaymentMethodModalProps) {
  const [clientSecret, setClientSecret] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const stripePromise = getStripePromise();

  useEffect(() => {
    createSetupIntent()
      .then((res) => {
        if (!res.client_secret) {
          toast.error("Saving cards is temporarily unavailable.");
          onClose();
          return;
        }
        setClientSecret(res.client_secret);
      })
      .catch((err) => {
        toast.error(err instanceof Error ? err.message : "Could not start card setup");
        onClose();
      })
      .finally(() => setLoading(false));
  }, [onClose]);

  if (!stripePromise) {
    return (
      <ModalShell onClose={onClose}>
        <p className="text-sm text-text-secondary">Card payments are not configured.</p>
        <Button variant="outline" className="mt-4 w-full" onClick={onClose}>Close</Button>
      </ModalShell>
    );
  }

  if (loading || !clientSecret) {
    return (
      <ModalShell onClose={onClose}>
        <div className="flex justify-center py-8">
          <Loader2 className="h-8 w-8 animate-spin text-text-muted" />
        </div>
      </ModalShell>
    );
  }

  return (
    <ModalShell onClose={onClose}>
      <Elements stripe={stripePromise} options={getStripeElementsOptions(clientSecret)}>
        <AddCardForm onClose={onClose} onSuccess={onSuccess} clientSecret={clientSecret} autoReload={autoReload} />
      </Elements>
    </ModalShell>
  );
}
