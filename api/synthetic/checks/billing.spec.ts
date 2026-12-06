/**
 * billing — the account's wallet, history and invoices answer with real,
 * self-consistent money, and a quote can be priced.
 *
 * Read-only. Paying is not exercised: there is no card on the test account,
 * and no check here creates a charge.
 */
import { test, expect, json } from "../lib/api";

type Wallet = {
  customer_id: string;
  status: string;
  balance_micros: number;
  total_deposited_micros: number;
  total_spent_micros: number;
  total_refunded_micros: number;
};

test("the wallet is this account's, in integer micros, and adds up", async ({ session }) => {
  const { wallet } = await json<{ wallet: Wallet }>(await session.api.get(`/api/billing/wallet/${session.customerId}`));
  expect(wallet.customer_id, "the wallet belongs to another customer").toBe(session.customerId);
  for (const key of ["balance_micros", "total_deposited_micros", "total_spent_micros", "total_refunded_micros"] as const) {
    expect(Number.isInteger(wallet[key]), `${key} is not integer micros: ${wallet[key]}`).toBe(true);
  }
  expect(wallet.balance_micros, "negative balance").toBeGreaterThanOrEqual(0);
  // Deposits plus refunds, minus spend, is the balance. Credits that are not
  // deposits (free credits, admin grants) can only add to it.
  expect(
    wallet.balance_micros,
    "the balance is below what deposits, refunds and spend allow",
  ).toBeGreaterThanOrEqual(wallet.total_deposited_micros + wallet.total_refunded_micros - wallet.total_spent_micros);
});

test("wallet history and invoices answer", async ({ session }) => {
  const history = await json<Record<string, unknown>>(
    await session.api.get(`/api/billing/wallet/${session.customerId}/history?limit=20`),
  );
  expect(JSON.stringify(history).length, "empty history response").toBeGreaterThan(2);
  await json(await session.api.get(`/api/billing/invoices/${session.customerId}`));
});

test("an hourly rate is quoted for a GPU on the rate card", async ({ session }) => {
  const card = await json<{ models: Array<{ gpu_model: string; base_rate_cad: number }> }>(
    await session.api.get("/api/pricing/models"),
  );
  const model = card.models?.[0];
  test.skip(!model, "the rate card is empty; the inventory check reports that");
  const quote = await json<{ total_per_hour: number; gpu_model: string }>(
    await session.api.get(`/api/pricing/rates?gpu_model=${encodeURIComponent(model.gpu_model)}`),
  );
  expect(quote.gpu_model, "the quote is for a different GPU").toBe(model.gpu_model);
  expect(quote.total_per_hour, `${model.gpu_model} hourly rate`).toBeGreaterThan(0);
});
