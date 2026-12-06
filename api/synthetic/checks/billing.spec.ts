/**
 * billing — the account's wallet, history and invoices answer with real,
 * self-consistent money (the history is a ledger whose running balance ends
 * at the wallet's balance; every invoice adds up), and a quote can be priced.
 *
 * Read-only. Paying is not exercised: there is no card on the test account,
 * and no check here creates a charge.
 */
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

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

type Tx = {
  tx_id: string;
  tx_type: string;
  created_at: number;
  amount_micros: number;
  balance_after_micros: number;
  amount_cad: number;
};

test("the wallet history is a ledger that adds up to the balance", async ({ session }) => {
  // Read twice if a charge lands between the two reads; a third mismatch is real.
  let wallet = {} as Wallet;
  let txs: Tx[] = [];
  for (let attempt = 0; attempt < 2; attempt++) {
    const history = await json<{ transactions: Tx[] }>(
      await session.api.get(`/api/billing/wallet/${session.customerId}/history?limit=50`),
    );
    txs = history.transactions;
    wallet = (await json<{ wallet: Wallet }>(await session.api.get(`/api/billing/wallet/${session.customerId}`))).wallet;
    if (!Array.isArray(txs) || !txs.length || txs[0].balance_after_micros === wallet.balance_micros) break;
  }
  expect(Array.isArray(txs), "the history has no transactions list").toBe(true);
  const moved = wallet.total_deposited_micros + wallet.total_spent_micros + wallet.total_refunded_micros;
  expect(txs.length || moved === 0, `the history is empty, but the wallet has moved ${moved} micros`).toBeTruthy();
  test.skip(!txs.length, "the account has no transactions yet");
  expect(txs[0].balance_after_micros, "the newest transaction does not leave the wallet's balance").toBe(wallet.balance_micros);
  const wrong: string[] = [];
  txs.forEach((tx, i) => {
    if (!Number.isInteger(tx.amount_micros) || !Number.isInteger(tx.balance_after_micros)) wrong.push(`${tx.tx_id}: not integer micros`);
    if (Math.abs(tx.amount_cad - tx.amount_micros / 1_000_000) > 0.006) wrong.push(`${tx.tx_id}: dollars and micros disagree`);
    const older = txs[i + 1];
    if (!older) return;
    if (older.created_at > tx.created_at) wrong.push(`${tx.tx_id}: out of order`);
    if (tx.balance_after_micros - tx.amount_micros !== older.balance_after_micros) {
      wrong.push(`${tx.tx_id}: balance ${older.balance_after_micros} + ${tx.amount_micros} ≠ ${tx.balance_after_micros}`);
    }
  });
  expectNone(wrong, "ledger entries that do not add up");
});

test("every invoice adds up", async ({ session }) => {
  const { invoices } = await json<{
    invoices: Array<{ invoice_id: string; period_start: number; period_end: number; subtotal_cad: number; tax_cad: number; total_cad: number; tax_rate: number }>;
  }>(await session.api.get(`/api/billing/invoices/${session.customerId}`));
  expect(Array.isArray(invoices), "invoices is not a list").toBe(true);
  const wrong = invoices
    .filter(
      (inv) =>
        Math.abs(inv.subtotal_cad + inv.tax_cad - inv.total_cad) > 0.011 ||
        inv.tax_rate < 0 ||
        inv.total_cad < 0 ||
        inv.period_end < inv.period_start,
    )
    .map((inv) => `${inv.invoice_id}: ${inv.subtotal_cad} + ${inv.tax_cad} tax → ${inv.total_cad}`);
  expectNone(wrong, "invoices whose numbers do not add up");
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
