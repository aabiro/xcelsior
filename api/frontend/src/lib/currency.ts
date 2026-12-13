import releaseFacts from "./release-facts.json";

/**
 * The one currency Xcelsior charges, credits and pays out in (ISO 4217).
 *
 * Written into release-facts.json from `CURRENCY` in billing/money.py, the one
 * place the code names it; tests/test_the_currency_is_named_once.py fails on a
 * literal anywhere else. Format money with `Intl.NumberFormat(..., { currency:
 * CURRENCY })` and name it with `currencyName`, never by typing the code.
 */
export const CURRENCY: string = releaseFacts.currency;

/** The currency's name in `locale` ("Canadian dollar", "dollar canadien"). */
export function currencyName(locale: string): string {
  try {
    return new Intl.DisplayNames([locale], { type: "currency" }).of(CURRENCY) ?? CURRENCY;
  } catch {
    return CURRENCY;
  }
}
