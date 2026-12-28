/* The browser tab's text: useful in the background, and never misleading. */
import { expect, it } from "vitest";
import { tabTitle } from "../../src/live/tab_title.js";

const doc = (total, live = false) => ({ totals: { total }, session: { any_live: live } });

it("shows today's total, and that real money is involved", () => {
  expect(tabTitle(doc(-1234.5), "ok")).toBe("-1,234.50 | Algo Runner");
  expect(tabTitle(doc(0), "ok")).toBe("0.00 | Algo Runner");
  expect(tabTitle(doc(825.25, true), "ok")).toBe("LIVE +825.25 | Algo Runner");
});

it("says when the total leaves open trades out", () => {
  const partial = { ...doc(825.25), totals: { total: 825.25, unpriced_strategies: 1 } };
  expect(tabTitle(partial, "ok")).toBe("+825.25 (1 unpriced) | Algo Runner");
});

it("never shows an unknown total as a number, or an old one as current", () => {
  expect(tabTitle(doc(null), "ok")).toBe("— | Algo Runner");
  expect(tabTitle(doc(825.25), "stale")).toBe("Not updating | Algo Runner");
  expect(tabTitle(doc(825.25), "dead")).toBe("Not updating | Algo Runner");
  expect(tabTitle(null, "")).toBe("Algo Runner — Live");
});
