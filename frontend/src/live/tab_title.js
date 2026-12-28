/* The browser tab's text: today's total, so it can be read while another window is in
 * front. When the numbers have stopped moving it says that instead, because a frozen
 * total in a tab looks exactly like a current one. */
import { isMissing, moneyText } from "../shared/values.jsx";

const NAME = "Algo Runner";

/* `liveness` is "ok", "stale" or "dead", as in the header. */
export function tabTitle(doc, liveness) {
  if (liveness === "stale" || liveness === "dead") return `Not updating | ${NAME}`;
  if (!doc) return `${NAME} — Live`;
  const { total, unpriced_strategies: unpriced } = doc.totals || {};
  /* Without a price for every open trade the total is a partial sum. The header says so,
   * and in a tab it matters more, because nothing else is there to say it. */
  const missing = unpriced ? ` (${unpriced} unpriced)` : "";
  const mode = (doc.session || {}).any_live ? "LIVE " : "";
  return `${mode}${isMissing(total) ? "—" : moneyText(total)}${missing} | ${NAME}`;
}
