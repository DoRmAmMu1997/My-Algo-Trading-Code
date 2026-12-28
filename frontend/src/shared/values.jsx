/* How numbers and text are written on every page.
 *
 * One rule matters more than the rest: a value nobody could work out honestly is shown
 * as a dash, never as 0. The server sends null for it, and turning that into a zero
 * would understate an open loss. */

/* True for a value the server could not work out. Zero is a value, so it is not missing. */
export const isMissing = (value) => value === null || value === undefined || value === "";

/* Stands for "not known". Dimmer than a number, so the two are not confused at a glance. */
export function Dash() {
  return <span className="dash">—</span>;
}

/* Text as it is, or a dash. React escapes it, so a name can hold any character. */
export function Text({ value }) {
  return isMissing(value) ? <Dash /> : String(value);
}

/* Rupees with Indian digit grouping (12,34,567.50), a sign on gains, and a colour. */
export function Money({ value }) {
  if (isMissing(value)) return <Dash />;
  const digits = value.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return <span className={value > 0 ? "pos" : value < 0 ? "neg" : ""}>{value > 0 ? `+${digits}` : digits}</span>;
}

/* A traded price. Nothing trades at 0, so 0 means "not known" here. */
export function Price({ value }) {
  return value ? value.toFixed(2) : <Dash />;
}
