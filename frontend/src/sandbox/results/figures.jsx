import { Dash, isMissing } from "../../shared/values.jsx";

const whole = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const oneDigit = new Intl.NumberFormat("en-IN", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

/* Rupees without paise. `signed` colours it and puts a plus on a gain. */
export function Rupees({ value, signed = false }) {
  if (isMissing(value)) return <Dash />;
  const text = `${value < 0 ? "−" : signed && value > 0 ? "+" : ""}₹${whole.format(Math.abs(value))}`;
  return signed ? <span className={toneOf(value)}>{text}</span> : text;
}

/* Thousands of rupees, for tables where whole figures would not fit. */
export function Thousands({ value }) {
  if (isMissing(value)) return <Dash />;
  const text = `${value < 0 ? "−" : value > 0 ? "+" : ""}${oneDigit.format(Math.abs(value) / 1000)}`;
  return <span className={toneOf(value)}>{text}</span>;
}

/* Any other number, with Indian digit grouping. `signed` colours it like money. */
export function Figure({ value, digits = 2, suffix = "", signed = false }) {
  if (isMissing(value)) return <Dash />;
  const text = `${value < 0 ? "−" : signed && value > 0 ? "+" : ""}${Math.abs(value).toLocaleString("en-IN", {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  })}${suffix}`;
  return signed ? <span className={toneOf(value)}>{text}</span> : text;
}

/* Green for a gain, red for a loss, neither for zero. */
export function toneOf(value) {
  return value > 0 ? "pos" : value < 0 ? "neg" : "";
}

/* 2026-12-24 -> 24 Dec 2026 */
export function dayText(day) {
  return new Date(`${day}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

/* The background of a cell in a table of results: green or red, stronger for a larger
 * amount. The number is always written out too, so the colour is never the only way to
 * read a cell. `largest` is the largest amount in the table. */
export function tint(value, largest) {
  if (isMissing(value) || !largest) return undefined;
  const strength = Math.round(12 + 43 * (Math.abs(value) / largest));
  return { background: `color-mix(in srgb, var(--${value >= 0 ? "pos" : "neg"}) ${strength}%, transparent)` };
}
