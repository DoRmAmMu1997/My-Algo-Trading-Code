/* Changing a strategy document. Pure: every function returns a new document.
 *
 * The document is exactly what the server reads (`strategy_sandbox/strategy_spec.py`), so
 * nothing is translated on the way. The server checks every value; this file only keeps
 * the parts of the document consistent with each other while the user edits. */

/* Each comparison, as it reads in a sentence. The last two look at one value alone. */
export const OPERATORS = [
  { id: "crosses_above", text: "crosses above" }, { id: "crosses_below", text: "crosses below" },
  { id: "above", text: "is above" }, { id: "below", text: "is below" },
  { id: "rising", text: "is rising", alone: true }, { id: "falling", text: "is falling", alone: true },
];
const OPPOSITE = {
  crosses_above: "crosses_below", crosses_below: "crosses_above", above: "below", below: "above",
  rising: "falling", falling: "rising",
};
/* Whether a comparison looks at one value alone, like "is rising". */
export const isAlone = (op) => OPERATORS.find((item) => item.id === op)?.alone === true;

export const PRICES = [["open", "Open"], ["high", "High"], ["low", "Low"], ["close", "Close"]];
const DISTANCES = ["stop", "target", "trail"];
const HOURS = {
  intraday: { hold: "intraday", first_entry: "09:20", last_entry: "15:00", square_off: "15:15" },
  overnight: { hold: "overnight", first_entry: "09:15", last_entry: "15:30", square_off: "15:15" },
};

/* A copy with the value at `path` replaced, e.g. ["long", "entry", "match"]. */
export function setAt(value, [key, ...rest], change) {
  const copy = Array.isArray(value) ? [...value] : { ...value };
  copy[key] = rest.length ? setAt(value[key], rest, change) : change;
  return copy;
}

/* What the user picks in a rule is one text: "price:close", "number" or "ema". */
export function operandChoice(operand) {
  if (operand.kind === "number") return "number";
  return operand.kind === "price" ? `price:${operand.field}` : operand.id;
}

/* A fresh side of a rule for that choice, with the indicator's usual settings. */
export function operandFor(choice, catalogue) {
  if (choice === "number") return { kind: "number", value: 50 };
  if (choice.startsWith("price:")) return { kind: "price", field: choice.slice(6), ago: 0 };
  const indicator = catalogue.indicators.find((item) => item.id === choice);
  return {
    kind: "indicator", id: indicator.id, line: indicator.lines[0].key, ago: 0,
    params: Object.fromEntries(indicator.params.map((param) => [param.name, param.default])),
  };
}

/* The rule a new line starts with: close crosses above EMA. A complete rule, so the
 * strategy stays valid. */
export function newRule(catalogue) {
  return { left: operandFor("price:close", catalogue), op: "crosses_above", right: operandFor("ema", catalogue) };
}

/* Change the comparison, dropping or restoring the right-hand side to match. */
export function withOperator(rule, op, catalogue) {
  return { ...rule, op, right: isAlone(op) ? null : rule.right ?? operandFor("number", catalogue) };
}

/* The rules a side starts with when there is nothing to copy. */
export function newSide(catalogue) {
  return { entry: { match: "all", conditions: [newRule(catalogue)] }, exit: { match: "any", conditions: [] } };
}

/* The same rules pointing the other way: a starting point for the short side. */
export function mirrored(side) {
  const flip = (block) => ({ ...block, conditions: block.conditions.map((rule) => ({ ...rule, op: OPPOSITE[rule.op] })) });
  return { entry: flip(side.entry), exit: flip(side.exit) };
}

/* An index trade has no premium, so a stop measured on the premium cannot stay. */
export function withTrade(document, trade) {
  const next = { ...document, trade };
  if (trade.kind === "index") {
    for (const name of DISTANCES) if (next[name]?.unit === "premium_percent") next[name] = null;
  }
  return next;
}

export const INDEX_TRADE = { kind: "index" };
export const OPTION_TRADE = { kind: "option", action: "BUY", pick: "strike", steps: 0, premium: 100, expiry_day: "next" };

/* Change the index, and with it the lot size. An index without option history goes back to
 * index points. */
export function withInstrument(document, id, catalogue) {
  const instrument = catalogue.instruments.find((item) => item.id === id);
  const next = { ...document, instrument: id, size: { ...document.size, lot_size: instrument.lot_size } };
  return instrument.options ? next : withTrade(next, INDEX_TRADE);
}

/* The two ways of holding need different hours, so the usual ones are filled in. */
export function withHold(document, hold) {
  return { ...document, hours: HOURS[hold] };
}

/* The same value with the keys of every object in alphabetical order. */
function sorted(value) {
  if (Array.isArray(value)) return value.map(sorted);
  if (value === null || typeof value !== "object") return value;
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sorted(value[key])]));
}

/* Whether two documents say the same. The order of their fields does not count: a saved
 * file may hold them in another one. */
export function sameStrategy(first, second) {
  return JSON.stringify(sorted(first)) === JSON.stringify(sorted(second));
}

/* Whether a document kept by an earlier visit can still be shown. The sandbox may have
 * been updated since, and one unknown indicator would break the whole page. */
export function isUsable(document, catalogue) {
  try {
    const known = (operand) => {
      if (operand.kind !== "indicator") return operand.kind === "number" || typeof operand.field === "string";
      const indicator = catalogue.indicators.find((item) => item.id === operand.id);
      return indicator.lines.some((line) => line.key === operand.line)
        && indicator.params.every((param) => param.name in operand.params);
    };
    const sides = [document.long, document.short].filter(Boolean);
    return document.version === catalogue.version
      && typeof document.name === "string"
      && catalogue.instruments.some((item) => item.id === document.instrument)
      && [document.trade, document.hours, document.size, document.costs].every((part) => typeof part === "object" && part !== null)
      && DISTANCES.every((name) => document[name] === null || typeof document[name].unit === "string")
      && sides.every((side) => [side.entry, side.exit].every((block) => block.conditions.every((rule) => (
        known(rule.left) && (rule.right === null || known(rule.right))
      ))));
  } catch {
    return false;
  }
}
