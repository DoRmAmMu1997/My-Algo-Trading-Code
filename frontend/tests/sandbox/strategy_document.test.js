/* Changing a strategy document: nothing but the asked part changes, and it stays
 * consistent. */
import { describe, expect, it } from "vitest";
import answers from "../fixtures/sandbox_answers.json";
import {
  isUsable, mirrored, newRule, newSide, operandChoice, operandFor, sameStrategy, setAt, withHold, withInstrument,
  withOperator, withTrade, INDEX_TRADE, OPTION_TRADE,
} from "../../src/sandbox/strategy_document.js";

const { catalogue } = answers;
const [example] = catalogue.examples;

it("changes one value deep inside and leaves the original alone", () => {
  const before = JSON.stringify(example);
  const changed = setAt(example, ["long", "entry", "conditions", 0, "left", "params", "period"], 12);
  expect(changed.long.entry.conditions[0].left.params.period).toBe(12);
  expect(changed.long.exit).toBe(example.long.exit);
  expect(JSON.stringify(example)).toBe(before);
});

it("turns every menu choice into a complete operand and back", () => {
  for (const { id, params, lines } of catalogue.indicators) {
    const operand = operandFor(id, catalogue);
    expect(operandChoice(operand)).toBe(id);
    expect(Object.keys(operand.params)).toEqual(params.map((param) => param.name));
    expect(operand.line).toBe(lines[0].key);
  }
  expect(operandChoice(operandFor("price:high", catalogue))).toBe("price:high");
  expect(operandFor("number", catalogue)).toEqual({ kind: "number", value: 50 });
});

describe("keeping the parts of a strategy consistent", () => {
  it("drops the right side for 'is rising' and gives it back afterwards", () => {
    const rising = withOperator(newRule(catalogue), "rising", catalogue);
    expect(rising.right).toBeNull();
    expect(withOperator(rising, "above", catalogue).right).toEqual({ kind: "number", value: 50 });
  });

  it("removes a premium stop when the trade becomes an index trade", () => {
    const optioned = { ...example, trade: OPTION_TRADE, stop: { unit: "premium_percent", value: 30 }, target: { unit: "points", value: 9 } };
    expect(withTrade(optioned, INDEX_TRADE)).toMatchObject({ stop: null, target: { unit: "points" }, trade: { kind: "index" } });
  });

  it("switches BANKNIFTY to index points and its own lot size", () => {
    const bank = withInstrument({ ...example, trade: OPTION_TRADE }, "BANKNIFTY", catalogue);
    expect(bank).toMatchObject({ instrument: "BANKNIFTY", trade: { kind: "index" }, size: { lot_size: 30 } });
    expect(withInstrument(bank, "NIFTY", catalogue).size.lot_size).toBe(65);
  });

  it("fills in usable hours for each way of holding", () => {
    expect(withHold(example, "intraday").hours).toMatchObject({ hold: "intraday", last_entry: "15:00", square_off: "15:15" });
    expect(withHold(example, "overnight").hours).toMatchObject({ hold: "overnight", last_entry: "15:30" });
  });

  it("starts the short side as the mirror of the long one", () => {
    const short = mirrored(example.long);
    expect(short.entry.conditions[0].op).toBe("crosses_below");
    expect(short.exit.conditions[0].op).toBe("crosses_above");
    expect(mirrored(short)).toEqual(example.long);
    expect(newSide(catalogue).entry.conditions).toHaveLength(1);
  });
});

it("compares strategies by content, not by the order of their fields", () => {
  const { name, ...rest } = example;
  expect(sameStrategy(example, { ...rest, name })).toBe(true);
  expect(sameStrategy(example, { ...example, name: "Other" })).toBe(false);
});

describe("a draft kept from an earlier visit", () => {
  it("accepts every starter strategy, and a number that is still being typed", () => {
    for (const document of catalogue.examples) expect(isUsable(document, catalogue)).toBe(true);
    expect(isUsable(setAt(example, ["size", "lots"], null), catalogue)).toBe(true);
  });

  it.each([
    ["nothing", null], ["a list", []], ["another version", { ...example, version: 0 }], ["no name", { ...example, name: 3 }],
    ["an unknown index", { ...example, instrument: "SENSEX" }], ["a missing part", { ...example, hours: null }],
    ["an indicator that is gone", setAt(example, ["long", "entry", "conditions", 0, "left", "id"], "gone")],
    ["a line that is gone", setAt(example, ["long", "entry", "conditions", 0, "left", "line"], "gone")],
    ["a broken stop", { ...example, stop: 5 }],
  ])("refuses %s", (_name, document) => {
    expect(isUsable(document, catalogue)).toBe(false);
  });
});
