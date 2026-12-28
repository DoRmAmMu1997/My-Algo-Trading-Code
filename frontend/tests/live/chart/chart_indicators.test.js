/* The browser's indicators against the strategies' own TA-Lib values.
 *
 * The reference file is written and re-checked by
 * tests/dependencies/test_dashboard_indicator_fixture.py. When a case here fails,
 * the fix is to match TA-Lib, never to loosen the tolerance. */
import { describe, expect, it } from "vitest";
import reference from "../../fixtures/talib_indicators.json";
import { INDICATORS, byId, normalizeParams } from "../../../src/live/chart/chart_indicators.js";

const TOLERANCE = 1e-6;
/* Where an indicator's warm-up ends. */
const firstValue = (values) => values.findIndex((value) => value !== null);

describe("every chart indicator matches the strategies' own helper", () => {
  it.each(reference.cases.map((item) => [`${item.id} ${JSON.stringify(item.params)}`, item]))(
    "%s",
    (_name, item) => {
      const entry = byId(item.id);
      const lines = entry.compute(reference.bars, normalizeParams(entry, item.params));
      expect(lines).toHaveLength(item.lines.length);
      lines.forEach((line, which) => {
        const expected = item.lines[which];
        expect(line.values).toHaveLength(expected.length);
        /* The first drawn bar is checked on its own: a seeding mistake shows up
         * there first, and shifts everything after it. */
        expect(firstValue(line.values)).toBe(firstValue(expected));
        const wrong = expected.findIndex((value, index) => (
          value === null
            ? line.values[index] !== null
            : !(Math.abs(line.values[index] - value) <= TOLERANCE)
        ));
        expect(wrong).toBe(-1);
      });
    },
  );

  it("covers every indicator the menu offers", () => {
    const covered = new Set(reference.cases.map((item) => item.id));
    expect(INDICATORS.map((entry) => entry.id).filter((id) => !covered.has(id))).toEqual([]);
  });
});

it("draws nothing, rather than failing, when there are fewer bars than the warm-up", () => {
  for (const [id, params] of [
    ["ema", { period: 50 }], ["adx", { period: 14 }], ["macd", { fast: 12, slow: 26, signal: 9 }],
  ]) {
    for (const line of byId(id).compute(reference.bars.slice(0, 5), params)) {
      expect(line.values).toEqual([null, null, null, null, null]);
    }
  }
});

it("makes whatever was typed safe before it reaches the maths", () => {
  const ema = byId("ema");
  expect(normalizeParams(ema, {}).period).toBe(21);
  expect(normalizeParams(ema, { period: "twenty" }).period).toBe(21);
  expect(normalizeParams(ema, { period: -5 }).period).toBe(2);
  expect(normalizeParams(ema, { period: 9999 }).period).toBe(400);
  /* A period counts bars, so it is a whole number; a multiplier keeps its fraction. */
  expect(normalizeParams(ema, { period: 20.6 }).period).toBe(21);
  expect(normalizeParams(byId("bbands"), { period: 20, stddev: 2.5 }).stddev).toBe(2.5);
});
