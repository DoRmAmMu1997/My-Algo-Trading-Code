/* Joining stored history to the live candles: no gap, no candle twice, columns still lined
 * up. */
import { describe, expect, it } from "vitest";
import { dailyLiveBars, historyCut, mergeBars, mergeColumn, pointsFrom } from "../../../src/live/chart/bar_merging.js";

const bar = (time, close = time) => ({ time, open: close, high: close + 1, low: close - 1, close });
const DAY = 86_400;
const OPEN = 9 * 3600 + 15 * 60;

describe("joining scrolled-back history to the live window", () => {
  const history = [bar(1), bar(2), bar(3), bar(4)];

  it("lets the live copy win where the two overlap, and stays strictly ascending", () => {
    const live = [bar(3, 99), bar(4, 98), bar(5)];
    const cut = historyCut(history, live);
    expect(cut).toBe(2);
    expect(mergeBars(history, live, cut).map((item) => item.close)).toEqual([1, 2, 99, 98, 5]);
  });

  it("uses all of the history when there are no live bars", () => {
    expect(historyCut(history, [])).toBe(4);
    expect(mergeBars([], [bar(5)], 0)).toEqual([bar(5)]);
  });

  it("keeps an indicator column the same length as its bars, filling with nulls", () => {
    expect(mergeColumn(undefined, 4, [7], 2)).toEqual([null, null, 7]);
    expect(mergeColumn([1, 2, 3, 4], 4, undefined, 2)).toEqual([1, 2]);
  });

  it("skips empty values when turning a column into chart points", () => {
    expect(pointsFrom([bar(1), bar(2), bar(3)], [null, 0, undefined])).toEqual([{ time: 2, value: 0 }]);
  });
});

describe("today as one daily candle", () => {
  const minute = (day, index, high, low) => ({ time: day * DAY + OPEN + 60 * index, open: 10, high, low, close: 11 + index });

  it("folds only the latest session, stamped at the open", () => {
    const bars = [minute(1, 0, 99, 1), minute(2, 0, 12, 9), minute(2, 1, 15, 8)];
    expect(dailyLiveBars(bars, [])).toEqual([{ time: 2 * DAY + OPEN, open: 10, high: 15, low: 8, close: 12 }]);
  });

  it("does not replace history's complete candle with a half-day one", () => {
    const late = [minute(2, 30, 12, 9)];
    const stored = [{ time: 2 * DAY + OPEN }];
    expect(dailyLiveBars(late, stored)).toEqual([]);
    expect(dailyLiveBars(late, [])).toHaveLength(1);
    expect(dailyLiveBars([], stored)).toEqual([]);
  });
});
