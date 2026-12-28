/* Which CPR levels belong on the chart, where each one starts, and above all where it
 * stops. */
import { describe, expect, it } from "vitest";
import {
  cprBandsForView, cprLinePoints, cprRuns, dayKey, dayLadder, monthKey, newestMonthBand, provenanceText,
} from "../../../src/live/chart/cpr_geometry.js";

const DAY = 86_400;
const OPEN = 9 * 3600 + 15 * 60;
const session = (day, bars = 5) => (
  Array.from({ length: bars }, (_, index) => ({ time: day * DAY + OPEN + 60 * index }))
);
const band = (day, bars = 5) => {
  const times = session(day, bars);
  return { date: String(day), from: times[0].time, to: times[bars - 1].time, levels: { pivot: day * 100 } };
};
const shape = (runs) => runs.map((run) => ({
  anchors: run.anchors.map((anchor) => anchor.index), endIndex: run.endIndex,
}));

describe("a level never runs across a day that has no band", () => {
  const bars = [...session(1), ...session(2), ...session(3)];

  it("keeps neighbouring days in one series, so the step between them is drawn", () => {
    expect(shape(cprRuns([band(1), band(2), band(3)], bars, dayKey)))
      .toEqual([{ anchors: [0, 5, 10], endIndex: 14 }]);
  });

  it("ends a run on its own last bar when the next day has candles but no band", () => {
    expect(shape(cprRuns([band(1), band(3)], bars, dayKey)))
      .toEqual([{ anchors: [0], endIndex: 4 }, { anchors: [10], endIndex: 14 }]);
  });

  it("ignores a band whose days are not loaded, without splitting the run", () => {
    const elsewhere = { date: "99", from: 99 * DAY, to: 99 * DAY + 100, levels: {} };
    expect(shape(cprRuns([band(1), elsewhere, band(2)], bars, dayKey)))
      .toEqual([{ anchors: [0, 5], endIndex: 9 }]);
  });

  it("does not call one missing bar a gap (where stored and live ladders meet)", () => {
    expect(shape(cprRuns([band(1, 4), band(2), band(3)], bars, dayKey)))
      .toEqual([{ anchors: [0, 5, 10], endIndex: 14 }]);
  });

  it("splits the daily chart by month, not by day", () => {
    const daily = [0, 1, 31, 32].map((day) => ({ time: day * DAY + OPEN }));
    const month = (from, to) => ({ from: daily[from].time, to: daily[to].time, levels: {} });
    expect(shape(cprRuns([month(0, 1), month(2, 3)], daily, monthKey)))
      .toEqual([{ anchors: [0, 2], endIndex: 3 }]);
  });
});

it("gives every point of a level a value and a bar that exists", () => {
  /* The chart library drops a point without a value, so a "gap" made that way draws
   * a diagonal between two days instead. */
  const bars = [...session(1), ...session(2)];
  const [run] = cprRuns([band(1), band(2)], bars, dayKey);
  const points = cprLinePoints(run, "pivot", bars);
  expect(points).toEqual([
    { time: bars[0].time, value: 100 }, { time: bars[5].time, value: 200 }, { time: bars[9].time, value: 200 },
  ]);
  expect(cprLinePoints(run, "r1", bars)).toEqual([]);
});

describe("choosing the bands to draw", () => {
  const bars = [...session(1), ...session(2)];
  const live = { available: true, pivot: 777 };

  it("takes today from the live payload, never from the stored ladder", () => {
    const bands = cprBandsForView({ bars, timeframe: "1", ladders: { day: [band(1), band(2)] }, liveCpr: live, liveDays: [] });
    expect(bands.map((item) => item.levels.pivot)).toEqual([100, 777]);
    expect(bands[1]).toMatchObject({ from: bars[5].time, to: bars[9].time });
  });

  it("clips the ladder to the loaded bars, so five years of bands do not stretch the chart", () => {
    const bands = cprBandsForView({ bars, timeframe: "1", ladders: { day: [band(-9), band(1), band(50)] }, liveCpr: null, liveDays: [] });
    expect(bands.map((item) => item.date)).toEqual(["1"]);
  });

  it("keeps the current month on the daily chart", () => {
    const month = { month: "1970-01", from: bars[0].time, to: bars[9].time, levels: { pivot: 5 } };
    expect(cprBandsForView({ bars, timeframe: "D", ladders: { month: [month] }, liveCpr: live, liveDays: [] })).toEqual([month]);
  });

  it("fills days the stored ladder has not caught up with, and prefers the stored copy", () => {
    const newer = { ...band(2), levels: { pivot: 1 } };
    const merged = dayLadder([band(1), band(2)], [newer, band(3)]);
    expect(merged.map((item) => [item.date, item.levels.pivot])).toEqual([["1", 100], ["2", 200], ["3", 300]]);
  });

  it("names the month the newest band was computed FROM", () => {
    const ladder = [{ month: "2026-11", levels: { pivot: 1 } }, { month: "2026-12", levels: { pivot: 2 } }];
    expect(newestMonthBand({ month: ladder })).toEqual({ levels: { pivot: 2 }, previous: "2026-11" });
    expect(newestMonthBand(null)).toEqual({ levels: null });
  });
});

describe("the caption under the chart", () => {
  const cpr = {
    available: true, prior_session_date: "2026-12-24", window: "09:15-15:15", bars_used: 361,
    prev_high: 10, prev_low: 5, prev_close: 8, pivot: 7.67, strategies_pivot: 7.7, partial: true, width: "NARROW",
  };

  it("shows the numbers the levels came from, and the pivot the strategies trade", () => {
    expect(provenanceText(cpr, null)).toBe(
      "Prior 2026-12-24 09:15-15:15 · 361 bars · H 10 L 5 C 8 · pivot 7.67 (chart) · "
      + "strategies 7.7 (full session) · partial prior session · NARROW",
    );
  });

  it("describes the month on the daily chart, and says nothing without one", () => {
    const monthly = { previous: "2026-11", levels: { prev_high: 9, prev_low: 1, pivot: 4 } };
    expect(provenanceText(cpr, monthly)).toBe("Prior month 2026-11 · H 9 L 1 · pivot 4 (chart) · sessions truncated at 15:15");
    expect(provenanceText(cpr, { levels: null })).toBe("");
  });

  it("explains a missing CPR when the runner gave a reason", () => {
    expect(provenanceText({ available: false, unavailable_reason: "no prior session" }, null)).toBe("CPR unavailable — no prior session.");
    expect(provenanceText(null, null)).toBe("");
  });
});
