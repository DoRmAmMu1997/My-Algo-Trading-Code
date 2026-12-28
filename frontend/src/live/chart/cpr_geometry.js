/* Which CPR levels to draw, and between which bars. Pure: no chart, no page.
 *
 * A "band" is one period's levels: `{from, to, levels}`, where `from` and `to` are bar
 * times. The minute charts use one band per DAY, the Daily chart one per MONTH, because
 * a daily band on a daily candle is one bar wide and says nothing. */

/* The groups each have their own checkbox. `core` and `pd` are on by default; the R/S
 * ladders are opt-in, because thirteen lines over candles is not a chart, it is a net.
 *
 * The pivot is cyan because VWAP, on the same pane, is amber. */
export const CPR_LEVELS = [
  { key: "pivot",     group: "core", title: "P",   color: "#3fc9d9" },
  { key: "bc",        group: "core", title: "BC",  color: "#8b94a3" },
  { key: "tc",        group: "core", title: "TC",  color: "#8b94a3" },
  { key: "prev_high", group: "pd",   title: "PDH", color: "#a78bda" },
  { key: "prev_low",  group: "pd",   title: "PDL", color: "#a78bda" },
  { key: "r1",        group: "rs1",  title: "R1",  color: "#ef5f5f" },
  { key: "r2",        group: "rs1",  title: "R2",  color: "#ef5f5f" },
  { key: "s1",        group: "rs1",  title: "S1",  color: "#35c46b" },
  { key: "s2",        group: "rs1",  title: "S2",  color: "#35c46b" },
  { key: "r3",        group: "rs3",  title: "R3",  color: "#8a3b3b" },
  { key: "r4",        group: "rs3",  title: "R4",  color: "#8a3b3b" },
  { key: "s3",        group: "rs3",  title: "S3",  color: "#2c6b45" },
  { key: "s4",        group: "rs3",  title: "S4",  color: "#2c6b45" },
];

/* The index of the first bar at or after `time`, or -1. Every CPR point sits on a bar
 * that already exists, which keeps the levels from adding columns to the time scale. */
export function firstBarAtOrAfter(bars, time) {
  let low = 0;
  let high = bars.length - 1;
  let found = -1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (bars[mid].time >= time) {
      found = mid;
      high = mid - 1;
    } else {
      low = mid + 1;
    }
  }
  return found;
}

/* Which session, and which month, a bar belongs to. Bar times are IST wall-clock
 * labelled UTC, so a plain division by a day lands on the session date. */
export function dayKey(time) {
  return Math.floor(time / 86_400);
}

/* A number that is the same for every bar of one month, and one higher for the next. */
export function monthKey(time) {
  const when = new Date(time * 1000);
  return when.getUTCFullYear() * 12 + when.getUTCMonth();
}

/* The stored day ladder, with the sessions its CSV has not caught up with filled in
 * from the runner's own store. The stored band WINS on a date both hold: the CSV's
 * sessions are complete downloads, while the store's oldest one may be partial. */
export function dayLadder(stored, live) {
  if (!live.length) return stored;
  const known = new Set(stored.map((band) => band.date));
  return stored.concat(live.filter((band) => !known.has(band.date))).sort((a, b) => a.from - b.from);
}

/* The bands belonging on the chart right now, clipped to the loaded bars. Handing over
 * five years of bands while a week of candles is loaded would stretch the time scale
 * across five years of empty chart. */
export function cprBandsForView({ bars, timeframe, ladders, liveCpr, liveDays }) {
  if (!bars.length) return [];
  const leftEdge = bars[0].time;
  const rightEdge = bars[bars.length - 1].time;
  /* Whether any part of a band lies between the first and the last loaded candle. */
  const loaded = (band) => band.to >= leftEdge && band.from <= rightEdge;

  /* The monthly ladder already covers the current month, so nothing is cut or added. */
  if (timeframe === "D") return ((ladders && ladders.month) || []).filter(loaded);

  /* Today comes from the LIVE payload, never the stored ladder: the CSV can be days
   * old, and today is the day being traded. */
  const lastDay = dayKey(rightEdge);
  const todayStart = bars[firstBarAtOrAfter(bars, lastDay * 86_400)].time;
  const bands = dayLadder((ladders && ladders.day) || [], liveDays || [])
    .filter((band) => loaded(band) && band.to < todayStart);
  if (liveCpr && liveCpr.available) bands.push({ from: todayStart, to: rightEdge, levels: liveCpr });
  return bands;
}

/* The month band the Daily caption describes, plus the month its numbers came FROM --
 * the month before it, which is the thing worth naming. */
export function newestMonthBand(ladders) {
  const ladder = (ladders && ladders.month) || [];
  if (!ladder.length) return { levels: null };
  const previous = ladder.length > 1 ? ladder[ladder.length - 2].month : "";
  return { levels: ladder[ladder.length - 1].levels, previous };
}

/* Split the bands into RUNS of periods that sit next to each other. Each run is drawn
 * as a series of its own, which simply stops.
 *
 * A stepped line runs flat from one point to the next, so a band with no successor
 * would stretch over every day between them. That once drew 2026-09-16's levels across
 * the 17th, 18th and 21st.
 *
 * A run therefore ends where a whole PERIOD lies between two bands (`keyOf` names the
 * period: the session on minute charts, the month on Daily). Deliberately not "any bar
 * in between": the runner's copy of a day can hold a stray bar the CSV's copy does not,
 * exactly where the two ladders meet.
 *
 * Returns `[{ anchors: [{ index, band }], endIndex }]`; `endIndex` is the last loaded
 * bar the run's final band owns. */
export function cprRuns(bands, bars, keyOf) {
  const runs = [];
  if (!bands.length || !bars.length) return runs;

  /* A band with no loaded candle inside it anchors nothing, and splits nothing. */
  const anchors = [];
  for (const band of bands) {
    const index = firstBarAtOrAfter(bars, band.from);
    if (index === -1 || bars[index].time > band.to) continue;
    anchors.push({ index, band });
  }

  let current = null;
  anchors.forEach((anchor, position) => {
    const next = anchors[position + 1];
    const key = keyOf(bars[anchor.index].time);
    /* Everything up to the next band, or the right edge -- but never past this band's
     * own period. */
    let end = next ? next.index - 1 : bars.length - 1;
    const broken = !next || keyOf(bars[end].time) !== key;
    while (broken && end > anchor.index && keyOf(bars[end].time) !== key) end -= 1;

    if (current) {
      current.anchors.push(anchor);
      current.endIndex = end;
    } else {
      current = { anchors: [anchor], endIndex: end };
      runs.push(current);
    }
    if (broken) current = null;
  });
  return runs;
}

/* One level's points along one run: one at the bar each band opens on, plus one on the
 * run's last bar so the newest level reaches its end.
 *
 * Every point has a VALUE. A point without one cannot break a line in this library
 * (5.2.1 filters it out first), so the days are separated by drawing the line as steps
 * and by giving each run its own series. */
export function cprLinePoints(run, key, bars) {
  const points = [];
  for (const { index, band } of run.anchors) {
    const value = band.levels[key];
    if (value !== null && value !== undefined) points.push({ time: bars[index].time, value });
  }
  if (!points.length) return points;
  const end = bars[run.endIndex];
  const last = points[points.length - 1];
  if (end.time > last.time) points.push({ time: end.time, value: last.value });
  return points;
}

/* The caption under the chart, built from the payload's own numbers, so the operator
 * can see the 15:15 close and how far it sits from the pivot the strategies trade.
 * `monthly` is given on the Daily chart. An empty string means "show no caption". */
export function provenanceText(cpr, monthly) {
  if (monthly) {
    if (!monthly.levels) return "";
    const { prev_high: high, prev_low: low, pivot } = monthly.levels;
    return [
      `Prior month ${monthly.previous || ""}`.trim(), `H ${high} L ${low}`, `pivot ${pivot} (chart)`,
      "sessions truncated at 15:15",
    ].join(" · ");
  }
  if (!cpr || !cpr.available) {
    return cpr && cpr.unavailable_reason ? `CPR unavailable — ${cpr.unavailable_reason}.` : "";
  }
  const parts = [
    `Prior ${cpr.prior_session_date} ${cpr.window}`, `${cpr.bars_used} bars`,
    `H ${cpr.prev_high} L ${cpr.prev_low} C ${cpr.prev_close}`, `pivot ${cpr.pivot} (chart)`,
  ];
  if (cpr.strategies_pivot !== null && cpr.strategies_pivot !== undefined) {
    parts.push(`strategies ${cpr.strategies_pivot} (full session)`);
  }
  if (cpr.partial) parts.push("partial prior session");
  if (cpr.width) parts.push(cpr.width);
  return parts.join(" · ");
}
