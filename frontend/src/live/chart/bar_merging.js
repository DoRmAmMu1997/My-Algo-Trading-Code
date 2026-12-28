/* Joining scrolled-back history to the live window. Pure: arrays in, arrays out.
 *
 * The chart library DROPS bars silently when times are not strictly ascending, so the
 * seam matters. The live block and the newest history page overlap, and the live copy
 * wins because it is the one that keeps updating. */

const DAY_SECONDS = 86_400;
const SESSION_OPEN_SECONDS = 9 * 3600 + 15 * 60;

/* How many history bars come before the first live one. */
export function historyCut(historyBars, liveBars) {
  if (!liveBars.length) return historyBars.length;
  const firstLive = liveBars[0].time;
  let cut = historyBars.length;
  while (cut > 0 && historyBars[cut - 1].time >= firstLive) cut -= 1;
  return cut;
}

/* History up to the cut, then the live candles. `cut` comes from `historyCut`, so no minute
 * is in the result twice. */
export function mergeBars(historyBars, liveBars, cut) {
  if (!historyBars.length) return liveBars;
  return historyBars.slice(0, cut).concat(liveBars);
}

/* One indicator column over the merged bars: the stored part where history carried it
 * (or nulls, so the lengths still match), then the live part. */
export function mergeColumn(storedValues, historyLength, liveValues, cut) {
  const stored = storedValues || new Array(historyLength).fill(null);
  return stored.slice(0, cut).concat(liveValues || []);
}

/* Indicator columns arrive as bare numbers beside the bars -- about 9 bytes a point
 * instead of 36 -- and become {time, value} points only here. */
export function pointsFrom(bars, values) {
  const points = [];
  for (let index = 0; index < bars.length; index += 1) {
    const value = values ? values[index] : null;
    if (value !== null && value !== undefined) points.push({ time: bars[index].time, value });
  }
  return points;
}

/* Today, as ONE daily candle, folded out of the live minute bars.
 *
 * The runner's store holds minutes, so the Daily chart would otherwise stop at
 * yesterday. The candle is stamped 09:15, exactly as the server stamps its own daily
 * bars, so today lands on the same grid. */
export function dailyLiveBars(minuteBars, storedDailyBars) {
  if (!minuteBars.length) return [];
  const lastDay = Math.floor(minuteBars[minuteBars.length - 1].time / DAY_SECONDS);
  const session = minuteBars.filter((bar) => Math.floor(bar.time / DAY_SECONDS) === lastDay);
  const sessionOpen = lastDay * DAY_SECONDS + SESSION_OPEN_SECONDS;

  if (session[0].time > sessionOpen) {
    /* The runner was started mid-session, so these bars describe PART of the day. A
     * complete candle from history wins over that; with none, a partial candle still
     * beats today missing altogether. */
    const newest = storedDailyBars[storedDailyBars.length - 1];
    if (newest && newest.time === sessionOpen) return [];
  }

  let { high, low } = session[0];
  for (const bar of session) {
    if (bar.high > high) high = bar.high;
    if (bar.low < low) low = bar.low;
  }
  return [{ time: sessionOpen, open: session[0].open, high, low, close: session[session.length - 1].close }];
}
