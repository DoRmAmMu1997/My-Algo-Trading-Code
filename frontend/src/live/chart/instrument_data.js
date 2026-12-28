/* Everything the chart has loaded for ONE instrument: live candles, CPR ladders and
 * years of scrolled-back history.
 *
 * Each instrument gets its own copy, because the two share nothing: not a price scale,
 * not a CPR ladder, not a scroll-back position. Each copy also makes its own requests,
 * so a reply that lands after the operator switched instrument is always filed under
 * the instrument it was asked for. */
import { dailyLiveBars, historyCut, mergeBars, mergeColumn } from "./bar_merging.js";
import { TIMEFRAMES } from "./chart_prefs.js";

/* Before any page has loaded, "not found" means the server is still reading its file,
 * which takes about 30 seconds for five years. Bounded by TIME, not by a retry count: a
 * count would be spent in the first second. */
const GIVE_UP_MS = 5 * 60 * 1000;

/* Scrolled-back candles of one timeframe: none yet, starting from the newest page. */
const emptyHistory = () => ({ bars: [], columns: {}, nextPage: 0, exhausted: false });

/* The store for one instrument. `getJson` fetches an address and answers null when there is
 * nothing there; the tests pass a pretend one. */
export function createInstrumentData(instrument, getJson) {
  const history = Object.fromEntries(TIMEFRAMES.map((timeframe) => [timeframe, emptyHistory()]));
  let firstRefusalAt = null;
  let laddersInFlight = false;

  const self = {
    /* The last /api/chart answer, holding BOTH minute timeframes, so switching between
     * them redraws from memory instead of making a request that could fail. */
    payload: null,
    seriesVersion: null,
    ladders: null,

    async loadPayload(version) {
      const payload = await getJson(`/api/chart?inst=${encodeURIComponent(instrument)}`);
      if (!payload) return false;
      self.payload = payload;
      self.seriesVersion = version;
      return true;
    },

    /* The CPR ladders never change while the runner runs, so once is enough. True when
     * they have just arrived. */
    async loadLadders() {
      if (self.ladders || laddersInFlight) return false;
      laddersInFlight = true;
      try {
        self.ladders = await getJson(historyUrl("cpr", 0));
        return self.ladders !== null;
      } catch {
        return false;  /* Today's band still draws; the next redraw asks again. */
      } finally {
        laddersInFlight = false;
      }
    },

    canLoadOlder: (timeframe) => !history[timeframe].exhausted,
    hasHistory: (timeframe) => history[timeframe].bars.length > 0,

    /* Fetch the next older page. Page 0 is the NEWEST slice. True when bars arrived. */
    async loadOlderPage(timeframe) {
      const store = history[timeframe];
      const doc = await getJson(historyUrl(timeframe, store.nextPage));
      if (!doc) {
        firstRefusalAt ??= Date.now();
        /* After a first page, "not found" is the start of history. */
        if (store.bars.length || Date.now() - firstRefusalAt > GIVE_UP_MS) store.exhausted = true;
        return false;
      }
      const bars = doc.bars || [];
      if (!bars.length) {
        store.exhausted = true;
        return false;
      }
      for (const name of ["stoch_k", "stoch_d"]) {
        /* A page without the column still adds its LENGTH, so columns and bars stay
         * lined up. */
        const incoming = doc[name] || new Array(bars.length).fill(null);
        store.columns[name] = incoming.concat(store.columns[name] || []);
      }
      store.bars = bars.concat(store.bars);
      store.nextPage += 1;
      if (doc.pages && store.nextPage >= doc.pages) store.exhausted = true;
      return true;
    },

    /* What to draw for a timeframe: history and live joined, columns to match. `forming`
     * is the minute still being built; only the daily candle needs it here. */
    merged(timeframe, forming = null) {
      const daily = timeframe === "D";
      const blocks = self.payload.timeframes;
      const block = daily ? {} : (blocks[timeframe] || blocks["1"]);
      const live = daily ? self.today(forming) : (block.bars || []);
      const store = history[timeframe];
      const cut = historyCut(store.bars, live);
      const column = (name) => mergeColumn(store.columns[name], store.bars.length, block[name], cut);
      return {
        minutes: block.minutes || 1,
        bars: mergeBars(store.bars, live, cut),
        vwap: column("vwap"), stochK: column("stoch_k"), stochD: column("stoch_d"),
      };
    },

    /* Today as one daily candle, up to and including the forming minute. */
    today(forming) {
      const minutes = (self.payload.timeframes["1"] || {}).bars || [];
      const last = minutes[minutes.length - 1];
      const withForming = forming && (!last || forming.time > last.time) ? [...minutes, forming] : minutes;
      return dailyLiveBars(withForming, history.D.bars);
    },
  };

  /* The address of one history page. `series` is a timeframe, or "cpr" for the ladders. */
  function historyUrl(series, page) {
    return `/api/history?inst=${encodeURIComponent(instrument)}&tf=${encodeURIComponent(series)}&page=${page}`;
  }

  return self;
}
