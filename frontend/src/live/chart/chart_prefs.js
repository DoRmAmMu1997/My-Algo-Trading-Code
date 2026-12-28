/* What the operator chose to see on the chart, remembered per browser.
 *
 * The key is VERSIONED so a future rename falls back to defaults instead of silently
 * hiding a line. Hand-drawn levels deliberately live elsewhere (`drawings.js`). */
import { isPlainObject, readStoredJson, writeStoredJson } from "../../shared/browser_storage.js";
import { byId, normalizeParams } from "./chart_indicators.js";

export const PREFS_KEY = "algoDashboard.chart.v1";

/* The instruments the chart can show, primary first. Mirrors the server's frozen
 * `CHART_INSTRUMENTS`. */
export const INSTRUMENTS = ["NIFTY", "BANKNIFTY"];
export const TIMEFRAMES = ["1", "5", "D"];

const DEFAULTS = {
  indicators: [],
  inst: "NIFTY",
  tf: "1",
  cpr: true, cprPD: true, cprRS1: false, cprRS3: false,
  vwap: true, stoch: true,
};

/* Stored values are repaired rather than trusted: they come back from storage, where
 * an older version of the page could have left anything. */
export function loadPrefs() {
  const stored = readStoredJson(PREFS_KEY);
  const merged = { ...DEFAULTS, ...(isPlainObject(stored) ? stored : {}) };
  if (!Array.isArray(merged.indicators)) merged.indicators = [];
  if (!INSTRUMENTS.includes(merged.inst)) merged.inst = DEFAULTS.inst;
  if (!TIMEFRAMES.includes(merged.tf)) merged.tf = DEFAULTS.tf;
  return merged;
}

/* Remember the choices for the next visit. */
export function savePrefs(prefs) {
  writeStoredJson(PREFS_KEY, prefs);
}

/* The saved indicator list, ready to draw: unknown ones dropped, numbers repaired.
 * `entry` is the registry item that knows how to compute it. */
export function indicatorSpecs(stored) {
  return (Array.isArray(stored) ? stored : [])
    .map((item) => {
      const entry = item && byId(item.id);
      if (!entry) return null;
      return {
        uid: String(item.uid || item.id),
        id: entry.id,
        entry,
        params: normalizeParams(entry, item.params),
      };
    })
    .filter(Boolean);
}

/* The list with one more indicator, using whatever was typed for its settings. The id is
 * unique per instance, so two EMAs of different lengths are two rows. */
export function addIndicator(specs, entry, typed) {
  const uid = `${entry.id}-${Date.now()}-${specs.length}`;
  return [...specs, { uid, id: entry.id, params: normalizeParams(entry, typed) }];
}
