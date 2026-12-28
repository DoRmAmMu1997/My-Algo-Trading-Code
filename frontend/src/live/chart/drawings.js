/* Hand-placed support and resistance: horizontal lines, and shaded zones between two
 * prices.
 *
 * These live in the BROWSER and nowhere else. The server has no address to save them
 * to; that is a safety property of the dashboard (ADR-0016), not an omission.
 *
 * They have their OWN storage key: a hand-placed level is worth more than a view
 * preference, so renaming a checkbox must never throw away an afternoon's levels.
 * They are kept per INSTRUMENT and shared across 1m/5m/D, because a price level is a
 * price level.
 *
 * Every function returns a new list and leaves the one it was given alone. */
import { isPlainObject, readStoredJson, writeStoredJson } from "../../shared/browser_storage.js";

export const DRAWINGS_KEY = "algoDashboard.drawings.v1";

/* Resistance-like red first and support-like green second, so the first two levels an
 * operator places already read correctly. */
export const DRAWING_COLORS = ["#ef5f5f", "#35c46b", "#e8b13a", "#9b7fd4"];

export const MAX_LABEL_LENGTH = 24;

/* Within this many pixels counts as grabbing a level. */
const GRAB_PIXELS = 5;

/* Every saved level, by instrument: `{NIFTY: [...], BANKNIFTY: [...]}`. Empty when nothing
 * is saved or the saved text is damaged. */
export function loadDrawings() {
  const stored = readStoredJson(DRAWINGS_KEY);
  return isPlainObject(stored) ? stored : {};
}

/* Remember the levels in this browser. */
export function saveDrawings(drawings) {
  writeStoredJson(DRAWINGS_KEY, drawings);
}

/* The usable entries of a stored list. One bad entry would otherwise throw while the
 * chart is being drawn. */
export function validDrawings(stored) {
  if (!Array.isArray(stored)) return [];
  return stored.filter((item) => (
    item
    && (item.kind === "line" || item.kind === "zone")
    && Array.isArray(item.prices)
    && item.prices.length === (item.kind === "zone" ? 2 : 1)
    && item.prices.every((price) => Number.isFinite(price))
  ));
}

/* Two decimals, as prices are quoted. Without it a dragged level would read
 * 25012.340000000002. */
export function round2(value) {
  return Math.round(value * 100) / 100;
}

/* A new level at the end of `list`, with an id of its own and the next colour in turn. */
function newDrawing(list, kind, prices) {
  return {
    /* The list length keeps two levels placed in the same millisecond apart. */
    uid: `d-${Date.now()}-${list.length}`,
    kind,
    prices: prices.map(round2),
    color: DRAWING_COLORS[list.length % DRAWING_COLORS.length],
  };
}

/* The list with one more horizontal line at `price`. */
export function placeLine(list, price) {
  return [...list, newDrawing(list, "line", [price])];
}

/* Stored high edge first whichever edge was clicked first, so the list and the fill
 * always agree. */
export function placeZone(list, first, second) {
  return [...list, newDrawing(list, "zone", [Math.max(first, second), Math.min(first, second)])];
}

/* Change one level: `{price, index}`, `{color}` or `{label}`. */
export function editDrawing(list, uid, change) {
  return list.map((item) => {
    if (item.uid !== uid) return item;
    if ("color" in change) return { ...item, color: change.color };
    if ("label" in change) return { ...item, label: change.label.slice(0, MAX_LABEL_LENGTH) };
    const price = Number(change.price);
    if (change.price === "" || !Number.isFinite(price)) return item;
    const prices = item.prices.map((old, index) => (index === change.index ? round2(price) : old));
    return { ...item, prices: item.kind === "zone" ? [Math.max(...prices), Math.min(...prices)] : prices };
  });
}

/* Which level, and which edge of a zone, is under the pointer. `toPixel` turns a price
 * into a height on screen, or null when it is off the visible scale -- null must never
 * be read as 0, or a level scrolled away would grab every click at the top. */
export function nearestEdge(list, y, toPixel) {
  let best = null;
  for (const item of list) {
    item.prices.forEach((price, index) => {
      const pixel = toPixel(price);
      if (pixel === null) return;
      const distance = Math.abs(pixel - y);
      if (distance <= GRAB_PIXELS && (!best || distance < best.distance)) {
        best = { uid: item.uid, index, distance };
      }
    });
  }
  return best;
}

/* The two bar times a zone is drawn between: REAL loaded bars, never invented times.
 * All series share one time scale built from the union of their times, so an invented
 * one would stretch the chart across empty space. */
export function zoneSpan(bars) {
  return bars.length ? [bars[0].time, bars[bars.length - 1].time] : null;
}

/* `#rrggbb` at a given transparency. */
export function shade(hex, alpha) {
  const match = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(String(hex));
  const [r, g, b] = match ? match.slice(1).map((part) => parseInt(part, 16)) : [136, 136, 136];
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
