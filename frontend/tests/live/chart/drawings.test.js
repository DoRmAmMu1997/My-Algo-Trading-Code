/* Placing, editing and grabbing support and resistance, as plain lists. */
import { describe, expect, it, vi } from "vitest";
import {
  DRAWINGS_KEY, editDrawing, loadDrawings, nearestEdge, placeLine, placeZone, saveDrawings, shade, validDrawings, zoneSpan,
} from "../../../src/live/chart/drawings.js";

const line = { uid: "a", kind: "line", prices: [22600.5], color: "#ef5f5f" };
const zone = { uid: "b", kind: "zone", prices: [22700, 22650] };

describe("reading levels back from the browser", () => {
  it("keeps the good entries of a damaged list and drops the rest", () => {
    const junk = [
      null, "a string", { uid: "c" }, { uid: "d", kind: "circle", prices: [1] }, { uid: "e", kind: "line", prices: [] },
      { uid: "f", kind: "line", prices: ["NaN"] }, { uid: "g", kind: "zone", prices: [22700] }, line, zone,
    ];
    expect(validDrawings(junk).map((item) => item.uid)).toEqual(["a", "b"]);
    expect(validDrawings({ uid: "a" })).toEqual([]);
    expect(validDrawings(undefined)).toEqual([]);
  });

  it("lives under its own key, so renaming a view preference cannot lose levels", () => {
    expect(DRAWINGS_KEY).toBe("algoDashboard.drawings.v1");
    saveDrawings({ NIFTY: [line] });
    expect(loadDrawings()).toEqual({ NIFTY: [line] });
  });

  it("starts empty when the stored text is unreadable or storage is blocked", () => {
    localStorage.setItem(DRAWINGS_KEY, "{half a docu");
    expect(loadDrawings()).toEqual({});
    localStorage.setItem(DRAWINGS_KEY, "[1]");
    expect(loadDrawings()).toEqual({});
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
    expect(loadDrawings()).toEqual({});
    expect(() => saveDrawings({})).not.toThrow();
  });
});

describe("placing and editing", () => {
  it("rounds a price to paise and stores a zone high edge first", () => {
    expect(placeLine([], 22600.126)[0]).toMatchObject({ kind: "line", prices: [22600.13], color: "#ef5f5f" });
    expect(placeZone([line], 100, 200)[1]).toMatchObject({ kind: "zone", prices: [200, 100], color: "#35c46b" });
  });

  it("gives two levels placed in the same millisecond different ids", () => {
    const both = placeLine(placeLine([], 1), 2);
    expect(both[0].uid).not.toBe(both[1].uid);
  });

  it("changes one field of one level and leaves the original list alone", () => {
    const list = [line, zone];
    expect(editDrawing(list, "a", { price: "22610.5", index: 0 })[0].prices).toEqual([22610.5]);
    expect(editDrawing(list, "b", { price: "22800", index: 1 })[1].prices).toEqual([22800, 22700]);
    expect(editDrawing(list, "a", { label: "x".repeat(40) })[0].label).toHaveLength(24);
    expect(editDrawing(list, "a", { color: "#123456" })[0].color).toBe("#123456");
    expect(list).toEqual([line, zone]);
  });

  it("ignores a price that is not a number", () => {
    for (const typed of ["", "abc"]) {
      expect(editDrawing([line], "a", { price: typed, index: 0 })).toEqual([line]);
    }
  });
});

describe("which level the pointer took hold of", () => {
  const at = (pixels) => (price) => (price in pixels ? pixels[price] : null);
  const items = [{ uid: "line", kind: "line", prices: [22600] }, { uid: "zone", kind: "zone", prices: [22900, 22800] }];
  const pixels = { 22600: 300, 22900: 150, 22800: 200 };

  it("finds the line, and the right edge of the zone", () => {
    expect(nearestEdge(items, 300, at(pixels))).toMatchObject({ uid: "line", index: 0 });
    expect(nearestEdge(items, 153, at(pixels))).toMatchObject({ uid: "zone", index: 0 });
    expect(nearestEdge(items, 198, at(pixels))).toMatchObject({ uid: "zone", index: 1 });
    expect(nearestEdge(items, 250, at(pixels))).toBeNull();
  });

  it("prefers the nearer of two levels within reach", () => {
    const crowded = { 22600: 300, 22900: 302, 22800: 500 };
    expect(nearestEdge(items, 301.4, at(crowded)).uid).toBe("zone");
    expect(nearestEdge(items, 300.4, at(crowded)).uid).toBe("line");
  });

  it("cannot grab a level that is off the visible scale", () => {
    expect(nearestEdge(items, 0, at({}))).toBeNull();
  });
});

it("anchors a zone to the first and last loaded candle, never to an invented time", () => {
  expect(zoneSpan([{ time: 5 }, { time: 6 }, { time: 9 }])).toEqual([5, 9]);
  expect(zoneSpan([])).toBeNull();
});

it("turns a colour into a see-through fill, and survives a bad colour", () => {
  expect(shade("#ff8000", 0.18)).toBe("rgba(255, 128, 0, 0.18)");
  expect(shade("red", 0.5)).toBe("rgba(136, 136, 136, 0.5)");
});
