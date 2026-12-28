/* Saved chart settings: repaired when they are damaged, never trusted as they are. */
import { describe, expect, it, vi } from "vitest";
import { PREFS_KEY, indicatorSpecs, loadPrefs, savePrefs } from "../../../src/live/chart/chart_prefs.js";

describe("chart preferences", () => {
  it("keeps the key and shape earlier versions of the page saved", () => {
    expect(PREFS_KEY).toBe("algoDashboard.chart.v1");
    localStorage.setItem(PREFS_KEY, JSON.stringify({ tf: "5", cprRS1: true, indicators: [{ uid: "u", id: "rsi", params: { period: 9 } }] }));
    const prefs = loadPrefs();
    expect(prefs).toMatchObject({ inst: "NIFTY", tf: "5", cpr: true, cprPD: true, cprRS1: true, vwap: true });
    expect(indicatorSpecs(prefs.indicators)).toMatchObject([{ uid: "u", id: "rsi", params: { period: 9 } }]);
  });

  it.each(["{broken", "null", "7", JSON.stringify({ indicators: "x", inst: "SENSEX", tf: "3" })])(
    "falls back to safe values for %s",
    (stored) => {
      localStorage.setItem(PREFS_KEY, stored);
      expect(loadPrefs()).toMatchObject({ inst: "NIFTY", tf: "1", indicators: [] });
    },
  );

  it("works for this visit when storage is blocked", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
    expect(loadPrefs().tf).toBe("1");
    expect(() => savePrefs({})).not.toThrow();
  });

  it("drops an indicator it does not know and repairs the numbers of one it does", () => {
    const specs = indicatorSpecs([null, { id: "gone" }, { id: "ema", params: { period: "x" } }]);
    expect(specs).toMatchObject([{ uid: "ema", id: "ema", params: { period: 21 } }]);
  });
});
