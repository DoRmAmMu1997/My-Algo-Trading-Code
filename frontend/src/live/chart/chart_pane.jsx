import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { createChartController, hasCandles } from "./chart_controller.js";
import { ChartControls } from "./chart_controls.jsx";
import { loadPrefs, savePrefs } from "./chart_prefs.js";
import { loadDrawings, placeLine, placeZone, saveDrawings, validDrawings } from "./drawings.js";

const NOTHING_DRAWN = { title: "NIFTY, 1 minute", provenance: "", vwapNote: "", vwapIsProxy: true };

/* The chart, its controls and its caption. `onVwapIsProxy` tells the page whether the
 * footnote about VWAP applies. */
export function ChartPane({ doc, onVwapIsProxy }) {
  const [saved, setSaved] = useState(loadPrefs);
  const [allDrawings, setAllDrawings] = useState(loadDrawings);
  const [drawMode, setDrawMode] = useState("off");
  const [zoneStart, setZoneStart] = useState(null);
  const [view, setView] = useState(NOTHING_DRAWN);
  const container = useRef(null);
  const controller = useRef(null);

  /* The runner's own list of instruments. A saved choice that is not on it would leave
   * the operator on a chart that stays empty, so the first offered one is shown. */
  const offered = doc ? Object.keys(doc.chart || {}) : null;
  const inst = offered && offered.length && !offered.includes(saved.inst) ? offered[0] : saved.inst;
  const prefs = useMemo(() => ({ ...saved, inst }), [saved, inst]);
  const drawings = useMemo(() => validDrawings(allDrawings[inst]), [allDrawings, inst]);

  /* Built from the newest settings, not the ones on screen: two changes in the same
   * instant would otherwise undo each other. */
  const changePrefs = (change) => setSaved((current) => ({ ...current, ...change }));
  useEffect(() => savePrefs(saved), [saved]);

  /* Replace the levels of the instrument on screen. The other instrument's stay as they
   * are. */
  function changeDrawings(list, finished = true) {
    const next = { ...allDrawings, [inst]: list };
    setAllDrawings(next);
    /* Not while a level is being dragged: that would write on every mouse move. */
    if (finished) saveDrawings(next);
  }

  /* Pick up or put down a drawing tool. A zone that was only half placed is forgotten. */
  function changeDrawMode(mode) {
    setDrawMode(mode);
    setZoneStart(null);
  }

  /* The chart was clicked at `price` with a tool in hand. A line needs one click, a zone
   * two: the first click is remembered in `zoneStart`. */
  function place(price) {
    if (drawMode === "line") {
      changeDrawings(placeLine(drawings, price));
    } else if (zoneStart === null) {
      setZoneStart(price);
    } else {
      changeDrawings(placeZone(drawings, zoneStart, price));
      setZoneStart(null);
    }
  }

  const settings = { prefs, drawings, drawMode };
  const onPlace = useEffectEvent(place);
  const onDrawings = useEffectEvent(changeDrawings);
  const firstSettings = useEffectEvent(() => settings);
  useEffect(() => {
    const made = createChartController({
      container: container.current,
      settings: firstSettings(),
      onView: (change) => setView((current) => ({ ...current, ...change })),
      onDrawings: (list, finished) => onDrawings(list, finished),
      onPlace: (price) => onPlace(price),
    });
    controller.current = made;
    return () => made.destroy();
  }, []);
  useEffect(() => controller.current.update({ prefs, drawings, drawMode }), [prefs, drawings, drawMode]);
  useEffect(() => { if (doc) controller.current.setDocument(doc); }, [doc]);
  useEffect(() => onVwapIsProxy(view.vwapIsProxy), [onVwapIsProxy, view.vwapIsProxy]);

  return (
    <section className="pane chart-pane">
      <div className="chart-head">
        <h2>{view.title}</h2>
        <ChartControls prefs={prefs} onPrefs={changePrefs} offered={offered} vwapNote={view.vwapNote}
          drawings={drawings} onDrawings={changeDrawings} drawMode={drawMode} onDrawMode={changeDrawMode}
          zoneStart={zoneStart} />
      </div>
      <div id="chart" ref={container} className={drawMode === "off" ? "" : "arming"} />
      {/* Gone BEFORE the chart is made, so the chart measures its final height. */}
      {!hasCandles(doc?.chart?.[inst]) && <p className="empty">Waiting for the first candle…</p>}
      {view.provenance && <p className="provenance digits">{view.provenance}</p>}
    </section>
  );
}
