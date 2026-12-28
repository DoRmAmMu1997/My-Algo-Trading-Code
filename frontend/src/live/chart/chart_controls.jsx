/* The row of controls above the chart: instrument, timeframe, what to draw, and the two
 * menus. */
import { useState } from "react";
import { ChartMenu, useMenuDismissal } from "./chart_menu.jsx";
import { INSTRUMENTS, indicatorSpecs } from "./chart_prefs.js";
import { DrawingMenu } from "./drawing_menu.jsx";
import { IndicatorMenu } from "./indicator_menu.jsx";
import { Switch } from "./switch.jsx";

const TIMEFRAME_OPTIONS = [
  { value: "1", label: "1m" }, { value: "5", label: "5m" },
  { value: "D", label: "D", title: "Daily bars, with a MONTHLY CPR" },
];

/* An instrument the runner is not publishing is dimmed rather than hidden, and says
 * which setting turns it on. `offered` is null until the first answer arrives. */
function instrumentOption(name, offered) {
  if (offered && !offered.includes(name)) {
    return {
      value: name, label: name, disabled: true,
      title: `Not being published. Set DASHBOARD_BANKNIFTY_ENABLED=true in dependencies/.env and restart to chart ${name}.`,
    };
  }
  const title = name === "BANKNIFTY"
    ? "Chart only. Published for the chart on its own cadence; no strategy trades off it" : undefined;
  return { value: name, label: name, title };
}

/* `prefs` is what is chosen now, and `onPrefs({name: value})` reports a change. The parent
 * owns both, so the chart and these controls can never disagree. */
export function ChartControls({ prefs, onPrefs, offered, vwapNote, drawings, onDrawings, drawMode, onDrawMode, zoneStart }) {
  const [indicatorsOpen, setIndicatorsOpen] = useState(false);
  const [drawingOpen, setDrawingOpen] = useState(false);

  /* Closing the menu also puts the drawing tool down. Otherwise the next click on the chart
   * would place a level with nothing on screen explaining why. */
  function closeDrawing() {
    setDrawingOpen(false);
    onDrawMode("off");
  }

  useMenuDismissal({
    onOutsideClick(target) {
      setIndicatorsOpen(false);
      /* Stays open while a tool is armed: closing on the click that places a level would
       * mean reopening the menu for every level. */
      if (drawMode === "off" && !target.closest("#chart")) setDrawingOpen(false);
    },
    onEscape() {
      setIndicatorsOpen(false);
      /* Puts the tool down first, and closes the panel only once none is armed. */
      if (drawMode !== "off") onDrawMode("off");
      else setDrawingOpen(false);
    },
  });

  const box = (name, disabled = false) => (
    <input type="checkbox" checked={Boolean(prefs[name])} disabled={disabled}
      onChange={(event) => onPrefs({ [name]: event.target.checked })} />
  );

  return (
    <div className="chart-controls">
      <Switch label="Chart instrument" value={prefs.inst} onChange={(inst) => onPrefs({ inst })}
        options={INSTRUMENTS.map((name) => instrumentOption(name, offered))} />
      <Switch label="Chart timeframe" value={prefs.tf} onChange={(tf) => onPrefs({ tf })} options={TIMEFRAME_OPTIONS} />
      <label title="Pivot, BC and TC from the prior session 09:15-15:15">
        {box("cpr")} CPR <span className="flag warn">CHART-ONLY</span>
      </label>
      <label title="Prior session high and low, the traded extremes">{box("cprPD")} PDH/PDL</label>
      <label>{box("cprRS1")} R1/R2 · S1/S2</label>
      <label>{box("cprRS3")} R3/R4 · S3/S4</label>
      <label className={prefs.tf === "D" ? "disabled" : ""} title={vwapNote}>{box("vwap")} VWAP*</label>
      <label>{box("stoch")} Stochastic</label>

      <ChartMenu id="ind" label="Indicators" count={indicatorSpecs(prefs.indicators).length} open={indicatorsOpen}
        onToggle={() => setIndicatorsOpen(!indicatorsOpen)}>
        <IndicatorMenu stored={prefs.indicators} onChange={(indicators) => onPrefs({ indicators })} />
      </ChartMenu>
      <ChartMenu id="draw" label="S/R" count={drawings.length} open={drawingOpen} wide
        onToggle={() => (drawingOpen ? closeDrawing() : setDrawingOpen(true))}>
        <DrawingMenu drawings={drawings} onChange={onDrawings} mode={drawMode} onMode={onDrawMode} zoneStart={zoneStart} />
      </ChartMenu>
    </div>
  );
}
