/* The S/R menu: draw support and resistance on the chart, and edit what is there. */
import { FinishedInput } from "./chart_menu.jsx";
import { DRAWING_COLORS, MAX_LABEL_LENGTH, editDrawing } from "./drawings.js";
import { Switch } from "../../shared/switch.jsx";

const TOOLS = [{ value: "off", label: "Off" }, { value: "line", label: "Line" }, { value: "zone", label: "Zone" }];

/* What to do next, in one sentence. Placing a zone takes two clicks, and without this the
 * first one would seem to do nothing. */
function hint(mode, zoneStart) {
  if (mode === "off") return "Drag a level to move it, or edit its price below. Click × to remove.";
  if (mode === "line") return "Click the chart to place a level.";
  return zoneStart === null
    ? "Click once for the zone's first edge."
    : `First edge at ${zoneStart.toFixed(2)} — click again for the other.`;
}

/* Hand-drawn support and resistance: choose a tool, and edit or remove what is there.
 * `zoneStart` is the first price of a zone that is half placed. */
export function DrawingMenu({ drawings, onChange, mode, onMode, zoneStart }) {
  /* Change one level, found by its `uid`, and hand the whole new list to the parent. */
  const edit = (uid, change) => onChange(editDrawing(drawings, uid, change));
  return (
    <>
      <Switch label="Draw mode" options={TOOLS} value={mode} onChange={onMode} />
      <p className="menu-note">{hint(mode, zoneStart)}</p>
      <ul className="menu-active">
        {drawings.map((item) => (
          <li key={item.uid}>
            <FinishedInput className="swatch" type="color" aria-label="Colour" value={item.color || DRAWING_COLORS[0]}
              onFinish={(color) => edit(item.uid, { color })} />
            {item.prices.map((price, index) => (
              <FinishedInput key={index} className="price" type="number" step="0.05" aria-label="Price" value={price}
                onFinish={(typed) => edit(item.uid, { price: typed, index })} />
            ))}
            <FinishedInput className="label" type="text" maxLength={MAX_LABEL_LENGTH} placeholder="label"
              aria-label="Label" value={item.label || ""} onFinish={(label) => edit(item.uid, { label })} />
            <button type="button" className="drop" title="Remove" aria-label="Remove level"
              onClick={() => onChange(drawings.filter((other) => other.uid !== item.uid))}>×</button>
          </li>
        ))}
      </ul>
      <p className="menu-note">
        Saved in this browser, per instrument, and shared across 1m/5m/D — a price level is a price level. The runner
        never sees them.
      </p>
    </>
  );
}
