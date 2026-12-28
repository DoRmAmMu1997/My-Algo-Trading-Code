import { useState } from "react";
import { INDICATORS, byId } from "./chart_indicators.js";
import { addIndicator, indicatorSpecs } from "./chart_prefs.js";

/* Add and remove chart-only indicators. `stored` is the saved list; `onChange` gets the
 * new one. */
export function IndicatorMenu({ stored, onChange }) {
  const [chosen, setChosen] = useState(INDICATORS[0].id);
  const [typed, setTyped] = useState({});
  const entry = byId(chosen);
  const specs = indicatorSpecs(stored);
  /* Keep only what has to be remembered. `entry`, which holds the calculation itself, is
   * found again by its id. */
  const save = (list) => onChange(list.map(({ uid, id, params }) => ({ uid, id, params })));

  return (
    <>
      <div className="menu-add">
        <select aria-label="Indicator" value={chosen} onChange={(event) => { setChosen(event.target.value); setTyped({}); }}>
          {INDICATORS.map(({ id, label, kind }) => (
            <option key={id} value={id}>{label}{kind === "pane" && " (own pane)"}</option>
          ))}
        </select>
        <div className="menu-params">
          {entry.params.map((param) => (
            <label key={`${entry.id}/${param.name}`}>{param.label}
              <input type="number" min={param.min} max={param.max} step={param.step || 1}
                value={typed[param.name] ?? param.value}
                onChange={(event) => setTyped({ ...typed, [param.name]: event.target.value })} />
            </label>
          ))}
        </div>
        <button type="button" className="menu-go" onClick={() => save(addIndicator(specs, entry, typed))}>Add</button>
      </div>
      <ul className="menu-active">
        {specs.map((spec) => {
          const [line] = spec.entry.compute([], spec.params);
          return (
            <li key={spec.uid}>
              <span className="swatch" style={{ background: line.color }} />
              <span className="name">{line.title}</span>
              <button type="button" className="drop" title="Remove" aria-label={`Remove ${line.title}`}
                onClick={() => save(specs.filter((other) => other.uid !== spec.uid))}>×</button>
            </li>
          );
        })}
      </ul>
      <p className="menu-note">
        Chart only — computed in this browser from the bars on screen, so they follow you back through history.
        No strategy reads them.
      </p>
    </>
  );
}
