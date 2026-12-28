import { useState } from "react";

/* A number box that reports a real number, or null while it is empty. What is being typed
 * ("1." on the way to "1.5") stays on screen until the box is left. */
export function NumberInput({ value, onChange, ...rest }) {
  const [draft, setDraft] = useState(null);
  return (
    <input type="number" value={draft ?? value ?? ""} onBlur={() => setDraft(null)}
      onChange={({ target }) => {
        setDraft(target.value);
        onChange(target.value === "" ? null : Number(target.value));
      }} {...rest} />
  );
}

/* A menu. `options` are [value, text] pairs; values may be numbers. */
export function Choice({ value, options, onChange, ...rest }) {
  return (
    <select value={String(value)} {...rest}
      onChange={({ target }) => onChange(options.find(([option]) => String(option) === target.value)[0])}>
      {options.map(([option, text]) => <option key={option} value={option}>{text}</option>)}
    </select>
  );
}

/* A label with its control, side by side. */
export function Field({ label, hint, children }) {
  return (
    <label className="field" title={hint}>
      <span>{label}</span>
      {children}
    </label>
  );
}

/* A titled part of the form. */
export function Section({ title, children }) {
  return <fieldset className="section"><legend>{title}</legend>{children}</fieldset>;
}
