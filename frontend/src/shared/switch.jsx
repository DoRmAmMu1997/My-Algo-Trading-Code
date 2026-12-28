/* A row of buttons of which exactly one is pressed. */
export function Switch({ label, options, value, onChange }) {
  return (
    <div className="tf-switch" role="group" aria-label={label}>
      {options.map((option) => (
        <button key={option.value} type="button" className={option.value === value ? "tf active" : "tf"}
          aria-pressed={option.value === value} disabled={option.disabled} title={option.title}
          onClick={() => onChange(option.value)}>{option.label}</button>
      ))}
    </div>
  );
}
