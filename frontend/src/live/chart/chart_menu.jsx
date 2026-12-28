import { useEffect, useEffectEvent, useRef } from "react";

/* A button that opens a panel under it, over the chart rather than pushing it down. */
export function ChartMenu({ id, label, count, open, onToggle, wide = false, children }) {
  const panelId = `${id}-menu-panel`;
  return (
    <div className="menu" data-menu={id}>
      <button type="button" className="menu-button" aria-expanded={open} aria-controls={panelId} onClick={onToggle}>
        {label}{count > 0 && ` ${count}`}
      </button>
      {open && (
        <div className={wide ? "menu-panel wide" : "menu-panel"} id={panelId} role="group">{children}</div>
      )}
    </div>
  );
}

/* Calls `onOutsideClick(target)` for clicks that are not inside any menu, and `onEscape`.
 *
 * Listens in the CAPTURE phase, which runs before the click's own handler. A "remove"
 * button takes its row off the page, and afterwards the row can no longer be recognised
 * as part of the menu, so the menu would close. */
export function useMenuDismissal({ onOutsideClick, onEscape }) {
  const click = useEffectEvent((event) => {
    if (!event.target.closest(".menu")) onOutsideClick(event.target);
  });
  const key = useEffectEvent((event) => {
    if (event.key === "Escape") onEscape();
  });
  useEffect(() => {
    const onClick = (event) => click(event);
    const onKey = (event) => key(event);
    document.addEventListener("click", onClick, true);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("click", onClick, true);
      document.removeEventListener("keydown", onKey);
    };
  }, []);
}

/* An input that reports its value when the edit is FINISHED (Enter, or leaving it).
 *
 * React's own `onChange` fires on every keystroke, and the "2" on the way to "22600"
 * would move a level to 2 and rescale the whole chart. The browser's own `change` event
 * is the one that waits, so it is used directly. */
export function FinishedInput({ value, onFinish, ...rest }) {
  const input = useRef(null);
  const finish = useEffectEvent((typed) => onFinish(typed));
  useEffect(() => {
    const node = input.current;
    const onChange = () => finish(node.value);
    node.addEventListener("change", onChange);
    return () => node.removeEventListener("change", onChange);
  }, []);
  useEffect(() => { input.current.value = value; }, [value]);
  return <input ref={input} defaultValue={value} {...rest} />;
}
