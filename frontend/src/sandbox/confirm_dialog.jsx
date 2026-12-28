import { useEffect, useRef } from "react";

/* Asks before something is lost. In the page rather than the browser's own box, which a
 * browser can silently suppress. */
export function ConfirmDialog({ question, action, onConfirm, onClose }) {
  const dialog = useRef(null);
  useEffect(() => dialog.current.showModal(), []);
  return (
    <dialog ref={dialog} className="confirm" aria-label={question} onClose={onClose}>
      <p>{question}</p>
      <div className="dialog-buttons">
        <button type="button" onClick={onClose}>Keep things as they are</button>
        <button type="button" className="primary" onClick={() => { onClose(); onConfirm(); }}>{action}</button>
      </div>
    </dialog>
  );
}
