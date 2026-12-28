/* Asks the operator to TYPE the strategy's name before a live/paper switch is requested.
 *
 * An in-page dialog rather than the browser's own prompt box: a browser can silently
 * suppress those, and then a click would do nothing with no explanation. */
import { useEffect, useRef, useState } from "react";
import { requestMode } from "./live_toggle_api.js";

/* What the operator is asked, line by line. Going live says plainly that it is real money. */
function question({ strategy, target, cancel }) {
  const lines = cancel
    ? [`Withdraw the pending switch for ${strategy}?`, "", `It stays ${target}.`]
    : [
      `Switch ${strategy} to ${target}?`, "",
      ...(target === "LIVE" ? ["LIVE places REAL broker orders with real money."] : []),
      "It takes effect from the strategy's next entry, once it is flat.",
    ];
  return [...lines, "", "Type the strategy name exactly to confirm:"].join("\n");
}

/* The button repeats the action, so nobody presses "Confirm" on a question half read. */
const actionName = ({ target, cancel }) => (cancel ? "Withdraw" : target === "LIVE" ? "Go live" : "Go paper");

/* `request` is `{strategy, target, cancel}`: which strategy, which mode, and whether this
 * only withdraws an earlier request. `onClose` is called however the dialog ends. */
export function LiveToggleDialog({ request, token, onClose }) {
  const dialog = useRef(null);
  const [typed, setTyped] = useState("");
  const [sending, setSending] = useState(false);
  /* Set once there is an outcome to read; the dialog then only offers OK. */
  const [notice, setNotice] = useState("");

  useEffect(() => dialog.current.showModal(), []);

  /* Send the request, but only when the name was typed exactly. The runner checks it again. */
  async function confirm() {
    if (sending) return;
    if (typed !== request.strategy) {
      setNotice("The name did not match. Nothing was changed.");
      return;
    }
    setSending(true);
    const problem = await requestMode({ ...request, typed, token });
    setSending(false);
    if (problem) setNotice(problem);
    else onClose();
  }

  return (
    <dialog id="live-toggle-dialog" ref={dialog} aria-labelledby="live-toggle-message" onClose={onClose}
      onCancel={(event) => { if (sending) event.preventDefault(); }}>
      <p id="live-toggle-message">{notice || question(request)}</p>
      {notice ? (
        <div className="dialog-buttons"><button type="button" onClick={onClose}>OK</button></div>
      ) : (
        <>
          <input type="text" id="live-toggle-input" autoComplete="off" spellCheck="false" autoFocus
            aria-label="Type the strategy name to confirm" value={typed}
            onChange={(event) => setTyped(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Enter") confirm(); }} />
          <div className="dialog-buttons">
            <button type="button" disabled={sending} onClick={onClose}>Change nothing</button>
            <button type="button" disabled={sending} onClick={confirm}
              className={request.target === "LIVE" && !request.cancel ? "to-live" : ""}>{actionName(request)}</button>
          </div>
        </>
      )}
    </dialog>
  );
}
