/* The page's heartbeat: ask /api/state for the newest numbers, again and again.
 *
 * Two rules, both learned the hard way:
 *
 * 1. `setTimeout` chaining, never `setInterval`. On a slow machine a stacked queue of
 *    in-flight requests is the last thing the trading process needs.
 * 2. Exactly one pending timer and one request in the air. Without that, every return
 *    to the tab started an ADDITIONAL loop, and the "not modified" answers they
 *    collected looked like a runner that had gone quiet. */

const DEFAULT_SECONDS = 1;
const HIDDEN_TAB_SECONDS = 5;
const RETRY_SECONDS = 5;
/* How long the document may go unchanged before the page says so. Measured in TIME, not
 * in polls: a count of "not modified" answers says nothing about how long they took. */
const STALE_AFTER_INTERVALS = 5;
const STALE_FLOOR_SECONDS = 5;

/* `onDocument(doc)` gets each new document. `onLiveness(state, message)` gets "ok",
 * "stale" or "dead", with an empty message when all is well. */
export function startPolling({ onDocument, onLiveness }) {
  let etag = null;
  let pollSeconds = DEFAULT_SECONDS;
  let lastFreshAt = Date.now();
  let timer = null;
  let inFlight = false;
  let stopped = false;

  /* Ask again after `delaySeconds`. The only place that sets a timer. */
  function schedule(delaySeconds) {
    /* Cancelling first is what keeps this to ONE loop. */
    clearTimeout(timer);
    if (!stopped) timer = setTimeout(poll, delaySeconds * 1000);
  }

  /* Turn one answer into a new document, or into a warning that the numbers are not moving. */
  async function read(response) {
    if (response.status === 304) {
      /* Nothing new since this tab's last answer. Once only means we asked inside a
       * gap between two builds; sustained silence means the builder has stopped. */
      const quietFor = (Date.now() - lastFreshAt) / 1000;
      if (quietFor >= Math.max(STALE_FLOOR_SECONDS, pollSeconds * STALE_AFTER_INTERVALS)) {
        onLiveness("stale", "The runner has not published an update recently; "
          + "these numbers are frozen. Trading is unaffected.");
      }
    } else if (response.ok) {
      const doc = await response.json();
      if (stopped) return;
      etag = response.headers.get("ETag");
      lastFreshAt = Date.now();
      if (doc.poll_seconds) pollSeconds = doc.poll_seconds;
      onDocument(doc);
      onLiveness("ok", "");
    } else if (response.status === 503) {
      onLiveness("stale", "The runner is still starting up…");
    } else {
      onLiveness("dead", `Unexpected response from the runner (${response.status}).`);
    }
  }

  /* Ask once, then schedule the next time whatever happened. */
  async function poll() {
    /* A request is already out; it schedules the next one when it lands. */
    if (inFlight || stopped) return;
    inFlight = true;
    let retry = false;
    try {
      const response = await fetch("/api/state", {
        headers: etag ? { "If-None-Match": etag } : {}, cache: "no-store",
      });
      if (!stopped) await read(response);
    } catch {
      /* The runner exited, or the port closed. The last numbers stay on screen: an
       * operator reading a closing session still wants them. */
      retry = true;
      if (!stopped) onLiveness("dead", "Runner not reachable — showing the last data received.");
    }
    inFlight = false;
    let delay = retry ? RETRY_SECONDS : pollSeconds;
    if (document.visibilityState === "hidden") delay = Math.max(delay, HIDDEN_TAB_SECONDS);
    schedule(delay);
  }

  /* Coming back to the tab brings the NEXT poll forward; it never starts a second loop. */
  function onVisibility() {
    if (document.visibilityState === "visible") schedule(0);
  }

  document.addEventListener("visibilitychange", onVisibility);
  schedule(0);

  return {
    stop() {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    },
  };
}
