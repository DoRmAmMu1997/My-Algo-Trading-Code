/* The dashboard's per-strategy LIVE/PAPER toggle, as seen by the runner (ADR-0021).
 *
 * The ONLY file of the live page that sends anything to the runner. It is kept apart on
 * purpose: everything else on the page only reads, a test keeps it that way, and this
 * file is small enough to review in a minute. */
const PATH = "/api/live-mode";

/* The token this runner hands out, or "" when the toggle is switched off or the runner
 * cannot be reached. No token means no buttons, which is the safe default. */
export async function fetchToggleToken() {
  try {
    const response = await fetch(PATH, { cache: "no-store" });
    const status = response.ok ? await response.json() : {};
    return status.enabled === true && typeof status.token === "string" ? status.token : "";
  } catch {
    return "";
  }
}

/* Ask for a switch. Returns "" once the runner has queued it, or the reason it did not.
 * Whether it is then applied, waits for the strategy to be flat, or is refused shows up
 * in the strategy table on a later poll. */
export async function requestMode({ strategy, target, typed, token }) {
  try {
    const response = await fetch(PATH, {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy, target, confirm: typed, token }),
    });
    if (response.status === 202) return "";
    return `Not accepted (${response.status}): ${(await response.text()).trim()}`;
  } catch {
    return "Runner not reachable. Nothing was changed.";
  }
}
