import { useEffect, useLayoutEffect, useRef } from "react";
import { Money, isMissing } from "../shared/values.jsx";

/* A feed older than this many seconds gets a warning chip. */
const OLD_FEED_SECONDS = 30;

/* The chart fills the window below this header, and the header WRAPS to two or three
 * rows on a narrow window. So its real height is measured and handed to the CSS, where
 * a fixed number would leave a gap or push the page into a needless scroll.
 *
 * Measured after every render as well as on resize: a ResizeObserver alone has been
 * seen never to fire in some embedded browsers. */
function usePublishedHeight(ref) {
  useLayoutEffect(() => publishHeight(ref.current));
  useEffect(() => {
    const node = ref.current;
    const measure = () => publishHeight(node);
    const watcher = new ResizeObserver(measure);
    watcher.observe(node);
    window.addEventListener("resize", measure);
    return () => {
      watcher.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [ref]);
}

/* Write the header's height where the stylesheet can use it. A height of zero means the
 * page is not laid out yet, so it is ignored. */
function publishHeight(node) {
  const height = `${Math.ceil(node.getBoundingClientRect().height)}px`;
  const { style } = document.documentElement;
  if (height !== "0px" && style.getPropertyValue("--header-h") !== height) style.setProperty("--header-h", height);
}

/* One figure with its name above it. `big` is for the one that matters most. */
function Total({ label, big = false, children }) {
  return (
    <div className={big ? "total big" : "total"}>
      <span className="label">{label}</span><span className="value">{children}</span>
    </div>
  );
}

/* `doc` is the runner's newest document, or null before the first answer. `liveness` is
 * "ok", "stale" or "dead" and colours the dot. */
export function HeaderBar({ doc, liveness }) {
  const ref = useRef(null);
  usePublishedHeight(ref);
  const { session = {}, feed = {}, totals = {}, generated_at: generatedAt } = doc || {};
  const age = feed.fetch_age_seconds;
  const unpriced = totals.unpriced_strategies || 0;

  return (
    <header id="header" ref={ref}>
      <div className="brand">
        <span className={`dot ${liveness}`} />
        <strong>Algo Runner</strong>
        <span className="muted">{session.date || "—"}</span>
        <span className={session.any_live ? "badge live" : "badge"}>{session.any_live ? "LIVE" : "PAPER"}</span>
        <span className="badge subtle">{(session.phase || "—").replace("_", " ")}</span>
      </div>

      <div className="feed">
        <span className="chip">{feed.source || "—"}</span>
        <span className="chip">NIFTY {feed.spot ?? "—"}</span>
        <span className="chip">bar {feed.newest_bar || "—"}</span>
        {!isMissing(age) && age > OLD_FEED_SECONDS && (
          <span className="chip" id="stale-chip">FEED {age.toFixed(0)}s OLD</span>
        )}
      </div>

      <div className="totals">
        <Total label="Realized"><Money value={totals.realized} /></Total>
        <Total label="Open">
          <Money value={totals.open} />
          {/* A figure that leaves strategies out is a partial sum, and says so. */}
          {unpriced > 0 && <> <span className="dash">({unpriced} unpriced)</span></>}
        </Total>
        <Total label="Total" big><Money value={totals.total} /></Total>
        <Total label="Updated"><span className="mono">{generatedAt || "—"}</span></Total>
      </div>
    </header>
  );
}
