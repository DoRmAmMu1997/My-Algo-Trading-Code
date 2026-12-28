import { useEffect, useLayoutEffect, useRef } from "react";
import { PageLinks } from "../shared/page_links.jsx";
import { Money, isMissing } from "../shared/values.jsx";
import { OpenStrip } from "./open_strip.jsx";

/* A feed older than this many seconds gets a warning chip. */
const OLD_FEED_SECONDS = 30;
const PHASES = { PRE_OPEN: "Before the open", OPEN: "Market open", CLOSED: "Market closed" };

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

/* PAPER, or LIVE with how many strategies that means: one of thirty is not the same as all. */
function ModeBadge({ anyLive, strategies }) {
  if (!anyLive) return <span className="badge">PAPER</span>;
  const live = strategies.filter((row) => row.live_trading).map((row) => row.strategy);
  return (
    <span className="badge live" title={live.join(", ")}>
      LIVE{live.length > 0 && `: ${live.length} of ${strategies.length} strategies`}
    </span>
  );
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
  const { session = {}, feed = {}, totals = {}, strategies = [], generated_at: generatedAt } = doc || {};
  const age = feed.fetch_age_seconds;
  const unpriced = totals.unpriced_strategies || 0;

  return (
    <header id="header" ref={ref} className={session.any_live ? "real-money" : ""}>
      <div className="brand">
        <span className={`dot ${liveness}`} />
        <strong>Algo Runner</strong>
        <PageLinks current="live" />
        <ModeBadge anyLive={session.any_live} strategies={strategies} />
        <span className="muted">{session.date || "—"}</span>
        <span className="muted">{PHASES[session.phase] || session.phase || "—"}</span>
      </div>

      <div className="feed">
        <span className="chip">NIFTY {feed.spot ?? "—"}</span>
        <span className="chip">{feed.source || "—"}</span>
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
        <Total label="Updated">{generatedAt || "—"}</Total>
      </div>

      <OpenStrip trades={doc && (doc.open_positions || [])} />
    </header>
  );
}
