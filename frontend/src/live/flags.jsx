/* The short warnings the runner attaches to an open trade, such as STALE MARK. */

function flagClass(flag) {
  /* Red for "real money" and for "nobody knows what is held". */
  if (flag === "LIVE") return "flag live";
  if (flag === "INDETERMINATE" || flag.startsWith("EXIT FAILED")) return "flag bad";
  return flag === "STALE MARK" ? "flag warn" : "flag";
}

/* All warnings of one trade, side by side. */
export function Flags({ flags }) {
  return (flags || []).map((flag) => <span key={flag} className={flagClass(flag)}>{flag}</span>);
}
