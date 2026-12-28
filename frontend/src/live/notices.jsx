import { Text } from "../shared/values.jsx";

const SHOWN = 40;

/* EXIT_FAILED -> Exit failed. The runner's codes, written for a person. */
function inWords(code) {
  const text = String(code || "").replaceAll("_", " ").toLowerCase();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/* Things that need attention but are not trades, newest first. */
export function Notices({ notices }) {
  if (notices.length === 0) return null;
  return (
    <section className="pane">
      <h2>Notices</h2>
      <ul id="notices">
        {notices.slice(-SHOWN).reverse().map((notice, index) => (
          <li key={notices.length - index} className={notice.urgent ? "urgent" : ""}>
            <time><Text value={notice.time} /></time>
            <strong><Text value={inWords(notice.action)} /></strong>
            <span><Text value={notice.strategy} />{notice.detail && `: ${notice.detail}`}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
