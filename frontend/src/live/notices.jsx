import { Text } from "../shared/values.jsx";

const SHOWN = 40;

/* Things that need attention but are not trades, newest first. */
export function Notices({ notices }) {
  if (notices.length === 0) return null;
  return (
    <section className="pane">
      <h2>Notices</h2>
      <ul id="notices">
        {notices.slice(-SHOWN).reverse().map((notice, index) => (
          <li key={notices.length - index} className={notice.urgent ? "urgent" : ""}>
            <span className="mono"><Text value={notice.time} /></span>{" "}
            <Text value={notice.strategy} /> — <strong><Text value={notice.action} /></strong>{" "}
            {notice.detail}
          </li>
        ))}
      </ul>
    </section>
  );
}
