/* The way from one page to the other. They are served by two programs on this computer:
 * the runner (Live) and `python algo.py sandbox` (Sandbox), each on its usual port. */
const PAGES = [
  { id: "live", label: "Live", port: 8787, hint: "Works while the runner is running with DASHBOARD_ENABLED=true" },
  { id: "sandbox", label: "Sandbox", port: 8788, hint: "Start it with: python algo.py sandbox" },
];

/* The current page is plain text; the other one is a link. */
export function PageLinks({ current }) {
  return (
    <nav className="page-links" aria-label="Pages">
      {PAGES.map(({ id, label, port, hint }) => (id === current
        ? <span key={id} aria-current="page">{label}</span>
        : <a key={id} href={`http://${window.location.hostname}:${port}/`} title={hint}>{label}</a>))}
    </nav>
  );
}
