/* The Live page: where do I stand right now?
 *
 * Everything on it comes from one document the runner publishes about once a second.
 * The page only reads; the single exception is the opt-in live/paper toggle. */
import { useEffect, useState } from "react";
import { ChartPane } from "./chart/chart_pane.jsx";
import { ClosedTrades } from "./closed_trades.jsx";
import { HeaderBar } from "./header_bar.jsx";
import { fetchToggleToken } from "./live_toggle_api.js";
import { LiveToggleDialog } from "./live_toggle_dialog.jsx";
import { Notices } from "./notices.jsx";
import { OpenTradesTable } from "./open_trades_table.jsx";
import { startPolling } from "./runner_poll.js";
import { StrategyTable } from "./strategy_table.jsx";
import { tabTitle } from "./tab_title.js";

/* The newest document from the runner, asked for about once a second while the page is
 * open, and whether those answers are still arriving. */
function useRunnerState() {
  const [doc, setDoc] = useState(null);
  const [liveness, setLiveness] = useState({ state: "", message: "" });
  useEffect(() => {
    const poller = startPolling({
      onDocument: setDoc,
      onLiveness: (state, message) => setLiveness((now) => (
        now.state === state && now.message === message ? now : { state, message }
      )),
    });
    return () => poller.stop();
  }, []);
  return { doc, liveness };
}

/* The key that lets this page ask for a live/paper switch, or "" while the runner offers
 * none. Without it the page draws no buttons. */
function useToggleToken() {
  const [token, setToken] = useState("");
  useEffect(() => {
    let onScreen = true;
    fetchToggleToken().then((value) => { if (onScreen) setToken(value); });
    return () => { onScreen = false; };
  }, []);
  return token;
}

/* The whole page. Everything below it only shows what it is given. */
export function LivePage() {
  const { doc, liveness } = useRunnerState();
  const token = useToggleToken();
  const [toggleRequest, setToggleRequest] = useState(null);
  const [vwapIsProxy, setVwapIsProxy] = useState(true);
  useEffect(() => { document.title = tabTitle(doc, liveness.state); }, [doc, liveness.state]);
  const { session = {}, open_positions: open = [], strategies = [], closed_trades: closed = [], notices = [] } = doc || {};

  return (
    <>
      <HeaderBar doc={doc} liveness={liveness.state} />
      {liveness.message && (
        <div className={liveness.state === "dead" ? "banner dead" : "banner"} role="status">{liveness.message}</div>
      )}
      <main>
        <ChartPane doc={doc} onVwapIsProxy={setVwapIsProxy} />
        <div className="columns">
          <OpenTradesTable trades={open} phase={session.phase} />
          <StrategyTable rows={strategies} now={doc?.generated_at} onAsk={token ? setToggleRequest : null} />
        </div>
        <Notices notices={notices} />
        <ClosedTrades groups={closed} survivesRestart={session.session_state_enabled !== false} />
      </main>
      <footer>
        <span>For information only. The broker is the authority on what is open.</span>
        <span className="muted">Only this computer can open this page.</span>
        {vwapIsProxy && (
          <span className="muted">* VWAP gives every candle the same weight, because the index feed carries no volume.</span>
        )}
        <span className="muted">Charts by TradingView Lightweight Charts™ (Apache-2.0)</span>
      </footer>
      {toggleRequest && (
        <LiveToggleDialog request={toggleRequest} token={token} onClose={() => setToggleRequest(null)} />
      )}
    </>
  );
}
