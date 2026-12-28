/* The Sandbox page: build a strategy on the left, see how it would have done on the right.
 *
 * The strategy lives here as one plain document. The builder changes it, and the server
 * reads it back in words, tests it, and stores it. */
import { useEffect, useEffectEvent, useState } from "react";
import { readStoredJson, writeStoredJson } from "../shared/browser_storage.js";
import { PageLinks } from "../shared/page_links.jsx";
import { StrategyBuilder } from "./builder/strategy_builder.jsx";
import { ConfirmDialog } from "./confirm_dialog.jsx";
import { ResultsPanel } from "./results/results_panel.jsx";
import { ask, send } from "./sandbox_api.js";
import { isUsable, sameStrategy } from "./strategy_document.js";
import { useJob } from "./use_job.js";

/* The strategy being worked on survives a reload, saved or not. */
export const DRAFT_KEY = "algoSandbox.draft.v1";
const TYPING_PAUSE_MS = 250;
const RETRY_MS = 2000;

/* What the server makes of the strategy on screen, asked again after each change. The last
 * answer stays up until the next one, so the page does not flicker while typing.
 *
 * When the sandbox is not running it is asked again every two seconds. Run and Save are off
 * while there is an error, so without that they would stay off after it was started again. */
function useDescription(document) {
  const [answer, setAnswer] = useState({ rules: [], settings: [], error: "" });
  useEffect(() => {
    let wanted = true;
    let timer = null;
    const look = async () => {
      let next;
      let again = false;
      try {
        next = { ...await send("describe", { strategy: document }), error: "" };
      } catch (error) {
        next = { rules: [], settings: [], error: error.message };
        again = error.unreachable;
      }
      if (!wanted) return;  /* The strategy changed meanwhile; a newer question is on its way. */
      setAnswer(next);
      if (again) timer = setTimeout(look, RETRY_MS);
    };
    timer = setTimeout(look, TYPING_PAUSE_MS);
    return () => { wanted = false; clearTimeout(timer); };
  }, [document]);
  return answer;
}

/* The same header as on the Live page, with this page's own buttons in it. */
function Header({ children }) {
  return (
    <header id="header">
      <div className="brand"><strong>Algo Runner</strong><PageLinks current="sandbox" /></div>
      {children}
    </header>
  );
}

/* Everything the page needs before it can be used. The strategy left on screen last time is
 * matched with its saved copy, so a reload does not call a saved strategy "Not saved". */
async function openWorkspace() {
  const [catalogue, firstSaved] = await Promise.all([ask("catalogue"), ask("strategies")]);
  const draft = readStoredJson(DRAFT_KEY);
  const firstDocument = isUsable(draft, catalogue) ? draft : catalogue.examples[0];
  const id = firstSaved.find((item) => item.name === firstDocument.name)?.id ?? null;
  /* A saved copy that cannot be read only means the page cannot tell whether it changed. */
  const document = id && await ask("strategy", { id }).catch(() => null);
  return { catalogue, firstSaved, firstDocument, firstOrigin: { id, document } };
}

/* The page once everything is loaded. It owns the strategy on screen, the list of saved
 * ones, and the run. */
function Workspace({ catalogue, firstSaved, firstDocument, firstOrigin }) {
  const [document, setDocument] = useState(firstDocument);
  const [saved, setSaved] = useState(firstSaved);
  /* The saved or starter version the user began from, to notice unsaved changes. */
  const [origin, setOrigin] = useState(firstOrigin);
  /* Counts the strategies opened. As the builder's key it makes React start a new builder
   * each time, so nothing it remembers (rules switched off) leaks into the next strategy. */
  const [opened, setOpened] = useState(0);
  const [question, setQuestion] = useState(null);
  const [message, setMessage] = useState({ text: "", bad: false });
  const description = useDescription(document);
  const run = useJob();
  useEffect(() => writeStoredJson(DRAFT_KEY, document), [document]);

  /* Show a failed request beside the buttons instead of losing it. */
  const report = (promise) => promise.catch((error) => setMessage({ text: error.message, bad: true }));
  const isStarter = catalogue.examples.some((example) => sameStrategy(example, document));
  const canRun = !run.running && !description.error;
  /* Test the strategy on screen, saved or not. */
  const start = () => run.start("run", { strategy: document });
  /* Ctrl+Enter from anywhere, so trying one number after another needs no mouse. */
  const onKey = useEffectEvent((event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && canRun && !question) {
      event.preventDefault();
      start();
    }
  });
  useEffect(() => {
    const listen = (event) => onKey(event);
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);
  const changed = !isStarter && !(origin.document && sameStrategy(origin.document, document));

  /* The user changed something, so an old message such as "Saved" no longer applies. */
  function change(next) {
    setDocument(next);
    setMessage({ text: "", bad: false });
  }

  /* Open a starter ("e:0") or a saved strategy ("s:its_id"). Asks first when that would
   * lose changes. */
  function open(choice) {
    const [kind, key] = [choice.slice(0, 1), choice.slice(2)];
    const load = async () => {
      const found = kind === "e" ? catalogue.examples[Number(key)] : await ask("strategy", { id: key });
      if (!isUsable(found, catalogue)) throw new Error("That strategy was saved by a different version of the sandbox.");
      change(found);
      setOpened((count) => count + 1);
      setOrigin({ id: kind === "s" ? key : null, document: found });
    };
    if (changed) {
      setQuestion({ text: `Open another strategy? Changes to “${document.name}” that you have not saved will be lost.`, action: "Open it", go: () => report(load()) });
    } else {
      report(load());
    }
  }

  /* Save under the strategy's name. Asks first when the name belongs to another saved
   * strategy. */
  function save() {
    const store = async () => {
      const { id } = await send("save", { strategy: document });
      setSaved(await ask("strategies"));
      setOrigin({ id, document });
      setMessage({ text: `Saved “${document.name.trim()}”.`, bad: false });
    };
    const clash = saved.find((item) => item.name.trim().toLowerCase() === document.name.trim().toLowerCase());
    if (clash && clash.id !== origin.id) {
      setQuestion({ text: `Replace the saved strategy “${clash.name}”?`, action: "Replace it", go: () => report(store()) });
    } else {
      report(store());
    }
  }

  /* Delete the saved copy after asking. What is on screen stays, so a mistake can be saved
   * again. */
  function remove() {
    const { id } = origin;
    const name = saved.find((item) => item.id === id).name;
    setQuestion({
      text: `Delete the saved strategy “${name}”? It stays on screen until you open another one.`, action: "Delete it",
      go: () => report((async () => {
        await send("delete", { id });
        setSaved(await ask("strategies"));
        setOrigin({ id: null, document: null });
        setMessage({ text: `Deleted “${name}”.`, bad: false });
      })()),
    });
  }

  return (
    <>
      <Header>
        <div className="toolbar">
          <select aria-label="Open a strategy" value="" onChange={({ target }) => open(target.value)}>
            <option value="" disabled>Open a strategy…</option>
            {saved.length > 0 && (
              <optgroup label="Saved">{saved.map((item) => <option key={item.id} value={`s:${item.id}`}>{item.name}</option>)}</optgroup>
            )}
            <optgroup label="Starters">
              {catalogue.examples.map((item, index) => <option key={item.name} value={`e:${index}`}>{item.name}</option>)}
            </optgroup>
          </select>
          <button type="button" disabled={Boolean(description.error)} onClick={save}>Save</button>
          {saved.some((item) => item.id === origin.id) && <button type="button" onClick={remove}>Delete</button>}
          <span role="status" className={message.bad ? "problem" : "muted"}>{message.text || (changed ? "Not saved" : "")}</span>
        </div>
      </Header>
      <main className="workspace">
        <section className="pane builder" aria-label="Strategy">
          <StrategyBuilder key={opened} document={document} onDocument={change} catalogue={catalogue} />
          <div className="run-bar">
            <button type="button" className="primary" disabled={!canRun} aria-keyshortcuts="Control+Enter" onClick={start}>
              Run backtest<kbd aria-hidden="true">Ctrl Enter</kbd>
            </button>
          </div>
        </section>
        <ResultsPanel document={document} description={description} run={run} saved={saved} catalogue={catalogue}
          onStarter={(index) => open(`e:${index}`)} />
      </main>
      {question && (
        <ConfirmDialog question={question.text} action={question.action} onConfirm={question.go} onClose={() => setQuestion(null)} />
      )}
    </>
  );
}

/* Loads what the page needs, and says what to do when the sandbox does not answer. */
export function SandboxPage() {
  const [ready, setReady] = useState(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let wanted = true;
    openWorkspace().then(
      (found) => { if (wanted) setReady(found); },
      (error) => { if (wanted) setProblem(error.message); },
    );
    return () => { wanted = false; };
  }, []);
  if (ready) return <Workspace {...ready} />;
  return (
    <>
      <Header />
      <main><p className={problem ? "problem" : "empty"} role={problem ? "alert" : undefined}>{problem || "Opening the sandbox…"}</p></main>
    </>
  );
}
