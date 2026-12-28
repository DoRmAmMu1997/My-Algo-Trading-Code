import { useCallback, useEffect, useRef, useState } from "react";
import { ask, send } from "./sandbox_api.js";

const FIRST_LOOK_MS = 120;
const NEXT_LOOK_MS = 400;
/* Wait, without blocking the page. */
const pause = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });

/* Runs one background job on the server and follows it.
 *
 * `result`, `resultId` and `resultFor` (what was asked) keep the last finished job while a
 * new one runs, so the page holds its figures instead of flashing empty. `state` is "idle", "running", "done",
 * "failed" or "cancelled". */
export function useJob() {
  const [job, setJob] = useState({ state: "idle", step: "", done: 0, total: 0, error: "", result: null, resultId: null, resultFor: null });
  /* The job this page is waiting for. Replaced on every start, so an older loop notices
   * and stops. */
  const ticket = useRef(null);
  useEffect(() => () => { ticket.current = null; }, []);

  /* Start a job and follow it to its end. `name` is "run", "check" or "compare", and `body`
   * what the server gets. */
  const start = useCallback(async (name, body) => {
    const mine = { id: null, cancelled: false };
    ticket.current = mine;
    const update = (change) => { if (ticket.current === mine) setJob((now) => ({ ...now, ...change })); };
    update({ state: "running", step: "Starting", done: 0, total: 0, error: "" });
    try {
      mine.id = (await send(name, body)).job;
      if (mine.cancelled) await send("cancel", { id: mine.id });
      for (let wait = FIRST_LOOK_MS; ticket.current === mine; wait = NEXT_LOOK_MS) {
        await pause(wait);
        const { state, step, done, total, error } = await ask("job", { id: mine.id });
        if (state === "done") {
          update({ state, result: await ask("result", { id: mine.id }), resultId: mine.id, resultFor: body });
          return;
        }
        update({ state, step, done, total, error });
        if (state !== "running") return;
      }
    } catch (error) {
      update({ state: "failed", error: error.message });
    }
  }, []);

  /* Ask the server to stop. The state changes when the job has really ended. */
  const cancel = useCallback(() => {
    const mine = ticket.current;
    if (!mine) return;
    mine.cancelled = true;
    /* Before the server has answered there is no id yet; `start` cancels as soon as
     * there is one. */
    if (mine.id) send("cancel", { id: mine.id }).catch(() => {});
  }, []);

  return { ...job, running: job.state === "running", start, cancel };
}
