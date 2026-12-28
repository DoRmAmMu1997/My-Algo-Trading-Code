/* The page's heartbeat: one request at a time, honest about old numbers, gentle in the
 * background. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { startPolling } from "../../src/live/runner_poll.js";

const reply = (status, body = {}, etag = null) => ({
  status, ok: status === 200, headers: { get: (name) => (name === "ETag" ? etag : null) }, json: async () => body,
});
/* Put the tab in front ("visible") or behind ("hidden"). */
const setVisibility = (value) => {
  Object.defineProperty(document, "visibilityState", { value, configurable: true });
  document.dispatchEvent(new Event("visibilitychange"));
};

let poller;
let onDocument;
let onLiveness;
const start = () => { poller = startPolling({ onDocument, onLiveness }); };
const seconds = (count) => vi.advanceTimersByTimeAsync(count * 1000);
const lastLiveness = () => onLiveness.mock.lastCall;

beforeEach(() => {
  vi.useFakeTimers();
  onDocument = vi.fn();
  onLiveness = vi.fn();
  globalThis.fetch = vi.fn(async () => reply(200, { poll_seconds: 1 }, 'W/"1"'));
});
afterEach(() => {
  poller.stop();
  setVisibility("visible");
  vi.useRealTimers();
});

it("asks at once, then once per interval, sending back the version it holds", async () => {
  start();
  await seconds(0);
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(fetch.mock.calls[0]).toEqual(["/api/state", { headers: {}, cache: "no-store" }]);
  expect(onDocument).toHaveBeenCalledWith({ poll_seconds: 1 });
  expect(lastLiveness()).toEqual(["ok", ""]);
  await seconds(1);
  expect(fetch.mock.calls[1][1].headers).toEqual({ "If-None-Match": 'W/"1"' });
});

it("follows the interval the runner asks for", async () => {
  fetch.mockImplementation(async () => reply(200, { poll_seconds: 3 }));
  start();
  await seconds(2.9);
  expect(fetch).toHaveBeenCalledTimes(1);
  await seconds(0.2);
  expect(fetch).toHaveBeenCalledTimes(2);
});

it("keeps ONE loop however often the tab is left and returned to", async () => {
  start();
  await seconds(0);
  for (let visit = 0; visit < 5; visit += 1) { setVisibility("hidden"); setVisibility("visible"); }
  await seconds(0);
  fetch.mockClear();
  await seconds(3);
  expect(fetch).toHaveBeenCalledTimes(3);
});

it("never has two requests in the air", async () => {
  let finish;
  fetch.mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
  start();
  await seconds(0);
  setVisibility("visible");
  await seconds(5);
  expect(fetch).toHaveBeenCalledTimes(1);
  finish(reply(200));
  await seconds(1);
  expect(fetch).toHaveBeenCalledTimes(2);
});

it("slows down in a hidden tab", async () => {
  start();
  setVisibility("hidden");
  await seconds(0);
  fetch.mockClear();
  await seconds(4.9);
  expect(fetch).not.toHaveBeenCalled();
  await seconds(0.2);
  expect(fetch).toHaveBeenCalledTimes(1);
});

describe("saying when the numbers are old", () => {
  it("treats a short quiet spell as normal and a long one as a stopped builder", async () => {
    start();
    await seconds(0);
    fetch.mockImplementation(async () => reply(304));
    await seconds(4);
    expect(lastLiveness()[0]).toBe("ok");
    await seconds(2);
    expect(lastLiveness()).toEqual(["stale", expect.stringContaining("these numbers are frozen")]);
    fetch.mockImplementation(async () => reply(200));
    await seconds(1);
    expect(lastLiveness()).toEqual(["ok", ""]);
  });

  it("explains a runner that is starting, and an unexpected answer", async () => {
    fetch.mockImplementation(async () => reply(503));
    start();
    await seconds(0);
    expect(lastLiveness()).toEqual(["stale", "The runner is still starting up…"]);
    fetch.mockImplementation(async () => reply(500));
    await seconds(1);
    expect(lastLiveness()).toEqual(["dead", "Unexpected response from the runner (500)."]);
    expect(onDocument).not.toHaveBeenCalled();
  });

  it("says the runner is gone, retries every five seconds, and recovers by itself", async () => {
    start();
    await seconds(0);
    fetch.mockRejectedValue(new TypeError("refused"));
    await seconds(1);
    expect(lastLiveness()).toEqual(["dead", "Runner not reachable — showing the last data received."]);
    expect(onDocument).toHaveBeenCalledTimes(1);
    fetch.mockClear();
    await seconds(4.9);
    expect(fetch).not.toHaveBeenCalled();
    fetch.mockResolvedValue(reply(200));
    await seconds(0.2);
    expect(lastLiveness()).toEqual(["ok", ""]);
  });
});

it("survives a page that fails to draw a document", async () => {
  onDocument.mockImplementation(() => { throw new Error("bad row"); });
  start();
  await seconds(0);
  await seconds(6);
  expect(fetch.mock.calls.length).toBeGreaterThan(1);
});

it("stops for good when the page is closed", async () => {
  start();
  await seconds(0);
  poller.stop();
  fetch.mockClear();
  setVisibility("visible");
  await seconds(10);
  expect(fetch).not.toHaveBeenCalled();
});
