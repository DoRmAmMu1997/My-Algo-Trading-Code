import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach, beforeEach } from "vitest";

/* How long a test waits for something to appear. The usual second is not always enough on a
 * computer that is busy with other checks. A test that finds it sooner does not wait. */
configure({ asyncUtilTimeout: 5000 });

/* jsdom has no layout and may lack the modal dialog methods; these stand in for
 * just enough of both for the page to run. */
if (!HTMLDialogElement.prototype.showModal) {
  HTMLDialogElement.prototype.showModal = function showModal() { this.open = true; };
  HTMLDialogElement.prototype.close = function close() { this.open = false; };
}
if (!globalThis.ResizeObserver) {
  globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
}

beforeEach(() => localStorage.clear());
afterEach(cleanup);
