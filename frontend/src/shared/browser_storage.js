/* Reading and writing `localStorage` without ever taking the page down.
 *
 * A private window, cleared site data or a half-written value must not blank a page
 * the operator is trading beside. So every access is wrapped: a read that fails gives
 * `null`, and a write that fails is simply not remembered. */

export function readStoredJson(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null;
  }
}

export function writeStoredJson(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* Something that cannot be remembered is still used for this visit. */
  }
}

/* True for `{...}`, false for null, arrays and plain values. */
export function isPlainObject(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
