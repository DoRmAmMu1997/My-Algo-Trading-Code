/* Talking to the sandbox's own server. Every failure becomes one sentence for the user. */

/* `unreachable` is true when nobody answered at all, which is worth asking again. A refusal
 * is an answer: asking the same thing twice gets the same one. */
export class SandboxError extends Error {
  constructor(message, unreachable = false) {
    super(message);
    this.unreachable = unreachable;
  }
}

/* One request. Returns the answer, or throws a `SandboxError` whose message can be shown as
 * it is. */
async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api/sandbox/${path}`, { cache: "no-store", ...options });
  } catch {
    throw new SandboxError("The sandbox is not running. Start it again with: python algo.py sandbox", true);
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new SandboxError(body.error || `Unexpected answer from the sandbox (${response.status}).`);
  return body;
}

/* Read something: `ask("job", {id: "..."})`. */
export function ask(name, query = {}) {
  const text = new URLSearchParams(query).toString();
  return request(text ? `${name}?${text}` : name);
}

/* Send something: `send("run", {strategy})`. The server only takes JSON, and only from its
 * own page. */
export function send(name, body) {
  return request(name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
