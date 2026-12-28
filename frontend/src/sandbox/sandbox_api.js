/* Talking to the sandbox's own server. Every failure becomes one sentence for the user. */

export class SandboxError extends Error {}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api/sandbox/${path}`, { cache: "no-store", ...options });
  } catch {
    throw new SandboxError("The sandbox is not running. Start it again with: python algo.py sandbox");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new SandboxError(body.error || `Unexpected answer from the sandbox (${response.status}).`);
  return body;
}

export function ask(name, query = {}) {
  const text = new URLSearchParams(query).toString();
  return request(text ? `${name}?${text}` : name);
}

export function send(name, body) {
  return request(name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
