// Replaced by the embedded shader table in the npm worker.
export function fetchShader(name) {
  return fetch(new URL(name, import.meta.url));
}
