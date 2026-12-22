import { digest } from "./nano-storage.js";

// Only Nanit GGUF ranges on this origin. Never store or expose signed URLs.
const prefix = "friday-gguf-v1-";
async function names(url) {
  if (!globalThis.caches)
    throw Error("Cache Storage unavailable. Use HTTPS or localhost.");
  const target =
    url == null
      ? null
      : prefix + (await digest(new URL(url, location.href).href));
  return (await caches.keys()).filter(
    (name) =>
      name.startsWith(prefix) &&
      /^[a-f0-9]{64}$/.test(name.slice(prefix.length)) &&
      (!target || target === name),
  );
}
export const modelCache = {
  async inspect(url) {
    let bytes = 0,
      ranges = 0;
    const entries = await names(url);
    for (const name of entries) {
      const cache = await caches.open(name);
      for (const request of await cache.keys()) {
        const match = new URL(request.url).pathname.match(
          /^\/\.gguf-cache\/(\d+)-(\d+)$/,
        );
        if (match) {
          bytes += Number(match[2]) - Number(match[1]);
          ranges++;
        }
      }
    }
    return { bytes, ranges, entries: entries.length };
  },
  async remove(url) {
    if (!url) throw TypeError("Pass a model URL");
    const [name] = await names(url);
    return name ? caches.delete(name) : false;
  },
  async clear() {
    return (
      await Promise.all((await names()).map((name) => caches.delete(name)))
    ).filter(Boolean).length;
  },
};
