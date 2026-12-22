/** Select an initialized engine; unsupported or absent Nano uses the existing engine. */
export function selectChatRoute(nanoState, legacyEngine) {
  if (nanoState?.chatReady === true) return "nano";
  if (legacyEngine) return "wllama";
  return "unavailable";
}

export async function dispatchChatRoute(nanoState, legacyEngine, handlers) {
  const route = selectChatRoute(nanoState, legacyEngine);
  if (route === "nano") return handlers.nano(nanoState);
  if (route === "wllama") return handlers.wllama(legacyEngine);
  throw new Error("Load a .nano model before sending a prompt.");
}
