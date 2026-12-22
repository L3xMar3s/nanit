import { openGGUF } from "./nano-gguf.js";
import { hybridBlocks } from "./nano-qwen35-blocks.js";
import { streamWeights } from "./nano-gguf-stream.js";

// Use the executor's actual read boundaries. No GPU device or uploads.
self.onmessage = async ({ data: { url, cacheBudgetMiB, limit } }) => {
  try {
    const { signal } = new AbortController();
    const file = await openGGUF({ url, options: { modelCache: true, cacheBudgetMiB } }, signal);
    function checkStorage() {
      if (!file.storage.persistent || file.storage.reason)
        throw Error(file.storage.reason === "QuotaExceededError"
          ? "Storage full. Free up space and resume."
          : "Browser or model host blocked persistent storage.");
    }
    checkStorage();
    const { tensors } = hybridBlocks(file, signal);
    const discard = () => {};
    await streamWeights(file, tensors, limit, signal, ({ completedBytes, totalBytes }) => {
      checkStorage();
      postMessage({ percent: Math.min(99, Math.floor(100 * completedBytes / totalBytes)) });
    }, discard, discard);
    checkStorage();
    postMessage({ done: true });
  } catch (e) {
    postMessage({ error: e.message });
  }
};
