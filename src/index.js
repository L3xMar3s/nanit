export { modelCache } from "./model-cache.js";
import { NanoWorkerClient } from "./nano-worker-client.js";

/** One active model and one generation per loader. The caller owns chat history. */
export function createLoader({ workerUrl, onEvent, releaseOnHidden = true } = {}) {
  const client = new NanoWorkerClient(workerUrl, { releaseOnHidden });
  let loading, running, ready, disposed;

  function abort(message, error = new DOMException(message, "AbortError")) {
    running?.reject(error);
    loading?.reject(error);
    running = loading = ready = null;
  }

  client.subscribe(event => {
    if (event.type === "SUSPENDED") abort(event.message);
    if (event.type === "NANO_GRAPH_READY") {
      ready = event;
      loading?.resolve(event);
      loading = null;
    }
    if (event.type === "ERROR" && !event.requestId) {
      abort(event.message, Error(event.message));
    } else if (running && event.requestId === running.id) {
      if (event.type === "TOKEN") running.text += event.text;
      if (event.type === "DONE") {
        running.resolve({ ...event, text: running.text });
        running = null;
      } else if (event.type === "ERROR") {
        running.reject(Error(event.message));
        running = null;
      }
    }
    onEvent?.(event);
  });

  return {
    get model() { return ready; },
    async load(url, options = {}) {
      if (disposed) throw Error("Loader disposed");
      const source = url instanceof Blob ? url : new URL(url, location.href);
      abort("Model changed");
      return new Promise((resolve, reject) => {
        loading = { resolve, reject };
        if(source instanceof Blob)client.loadFromFile(source, options);
        else client.loadFromUrl(source, options);
      });
    },
    async chat(messages, { tools, responseFormat,temperature,topP,topK,seed,maxTokens,burstSize,manageHistory } = {}) {
      if (!ready) throw Error("Wait for the model to load or resume");
      if (running) throw Error("Generation in progress");
      if (tools?.length) {
        if (responseFormat && responseFormat.type!=="text") throw Error("ChatML tools cannot be combined with JSON output");
        if (ready.toolFormat !== "chatml") throw Error("This model does not declare ChatML tool support");
        messages = withTools(messages, tools);
      }
      const id = crypto.randomUUID();
      return new Promise((resolve, reject) => {
        running = { id, resolve, reject, text: "" };
        try { client.run(messages, id, false, responseFormat,{temperature,topP,topK,seed,maxTokens,burstSize,manageHistory}); }
        catch (error) { running = null; reject(error); }
      });
    },
    cancel() {
      if (!running) return;
      client.cancel();
      running.reject(new DOMException("Generation cancelled", "AbortError"));
      running = null;
    },
    dispose() {
      disposed = true;
      abort("Loader disposed");
      client.dispose();
    }
  };
}

// Format the checkpoint's non-thinking ChatML tool instructions. The host
// must validate generated arguments and authorize each action before use.
function withTools(messages, tools) {
  const hasSystem = messages[0]?.role === "system";
  const prefix = hasSystem ? messages[0].content : "";
  const content = prefix + '\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' + tools.map(tool => JSON.stringify(tool)).join("\n") +
      '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>';
  return [{ role: "system", content: content.trimStart() }, ...messages.slice(hasSystem ? 1 : 0)];
}
