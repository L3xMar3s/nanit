# Nanit

**Run compatible GGUF language models in the browser with WebGPU or WebAssembly.**

[Playground](https://nanit.thefridaylabs.com/playground) · [Documentation](https://nanit.thefridaylabs.com/docs) · [Models](https://huggingface.co/LexMares/Nanit-Qwen3.5-GGUF) · [GitHub](https://github.com/L3xMar3s/nanit)

[Nanit](https://nanit.thefridaylabs.com/) is a JavaScript and TypeScript SDK by [The Friday Labs](https://thefridaylabs.com/). Load a GGUF model from a URL or a local file, stream replies into your own UI, request structured JSON or let the model select tools that your app executes.

Inference runs on the visitor’s device. Model downloads and external tools can make network requests. Your application controls where it sends conversation data.

## Quickstart

~~~sh
npm install @thefridaylabs/nanit
~~~

Import the SDK from a browser entry point served over HTTPS or localhost. The worker includes the shaders, architecture metadata and license. Vite and Next.js emit the worker automatically. Keep the emitted asset on the same origin as your app and allow it in your Content Security Policy (`worker-src 'self'`).

This example downloads the 2B model (about 1.21 GB) on demand.

~~~js
import { createLoader } from "@thefridaylabs/nanit";

const engine = createLoader({
  onEvent(event) {
    if (event.type === "TOKEN") console.log(event.text);
  }
});
try {
  await engine.load("https://huggingface.co/LexMares/Nanit-Qwen3.5-GGUF/resolve/0f2f04788541aa632e0cb7c077f09c4edab3b08b/Qwen3.5-2B-Q4_0.gguf", {
    backend: "auto", maxTokens: 128, modelCache: false
  });
  const reply = await engine.chat([{ role: "user", content: "Why is the sky blue?" }]);
  console.log(reply.text, reply.firstTokenMs, reply.tokensPerSecond);
} finally {
  engine.dispose();
}
~~~

For a chat app, keep the loader alive across turns. Pass the conversation history with each request and call `engine.cancel()` to interrupt generation. Dispose the loader when leaving the app.

## Load another architecture

Pass a single GGUF v3 file or URL. Nanit reads the architecture, tensor directory, attention geometry, tokenizer and chat markers from the file. The same executor supports dense Llama-style attention and the hybrid Qwen3.5 graph. Unsupported operators, codecs and templates can still prevent loading. A GGUF extension alone does not establish compatibility.

Tested text checkpoints include [Llama 3.2 1B Instruct](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q4_0.gguf), [SmolLM2 360M Instruct](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/blob/main/SmolLM2-360M-Instruct-Q4_0.gguf), and [Qwen3 0.6B](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/blob/main/Qwen_Qwen3-0.6B-Q4_0.gguf). Use plain chat for Llama 3. The ChatML tools API requires a compatible model. CPU execution remains limited to 2B parameters.

## Choose a model

| Qwen3.5 | Download | WebGPU | WebAssembly CPU |
| --- | ---: | :---: | :---: |
| 0.8B | 436 MB | Yes | Yes |
| 2B | 1.21 GB | Yes | Yes |
| 4B | 2.58 GB | Yes | No |
| 9B | 5.05 GB | Yes | No |

The SDK contains no model weights or UI. Remote hosts receive download requests. You can also supply a local GGUF file. For remote weights use HTTP byte ranges, CORS and an exposed Content-Range header. Multithreaded CPU inference requires cross-origin isolation.

## Browser API

- **Generation** — Set `temperature`, `topK`, `topP`, `seed` and `maxTokens` per request. The default temperature is zero for greedy decoding.
- **Tools and JSON** — Choose tool selection or structured output for each request. Validate arguments before executing a tool.
- **Storage** — Import `modelCache` to inspect, remove or clear cached weights. Pass `modelCache: false` to `load()` to skip persistent storage.
- **Resources** — By default the loader releases the active model when the tab is hidden. Set `releaseOnHidden: false` to keep it loaded.

See the [TypeScript API](src/index.d.ts) and [runtime reference](docs/runtime.md) for backend selection, cache limits, generation controls and experimental features.

## License

The [Nanit SDK License 1.0](LICENSE) allows free personal and commercial use in your own applications. Keep the license with the runtime. Changes to the engine, extraction of kernels and standalone redistribution require separate permission, subject to applicable law. Third-party software and model weights have their own terms.

## Community

[Report an issue](https://github.com/L3xMar3s/nanit/issues) with your browser version, model and a minimal example. If Nanit helps your project, [star it on GitHub](https://github.com/L3xMar3s/nanit).
