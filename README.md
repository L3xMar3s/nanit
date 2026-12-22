# Nanit

**Run a language model in your browser. Keep the conversation on your device.**

Nanit is a browser inference SDK by [The Friday Labs](https://thefridaylabs.com/). It runs Qwen3.5 GGUF models with WebGPU, streams tokens to your UI and can fall back to WebAssembly on CPU for smaller models.

[Quickstart](#quickstart) · [Models on Hugging Face](https://huggingface.co/LexMares/Nanit-Qwen3.5-GGUF) · [TypeScript API](src/index.d.ts) · [Report an issue](https://github.com/L3xMar3s/nanit/issues)

**Enjoying Nanit? [Star the project on GitHub](https://github.com/L3xMar3s/nanit) to help other developers discover local inference.**

## Quickstart

Install [@thefridaylabs/nanit](https://www.npmjs.com/package/@thefridaylabs/nanit) from npm. From your app directory, copy the runtime into a public folder so the browser can resolve the worker, shaders and metadata.

~~~sh
npm install @thefridaylabs/nanit
node -e "require('node:fs').cpSync('node_modules/@thefridaylabs/nanit/src','public/nanit',{recursive:true})"
~~~

Serve the app over HTTPS or localhost. Run the following in a browser module. This example downloads the 2B model (about 1.21 GB) on demand.

~~~js
import { createLoader } from "/nanit/index.js";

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

## Choose a model

| Qwen3.5 | Download | WebGPU | WebAssembly CPU |
| --- | ---: | :---: | :---: |
| 0.8B | 436 MB | Yes | Yes |
| 2B | 1.21 GB | Yes | Yes |
| 4B | 2.58 GB | Yes | No |
| 9B | 5.05 GB | Yes | No |

The SDK contains no model weights or UI. Remote hosts receive download requests. You can also supply a local GGUF file. For remote weights use HTTP byte ranges, CORS and an exposed Content-Range header. Multithreaded CPU inference requires cross-origin isolation.

## Browser API

For dense Qwen3.5, chat accepts temperature (0â€“2, default greedy 0), topK
(1â€“64, default 40), topP (0.001â€“1, default 1), seed (0â€“2147483647), maxTokens,
burstSize (GPU 1, 4 or 8) and manageHistory. Tools and JSON output are exclusive.
Check tool arguments in your app before executing them.

Import modelCache to inspect(url?), remove(url) or clear() persisted GGUF
ranges for this origin. Await each operation. Set modelCache to false in load
to bypass the disk cache. Disposal releases a live loader independently.

## Qwen3.5 GGUF

Use a single-file Qwen3.5 text model. The tested presets use Q4_0. Pass a File or a URL.
The loader detects the container from its header and uses the model tensor directory.
Read diagnostics from the result of load(). The default context is at most 4096 tokens.
The browser cache for HTTP weights requires a strong ETag and readable Content-Range.
Set modelCache to false to bypass it or cacheBudgetMiB to bound cached ranges per model.
Online revalidation is required. Local files are read directly.

Qwen3.5 uses greedy decoding by default. JSON requests validate the completed output against
the supported schema subset and can reject malformed answers. Treat streamed fragments
as provisional. Only execute allowlisted tools after validating their arguments.

## Tab visibility

By default, hiding a tab aborts active inference, disconnects its worker port
and reloads the model on return. Wait for NANO_GRAPH_READY before chatting.
The last disconnect releases the shared GPU device. Other visible consumers
or clients configured to stay loaded keep their shared model alive.
Use `createLoader({ releaseOnHidden: false })` to stay connected in the
background, or override the setting in `engine.load(url, { releaseOnHidden: true })`.
Page teardown and dispose still disconnect. Browser suspension or GPU loss
can still interrupt a background tab. The browser manages memory reclamation.
The loader keeps the source URL or original Blob for reloading. Use dispose()
to drop that reference. Persistent disk cache is independent.

## Nano v3 compatibility

## Resource controls

All options below are optional fields in the second argument to `loader.load(url, options)`. The active shared instance retains its original settings until its last port closes.

| Option | Default | Behavior |
| --- | --- | --- |
| `autotune` | true | Measures the vocabulary projection and greedy selection at startup, caches the workgroup choice for this model, browser and adapter, and leaves prefill unchanged. Stage profiling skips calibration. |
| `gpuBudgetMiB` | automatic | Estimated GPU buffer budget including weights, scratch, KV and safety reserve. Uses a coarse system memory hint when available. Hardware and browser overhead can still cause allocation failures. |
| `modelCache` | true | Revalidates the manifest on a new URL load and verifies every weight shard by SHA-256. Set false to bypass persistent model storage, or `"offline"` to use the latest complete local version for the exact URL without fetching the model. |
| `cacheBudgetMiB` | 4096 | Maximum reserved size of the origin's Nanit model store. Evicts least recently used versions when space is needed. Browser quotas can still limit persistence. |

Only use trusted URLs. Shard checks detect corruption relative to the manifest. They do not authenticate the publisher. Use `modelCache: false` for private models that should not be retained. Offline model loading still needs the app, worker and shader assets to be available. The runtime keeps partial downloads and resumes from validated shards after interruption. Local file inputs bypass the URL cache.

Inspect `loader.model.storage`, `gpuPlan.memory` and `gpuPlan.tuning` for the chosen plan. Storage counters exclude the manifest. A lost device cancels active work and triggers one automatic reload per 30 seconds. Once ready, send the full message history again. Partial generations are never automatically replayed.

## Adaptive quantization and structured output (0.5)

```js
await loader.load(url, { quantization: "auto", context: 1536, gpuBudgetMiB: 512 });
const result = await loader.chat([{role:"user", content:"Project BLUE ORCHID is active."}], {
  responseFormat: {type:"json_schema", schema:{
    type:"object", properties:{ project:{type:"string"}, active:{type:"boolean"} },
    required:["project","active"], additionalProperties:false
  }}
});
console.log(result.json);
```

The default KV cache is fp16. At load time auto prefers fp16 for the requested
context and tries q8 if needed. With no requested length it picks q8 only for
extra capacity. Explicit worker kv settings take precedence. Check
model.gpuPlan.quantization and model.gpuPlan.context. The KV format stays fixed
while loaded. Q8 can change token IDs and use tiled attention.

For adaptive weight scales compile with
`python compiler/nano_format_v3.py compile input.gguf output.nano --adaptive`.
The compiler minimizes reconstruction error against the decoded Q4 source
per 128 weights. Existing artifacts are unchanged. Both use the A4B128 layout.

Omit responseFormat for text or choose json_object for an arbitrary JSON object.
json_schema supports nested objects (properties, required, boolean additionalProperties),
arrays with items, string, boolean, null, number, integer and scalar enums.
The decoder uses declared property order and omits undeclared fields. It rejects
unsupported keywords. Describe the data in the prompt. Schema compliance
does not verify factual accuracy. Do not mix ChatML tools and responseFormat JSON.
The worker compiles the JSON grammar to byte transitions and caches four tables.
The GPU checks candidate BPE bytes in argmax and advances the parser across
a burst. The worker verifies selected IDs after readback and drops speculative
tokens beyond the document. json_object supports up to 32 containers on the
stack. Compiled grammars have a 4095-state limit. TOKEN events are provisional.
Only consume
result.json after successful completion. An incomplete document rejects chat().
A closed document may stop with json_complete without sampling EOS.
Run the browser check with NANO_JSON=1 and node evals/qwen3-tools.cjs.

## Experimental GGUF mixture of experts on WebGPU

```js
const engine = createLoader();
await engine.load(file, {
  format: "gguf", backend: "webgpu", context: 512,
  moe: { gpuMiB: 4352, ramMiB: 384 }
});
const result = await engine.chat([{role: "user", content: "Calculate 19 * 23 + 18."}]);
console.log(result.text, result.expertCache);
engine.dispose();
```

The example budgets are optional. The GPU budget covers graph buffers and expert slots. Browser and driver overhead is additional. The RAM limit covers retained expert bytes. Temporary reads, tokenization and browser storage are additional. Set ramMiB to zero to disable retention. Use a local File or a URL supporting byte ranges. Existing HTTP cache rules still apply.

Routing uses the GGUF metadata prefix and tensor directory. A single GGUF must have supported codecs, separate gate/up/down expert matrices, an F32 router, normalized softmax top-k, compatible split-half GQA with Q/K RMSNorm and compatible byte BPE/ChatML. Hybrid recurrent blocks and optional shared experts are supported. Other attention variants, fused expert matrices, grouped routing and arbitrary tokenizers are outside this implementation.

Set `moe.routing` to `"dynamic"` to refresh the expert pool for each prefill batch. The last batch gives priority to the last queryâ€™s top-k experts. Decode keeps this final pool fixed. Every refresh reads the router once per MoE layer and can incur substantial weight transfers. This experimental option is intended for quality comparisons.

With the default `"prefix"` policy, when all experts fit, the graph uses them directly. Otherwise it ranks the full router at each layer over the first prompt chunk (up to 32 tokens), transfers only missing rows, and restricts subsequent routing to the resident set. This approximation can change answers, especially for long prompts sharing a common prefix. It does not use a trained predictor. The worker reports slot reuse, uploaded bytes, RAM hits and router readbacks on each response.

### Asynchronous expert refresh

Set `moe: {routing: "prefix", predictor: "dqn"}` to try the online cache policy during fast burst decode. It also works with `routing: "dynamic"` for per-batch prefill routing. Without a predictor both paths keep their existing behavior.

Every eight decode steps the worker copies the latest full router scores into the existing token readback. The policy ranks candidates by recent use, frequency or confidence. It issues up to eight background expert reads at a time. Between bursts it queues up to four complete gate/up/down replacements and their slot mappings. Unfinished reads never hold up a burst. The worker restores displaced prefix experts before reusing the original prefix, which can increase subsequent TTFT.

This is approximate inference. Answers may vary with I/O timing. A short response can end before any refresh. In `expertCache.refresh`, `applied` counts swaps and `useful` counts replacements in the global top-k at the next sampled step that could use them. Only `checked` swaps had a subsequent sample. `topHits / topTotal` is sampled top-k coverage on this trajectory. Measure answer quality separately.

Use `moe: {routing: "prefix", predictor: "dqn-pretrained"}` for the experimental warm start. The small policy checkpoint initializes both networks and online updates continue. The policy was calibrated on sampled Chrome WebGPU router scores from Qwen3.5-35B-A3B Q4_K_S. Other model families and devices have not been evaluated. The checkpoint contains no model weights, prompt text or expert IDs. Set `predictor: "dqn"` for the original random initialization.

To reproduce from the runtime root, run `evals/moe-browser.mjs` with the local GGUF and the environment below. Then run `node evals/moe-pretrain.mjs`. The latter writes the selected checkpoint to the SDK source tree and reports replay metrics under `reports/moe-public`. Trace collection is for local evaluation only. It records full router scores and generated responses.

```text
MOE_TRACE=1
MOE_PREDICTOR=dqn
MOE_CASES=evals/moe-calibration.json
MOE_MAX_TOKENS=160
MOE_REPORT=reports/moe-public/calibration-raw.json
```

Replay uses the original logged logits with a fixed one-sample transfer delay. Validation freezes learning and exploration. Use a separate live run to evaluate response quality, throughput and actual I/O latency.

### Geometric expert prefetch

Use `moe: {routing: "prefix", predictor: "geometry"}` to test a training-free policy. It also supports dynamic prefill. The original weights and live router stay unchanged. Exact routing has no speculative policy.

At startup, 32 deterministic sign probes estimate each routerâ€™s effective top-k support. The allocator redistributes the same number of slots among layers with equal expert sizes, subject to the binding limit and the modelâ€™s top-k. Inspect `diagnostics.expertPool.layerSlots` for actual layer capacities. The scalar `slots` remains the uniform budget before redistribution. These probes are a proxy for variability, not measurements on user prompts.

Every eight decode tokens WGSL samples two consecutive router inputs and scores. It extrapolates one step, measures distance to the score boundary of the current kth expert, and computes upper and lower bounds from router row norms. The radius is the RMS change per activation component. It describes a hypothetical neighborhood and can underestimate the next displacement. A candidate is ineligible for speculative transfer if at least k lower bounds exceed its upper bound. This never prunes the live router. Transfers are asynchronous and can arrive after the predicted step. The priority vector shares the existing burst readback with router scores. No DQN is loaded.

`expertCache.predictor.excluded` counts excluded candidates across samples. `outsideTop` counts applied swaps for IDs outside the global top-k at prediction time. Use `expertCache.refresh` for the overall swap counts.

### Teacher-guided expert ranking

The experimental `moe: {routing: "dynamic", predictor: "dqn-teacher"}` policy scores the current batch using its router mass, a recent window or a running average. It keeps the final queryâ€™s top-k mandatory during dynamic prefill. During burst decode the same policy ranks asynchronous replacements. The network stays frozen during inference. Neither the router nor model weights change.

From the runtime root, run `python evals/moe-teacher.py` with the original unrestricted reference traces under `reports/moe-e1`, then `node evals/moe-teacher.mjs`. Five traces train the cache policy and two select the checkpoint. The final layer is excluded from training because the reference retained only its last prompt row. The reward measures future top-k mass over up to eight tokens with a penalty for sacrificing current mass. Replay uses a 27-slot budget and scores a full selection, so it cannot predict actual asynchronous transfer latency or answer accuracy.

Set `MOE_ROUTING=dynamic` and `MOE_PREDICTOR=dqn-teacher` for both `python evals/moe-public.py browser` and `python evals/moe-public.py score`. This evaluates the separate 14-question MMLU-Pro sample using constrained letters without reasoning.

### Full-router quality checks

Use `moe: {routing: "exact"}` to require the original routerâ€™s global top-k at every layer during both prefill and decode. If the pool holds the entire model, normal full-resident inference continues. Otherwise prefill batches are capped at `floor(slots / active)`. The worker reads router logits for each routed layer, loads missing weights, checks membership and resumes that layer. Failure to load a required expert aborts inference. Decode uses one token at a time. Fixed-pool timestamp replay is unavailable in this mode. This can be orders of magnitude slower than prefix routing. Floating-point differences between runtimes can still change output.

For exact mode, optionally set `moe: {routing: "exact", predictor: "dqn"}`. An experimental online cache policy learns from subsequent router hits. It can retain recent or frequent experts or load one extra candidate during the current transfer for possible use on the next decode step. Required experts always outrank these choices. Extra transfers can increase latency. Training state lasts for the lifetime of the loaded graph. The response includes `expertCache.predictor` counters. A prediction counts as a hit if the next query at that layer requires the candidate.

### MoE decode calibration

At graph creation the worker benchmarks eligible WGSL variants on the current WebGPU adapter using synthetic inputs shaped from model dimensions. A candidate must match the reference output bit for bit and reduce median dispatch time by more than 5%. See `model.diagnostics.tuning`. Pass `autotune: false` to skip calibration and use reference shaders. For Q8_0 projections, `tuning.q8Layout` reports the tested dimensions, timings and parity, plus packing cost when selected. The loader transposes eligible blocks once without changing their size, signed codes or scales. Decode can fuse compatible K/V, shared Gate/Up and recurrent alpha/beta projections. Batched prefill uses the corresponding layout with separate projections. FP16 dequantization with FP32 accumulation is tested only on devices offering shader-f16. A difference on the calibration sample disqualifies that variant. Calibration is a sample check, not a proof of equality for every input.

For diagnostics only, `profileStages: true` requests timestamp-query support and replays a short decode after chat. The result includes `gpuStages` in milliseconds. Whole-pass and per-operation measurements alternate. Timing individual operations adds pass boundaries, so their sum can differ from the whole-pass time. Keep this option off for latency benchmarks.

## Backend selection

`engine.load(url, {backend: "auto"})` is the default. WebGPU runs first.
For dense Qwen3.5 GGUF and preserved Nano models, a GPU initialization
failure can start a dedicated WASM worker. Inspect `model.backend` and
`model.fallbackReason`. Invalid model files and failed downloads are not retried.
A partially streamed answer is never replayed on another backend.

Set `backend: "webgpu"` or `backend: "wasm"` to require one backend.
CPU execution is limited to 2,000,000,000 stored parameters, counted from
tensor shapes. Larger models require WebGPU. The loader never substitutes
a different model. CPU defaults depend on reported cores and memory. Set
`context` and `cpuThreads` to override them. Multiple threads require
cross-origin isolation. Use `wasmBase` for same-origin wllama 4.0.0 files
or allow the default jsDelivr assets.

### Repeated paragraphs

Generation stops with `repeated_paragraph` when the current paragraph matches a previous paragraph of at least 80 characters after whitespace normalization. Paragraphs are separated by blank lines. The matching text may already be visible in the stream. Intentional repeats can also trigger this guard.
