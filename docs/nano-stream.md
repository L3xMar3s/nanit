# Nano v3 WebGPU streaming

Dense Llama and Qwen3 share a persistent A4B128 execution path. The graph selects adjacent or split-half RoPE and optional per-head RMS normalization. The planner matches data dependencies and reserves reusable activation slots by lifetime before creating bind groups. Query width is the number of query heads times the key dimension, independent of residual width. KV width uses the KV head count. The current kernels require equal K and V dimensions divisible by eight, a head no larger than the device workgroup limit, Q and FFN and residual widths divisible by 128, and KV width divisible by 32. The graph supplies layer count, GQA ratio, embedding and output tensors, RMS epsilon and RoPE base. The plan reads WebGPU device limits and reports them in each exported run under `gpuPlan`. An unsupported graph uses the generic executor. The persistent allocation guarantee applies to the streaming graph only.

## Worker options

Append query parameters to the worker URL. A worker reads its own URL once during initialization. Reload after changing parameters.

| Parameter | Default | Effect |
| --- | --- | --- |
| `attention` | `flash` for full attention, `tiled` for a window | Select the online block kernel or the previous implementation. |
| `rope` | `native` | Use `ntk` for fixed NTK-aware scaling. |
| `ropeFactor` | Greater of 1 and configured context divided by native length | Optional multiplier for NTK, between 1 and 64. |
| `context` | Native length capped by KV budget and binding limits for full attention | Logical token limit, including generated inputs. Exceeding trained length is experimental. |
| `kv` | `fp16` | `q8` stores a per-head FP32 magnitude and one packed signed normalized word per four components per K or V head. It can change greedy IDs. |
| `window` | 0 | Positive values keep that many recent positions in addition to the sinks. |
| `sinks` | Up to 4 with a window | Initial tokens always accessible to attention. |
| `kvBudgetMiB` | 2048 | Limit for the KV pools. Separate scratch allocation is bounded by one quarter of this value. WebGPU does not report free VRAM. |
| `prefillBatchSize` | 512 | Upper bound of 8, 32, 64, 128, 256 or 512. The planner reduces it for memory limits and caps tiled or circular execution at 64. |
| `activations` | `auto` | Request shader-f16 when supported. Use f32 to compare against the original arithmetic. See gpuPlan.activationType and precisionFallback. |
| `burst` | 4 | 1, 4 or 8 greedy steps per submit and readback. |
| `dequant` | `fp16` | Round Q4 dequantization to half precision with portable WGSL. `reference` preserves prior FP32 multiplication. Accumulations stay FP32. |

The window cannot recover evicted text. `reusedTokens` counts skipped prefix positions, including positions outside the window. Absolute RoPE positions continue increasing. NTK scaling uses the same base for prefill and decode, including the first token. For head width d the base is multiplied by factor^(d/(d-2)). It never changes with the current prompt length. Changing it requires a fresh worker and KV cache. Scaling can change short answers and does not guarantee retrieval beyond the trained context. A request outside the configured allocation fails explicitly. Reduce the limit or choose a window if memory is insufficient.

## Layout and scheduling

Each layer has a K arena and a V arena. Both are contiguous WebGPU bindings with offset zero. Pages contain 128 tokens and begin at aligned offsets. A shared table maps logical pages to word offsets in each arena. The worker reserves physical buffers during warm-up, maps a turn before dispatch, and returns discarded pages on truncation. This avoids growth copies but still requires each arena to fit a single storage binding. A circular pool reserves up to 64 additional token slots for the current prefill chunk and speculative burst writes.

The wide GEMM kernel loads 64 tokens and 64 output channels per tile. Each invocation accumulates eight rows for four tokens. The compact path handles 32 by 32 tiles. Adjacent RoPE runs inside the QKV kernel. Split-half RoPE or per-head normalization adds a single head transform dispatch in the existing pass. Q8 uses a bounded staging vector and one extra compression dispatch per layer. Full-context prefill above 128 positions uses workgroups indexed by query head, split and query block. With 64-wide heads, shader-f16, FP16 KV and at least 64 rows per batch, a workgroup shares K/V across 32 queries. Four weighted values are combined in FP16 before widening into FP32 running sums. 128-wide heads use 16 queries per half-precision panel. Other head widths and 128-wide FP32 or Q8 use tiled attention. Each group streams 32 keys at a time through a shared panel that alternates between K and V. It updates FP32 maxima, denominators and weighted outputs online. At most eight partial summaries reach global memory per query and head, independent of context length. The merge rescales summaries to a common maximum. Causal masking and guarded stores handle incomplete rows. Positions up to 128 can use the direct kernel.

Decode and the tiled fallback partition visible keys into up to 512 tiles of 128. Each tile produces one weighted component per head dimension, a maximum and a denominator. The merge uses online rescaling above 64 tiles. The circular cache uses the tiled path so every query sees its own causal window.

For a controlled comparison use the same context and RoPE settings for both kernels. For example, compare `?context=10624&rope=ntk&attention=tiled` with `?context=10624&rope=ntk&attention=flash`. Compare the full ID sequences and check whether the requested fact was recovered independently of performance.

Floating-point reductions occur in a different order with Flash prefill. Select `?attention=tiled&rope=native` to reproduce the previous native path. For experimental extrapolation try `?context=10624&attention=flash&rope=ntk&ropeFactor=2`. This is a fixed scaling factor for the entire session, including short prompts. It is not a universal optimum.

## Stable system prefixes and agent sessions

Call `client.loadFromUrl(url, {systemPrompt, persist:true})` at page initialization. Supply only dynamic messages to `client.run`. RUN requests queue while loading. The stable text is rendered and evaluated during startup, with no LM head. The raw NANO_GENERATE interface accepts the whole prompt independently. The ready event reports prefix tokens, restored count, bytes and timings. Persistence is opt-in. Cache Storage contains reusable model states for the developer prompt only. Do not include private user data or secrets. Delete the origin cache named `nano-stable-kv-v1` to remove persisted states. The runtime compares token IDs again before reusing a prefix.

For deployment, initialize a separate worker in a browser build job and call `await client.buildSystemShard(url, systemPrompt)`. This requires GQA with Q8, full attention and a model manifest with a payload digest. Publish the returned Blob only for public system text. Pin its returned hash and sha256 in the SDK options. Pass `shard: {url,hash,sha256}` and `rates: {bytesPerSecond,prefillTps,latencyMs}` with the same system prompt and Q8 configuration. The caller supplies measured rates. The loader skips the network if local pages exist or estimated transfer time exceeds prefill time. Pages are little-endian arrays of packed 32-bit words in logical page order, layer order, K then V, head then position. A page contains 128 positions. Page size without alignment is 128 times KV heads times 17 times 4 bytes for each K or V in Q8. The bytes include scales. No publication or external upload is automatic.

Use one NanoConversation instance per transcript. Pass `{target, measurements, recentTurns, summarize}` to its constructor after the client. Measurements are rows with context and tps. Alternatively pass an explicit threshold. The SDK keeps complete recent user turns, drops only reloadable old RAG messages and passes remaining older turns to the supplied local summarizer. Keep durable facts in its summary. The summarizer receives previous text, old messages, document keys and preservation instructions. A synthetic summary is insufficient to evaluate a production summarizer. Run with `await conversation.run(messages)`. Only a shorter summary is accepted. A changed prefix invalidates the suffix. Full attention clears those retired positions on GPU, recycles the pages and re-evaluates retained text at correct positions. The pass is outside decode. The physical arena stays reserved. Timings are wall-clock including queue waits.

## Verification

Run the following from the Nano runtime root with Chrome and the repository Playwright dependency installed. Start the demo server on port 4219 and use the same local model as the reference reports.

```powershell
node --test benchmark-results/nano-plan.test.mjs
node benchmark-results/check.cjs 4 local-check visible audit
node benchmark-results/long.cjs local-full 250 'context=10624' audit
node benchmark-results/long.cjs local-ntk 250 'context=10624&attention=flash&rope=ntk&ropeFactor=2' audit
node benchmark-results/long.cjs local-ring 824 'context=36864&kv=q8&window=352&sinks=160' audit
```

The long prompt checks a project codename at the start of a synthetic document. Override `NANO_CODENAME` to test a different string. The retrieval check is a case-insensitive substring match, not a score for factual accuracy of the entire answer.

The audit instruments GPUDevice allocation methods through the whole generation call. The short check also counts queue submissions and readbacks inside bursts. Omit `audit` for clean timings. The short test asserts the complete reference ID arrays. Use `compare` for intentionally lossy modes to report the first difference.
