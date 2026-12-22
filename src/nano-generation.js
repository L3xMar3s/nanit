import { jsonConstraint } from "./nano-json.js";
import { repeatedParagraph } from "./nano-paragraph-guard.js";

/** Run prefill and greedy decoding using a stateful execution graph. */
export async function generateNano({ responseFormat, requestedBurst, compacted=false, ranges, prompt, tokenizer, weights, graph, eosTokenId, maxTokens = 128, signal, onPrefill = () => {}, onToken = () => {} }) {
  if (!Number.isSafeInteger(maxTokens) || maxTokens <= 0) throw new Error("maxTokens must be a positive integer.");
  if (responseFormat && responseFormat.type!=="text" && !weights.streamDecode)
    throw Error("JSON requires a Nano stream graph");
  const constraint=jsonConstraint(responseFormat,tokenizer,eosTokenId,weights.graph?.stream?.vocab);
  const previous = weights.nanoConversation;
  const continuation = previous && prompt.startsWith(previous.prompt + previous.text);
  // Reuse the exact sampled IDs. Encoding the visible text again can merge
  // adjacent sampled tokens differently, invalidating a perfectly good KV prefix.
  const promptIds = continuation
    ? [...previous.promptIds, ...previous.tokenIds, ...tokenizer.encode(prompt.slice((previous.prompt + previous.text).length))]
    : tokenizer.encode(prompt);
  if (!promptIds.length) throw new Error("Prompt must contain at least one token.");
  const cached = weights.nanoEvaluatedTokens || [];
  let prefix = 0;
  while (prefix < cached.length && prefix < promptIds.length && cached[prefix] === promptIds[prefix]) prefix++;
  if (prefix === promptIds.length) prefix--;
  const plan = weights.streamDecode ? weights.plan : null;
  const context = plan?.context ?? weights.config.contextLength;
  if (context && promptIds.length > context) {
    throw Error("Context too long: "+promptIds.length+" tokens including chat history. Limit: "+context+
      ". Remove at least "+(promptIds.length-context)+" tokens or start a new chat. No GPU work submitted.");
  }
  if(context) maxTokens=Math.min(maxTokens,context-promptIds.length+1);
  // A full generic FP32 cache can exceed a single WebGPU storage binding.
  if (!plan && context && weights.graph?.kvCache) {
    weights.graph.kvCache.reservedTokens = promptIds.length + maxTokens - 1;
  }
  if (plan?.window && cached.length > plan.visible && prefix < cached.length) {
    // A branch may need keys already evicted. Only the sinks are guaranteed.
    prefix = Math.min(prefix,plan.sinks);
  }
  const compactor=plan?.kvCompaction && weights.graph.stream.compact;
  const rebuild=compactor && compactor.prepareMask(promptIds,tokenizer,ranges,prefix);
  if(compactor && (prefix<cached.length || !prefix || rebuild)){
    // Rebuild a branch from immutable sinks if earlier positions were evicted.
    if(compactor.dropped)prefix=Math.min(prefix,compactor.sinkTokens);
    compactor.reset();
  }
  let retireMs=null;
  if (prefix !== cached.length) {
    if (compacted && plan && prefix>= (weights.stableTokens ?? 0)) {
      retireMs=await weights.graph.stream.retireSuffix(prefix,cached.length);
    }
    weights.graph.kvCache.truncate(prefix);
    weights.nanoEvaluatedTokens = cached.slice(0, prefix);
  }
  if (plan) weights.graph.kvCache.mapThrough(Math.min(context,promptIds.length+maxTokens)-(compactor?.dropped??0));
  const reusedTokens = prefix;
  let position = prefix;
  let logits;
  let decodeProfile,eosTrace;
  const burstMetrics = [];
  const burstSize = weights.plan ? (requestedBurst ?? weights.burstSize ?? 4) : 1;
  if (![1, 4, 8].includes(burstSize)) throw new Error("Nano burst size must be 1, 4 or 8.");
  let pendingBurst = [];
  const run = async (tokenId, skipOutputs = false, profileDecode = false, isDecode = false) => {
    signal?.throwIfAborted();
    const result = await weights.executeGraph(graph, { tokenId, position: position++ }, { signal, readbackArgmax: !skipOutputs, skipOutputs, profileDecode });
    if (result.profile) decodeProfile = result.profile;
    if (isDecode) burstMetrics.push(result.metrics);
    (weights.nanoEvaluatedTokens ??= []).push(tokenId);
    try {
      if (skipOutputs) return undefined;
      if (!Number.isSafeInteger(result.tokenId)) throw new Error("Graph did not return a valid token ID.");
      return result.tokenId;
    } finally { result.dispose(); }
  };
  const pending = promptIds.slice(prefix);
  // Group a bounded number of known prompt tokens by graph operation. Every
  // token has independent activations and a fixed position; KV appends for a
  // layer precede its causal attention dispatches. This amortizes submission
  // and readback, while retaining the existing single-token compute kernels.
  const canGroupPrefill = !weights.streamDecode && weights.plan &&
    graph.nodes.every((node) => !node.windowSize) &&
    graph.nodes.every((node) => node.inputs.every((id) => graph.nodes.some((other) => other.id === id)));
  let prefillBatchSize;
  if (weights.streamDecode) {
    prefillBatchSize = weights.prefillBatchSize ?? 32;
    const total = promptIds.length;
    onPrefill(prefix, total);
    weights.nanoEvaluatedTokens ??= [];
    const plan = await weights.graph.prepareStream();
    // Stream two large blocks at a time. The next block is submitted
    // while the first is running. Only the last prompt token is read back.
    const queueDepth = prefillBatchSize>=256 ? 2 : 3;
    const inFlight = [];
    let finished = false;
    for (let start = 0; start < pending.length - 1;) {
      // Keep work queued while bounding cancellation latency and driver memory.
      if (inFlight.length === queueDepth) await inFlight.shift();
      let size=Math.min(prefillBatchSize,pending.length-1-start);
      const left=pending.length-1-start-size;
      // Avoid seeding from only one or two rows at a chunk boundary.
      if(compactor?.scores && compactor.seedPrefill && prefillBatchSize>=16 && left>0 && left<16)size-=16-left;
      const chunk = pending.slice(start,start+size);
      start+=size;
      const end = position + chunk.length;
      const done = plan.prefill(chunk, position, signal, end===total-1);
      inFlight.push(done.then(() => {
        if (!finished && !signal?.aborted) onPrefill(end, total);
      }, () => { /* Device loss also rejects the final readback. */ }));
      weights.nanoEvaluatedTokens.push(...chunk);
      position = end;
    }
    const last = pending.at(-1);
    const result = await plan.run(last, position++, 1, signal, false, constraint);
    finished = true;
    onPrefill(total, total);
    logits = result.tokenIds[0];
    eosTrace=result.eosTrace;
    weights.nanoEvaluatedTokens.push(last);
  } else if (canGroupPrefill && pending.length > 1) {
    const groupSize = 8;
    for (let start = 0; start < pending.length; start += groupSize) {
      signal?.throwIfAborted();
      const tokens = pending.slice(start, start + groupSize);
      const finalGroup = start + tokens.length === pending.length;
      const ids = new Set(graph.nodes.map((node) => node.id));
      const groupedNodes = [];
      for (const node of graph.nodes) {
        for (let index = 0; index < tokens.length; index++) {
          const isLast = finalGroup && index === tokens.length - 1;
          if (graph.outputs.includes(node.id) && !isLast) continue;
          groupedNodes.push({ ...node, id: `${node.id}@${index}`,
            inputs: node.inputs.map((id) => ids.has(id) ? `${id}@${index}` : id),
            prefillTokenId: tokens[index], prefillPosition: position + index });
        }
      }
      const groupedGraph = { ...graph, nodes: groupedNodes, outputs: graph.outputs.map((id) => `${id}@${tokens.length - 1}`) };
      const result = await weights.executeGraph(groupedGraph, { tokenId: tokens[0], position },
        { signal, readbackArgmax: finalGroup, skipOutputs: !finalGroup });
      try {
        if (finalGroup) logits = result.tokenId;
        (weights.nanoEvaluatedTokens ??= []).push(...tokens);
        position += tokens.length;
      } finally { result.dispose(); }
    }
  } else {
    for (let i = 0; i < pending.length; i++) logits = await run(pending[i], i + 1 < pending.length);
  }
  const stream = weights.streamDecode ? await weights.graph.prepareStream() : null;
  let jsonEnd=constraint?.accept(logits);
  const generated = [];
  let emitted = "";
  let stopReason = "max_tokens";
  let lastStopTokenId = null;
  const stopStrings = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
  for (let i = 0; i < maxTokens; i++) {
    signal?.throwIfAborted();
    const tokenId = logits;
    if (tokenId < 0) throw new Error("Logits contain no selectable token.");
    if (tokenId === eosTokenId || stopStrings.includes(tokenizer.tokens[tokenId])) {
      stopReason = tokenId === eosTokenId ? "eos" : "special_token";
      lastStopTokenId = tokenId;
      break;
    }
    const complete=jsonEnd && !pendingBurst.length;
    generated.push(tokenId);
    let decoded;
    try { decoded = tokenizer.decode(generated); } catch (error) {
      if (!(error instanceof TypeError)) throw error;
    }
    if (decoded !== undefined && decoded.startsWith(emitted)) {
      const stopAt = stopStrings.map((value) => decoded.indexOf(value)).filter((index) => index >= 0).sort((a, b) => a - b)[0];
      let end = stopAt ?? decoded.length;
      if (stopAt === undefined) {
        for (const stop of stopStrings) for (let length = 1; length < stop.length; length++) {
          if (decoded.endsWith(stop.slice(0, length))) end = Math.min(end, decoded.length - length);
        }
      }
      const text = decoded.slice(emitted.length, end);
      emitted = decoded.slice(0, end);
      onToken({ tokenId, text, count: generated.length });
      if (!constraint && repeatedParagraph(emitted)) { stopReason = "repeated_paragraph"; break; }
      if (stopAt !== undefined) { stopReason = "stop_string"; lastStopTokenId = tokenId; break; }
    } else {
      onToken({ tokenId, text: "", count: generated.length });
    }
    if (complete) { stopReason="json_complete"; break; }
    if (i + 1 < maxTokens) {
      if (pendingBurst.length) {
        logits = pendingBurst.shift();
      } else if (!stream && burstSize === 1) {
        logits = await run(tokenId, false, Boolean(weights.profileDecode && i === 0), true);
      } else {
        signal?.throwIfAborted();
        let length = Math.min(burstSize, maxTokens - i - 1, context - position);
        if(compactor)length=Math.min(length,compactor.limit(position));
        if (length <= 0) throw Error("Prompt exceeded the model context length.");
        const result = stream ? await stream.run(tokenId, position, length, signal, true, constraint) : await weights.executeGraph(graph, { tokenId, position }, { signal, readbackArgmax: true, burstLength: length });
        try {
          burstMetrics.push(result.metrics);
          const ids = result.tokenIds;
          const stop = constraint ? ids.findIndex(id=>constraint.accept(id))
            : ids.findIndex((id) => id === eosTokenId || stopStrings.includes(tokenizer.tokens[id]));
          jsonEnd=!!constraint && stop>=0;
          const accepted = stop < 0 ? ids.length : stop + 1;
          if(eosTrace)eosTrace.push(...result.eosTrace.slice(0,accepted));
          if (accepted < ids.length) {
            weights.graph.kvCache.truncate(position + accepted);
            if(compactor){
              // Retire speculative masses. Next prompt tail reseeds the scores.
              compactor.clear=true;
              result.metrics.globalPos=position+accepted;
              result.metrics.activeKvLen=result.metrics.globalPos-compactor.dropped;
            }
          }
          (weights.nanoEvaluatedTokens ??= []).push(tokenId, ...ids.slice(0, accepted - 1));
          position += accepted;
          pendingBurst = ids.slice(0, accepted);
          logits = pendingBurst.shift();
        } finally { result.dispose(); }
      }
    }
  }
  // A length stop leaves the last sampled ID unevaluated. Keep it in the
  // transcript only; prefix matching will evaluate it on the next turn.
  const json=constraint?.finish(emitted);
  let retain = !!constraint || stopReason === "eos" && tokenizer.decode(generated) === emitted;
  if (weights.streamDecode && stopReason === "max_tokens") {
    try { retain = tokenizer.decode(generated) === emitted; }
    catch (error) { if (!(error instanceof TypeError)) throw error; }
  }
  if (retain) {
    weights.nanoConversation = { prompt, promptIds, text: emitted, tokenIds: [...generated] };
  } else {
    weights.nanoConversation = null;
  }
  return { json, eosTrace, retireMs, text: emitted, tokenIds: generated, decodedTokens: generated.map((id) => tokenizer.tokens[id]), lastStopTokenId, stopReason, promptTokenCount: promptIds.length, reusedTokens, decodeProfile, prefillBatchSize, burstSize, burstMetrics };
}
