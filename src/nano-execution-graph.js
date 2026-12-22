import { fetchShader } from "./nano-shaders.js";
import { NanoStream } from "./nano-stream.js";
import { NanoGpuKvCache } from "./nano-kv-cache.js";

const OUTPUT_USAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

/** Execute an operator graph supplied by the Nano manifest without model-size constants. */
export class NanoExecutionGraph {
  constructor(weightStore) {
    this.weights = weightStore;
    this.device = weightStore.device;
    this.kvCache = new NanoGpuKvCache(this.device, weightStore.config.contextLength);
  }

  async execute(graph, inputs = {}, { signal, readbackArgmax = false, skipOutputs = false, profileDecode = false, burstLength = 1 } = {}) {
    if (!graph || graph.schema !== "friday-nano-graph-v1" || !Array.isArray(graph.nodes) || !Array.isArray(graph.outputs)) {
      throw new Error("Nano manifest has no supported execution graph.");
    }
    if (![1, 4, 8].includes(burstLength) && !(Number.isSafeInteger(burstLength) && burstLength > 0 && burstLength < 8)) throw new Error("Invalid Nano burst length.");
    if (burstLength > 1 && (!readbackArgmax || skipOutputs || profileDecode)) throw new Error("Burst execution requires greedy argmax without profiling.");
    const baseInputs = inputs;
    let values;
    let chainedToken;
    let burstBuffer;
    const owned = new Set();
    const cleanupResources = [];
    // Each graph step finishes before the next, so intermediate node outputs
    // can share storage across the burst without changing command ordering.
    const burstOutputs = new Map();
    const burstScratch = new Map();
    const allocateNode = (id, length) => {
      if (burstLength === 1) return this.#allocate(length);
      let buffer = burstOutputs.get(id);
      if (!buffer) { buffer = this.#allocate(length); burstOutputs.set(id, buffer); }
      if (buffer.size !== length * 4) throw new Error(`Nano burst output size changed: ${id}`);
      return buffer;
    };
    const encoder = this.device.createCommandEncoder({ label: "Nanit execution graph" });
    if (readbackArgmax) {
      burstBuffer = this.device.createBuffer({ size: burstLength * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      owned.add(burstBuffer);
      if (burstLength > 1) {
        chainedToken = this.device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        owned.add(chainedToken);
        this.device.queue.writeBuffer(chainedToken, 0, new Uint32Array([baseInputs.tokenId]));
      }
    }
    let encoderFinished = false;
    let readback;
    let selectedToken;
    let queries, queryResolve, queryReadback;
    let encodeMs = 0, mapWaitMs = 0;
    const profiledNodes = [];
    const queryCount = 2 + graph.nodes.length * 2;
    const queryBytes = queryCount * 8;
    const profile = profileDecode ? { submitCount: 0, mapCount: 0, mapBytes: [], cpuGraphMs: 0, cpuMatvecMs: 0, cpuLmHeadMs: 0, mapWaitMs: 0 } : null;
    const started = performance.now();
    const queue = this.device.queue;
    const originalSubmit = queue.submit;
    const bufferPrototype = GPUBuffer.prototype;
    const originalMapAsync = bufferPrototype.mapAsync;
    if (profile) {
      queue.submit = function (...args) { profile.submitCount++; return originalSubmit.apply(this, args); };
      bufferPrototype.mapAsync = function (...args) {
        profile.mapCount++;
        profile.mapBytes.push(args[2] ?? (this.size - (args[1] ?? 0)));
        return originalMapAsync.apply(this, args);
      };
    }
    try {
      if (profile && this.device.features.has("timestamp-query")) {
        queries = this.device.createQuerySet({ type: "timestamp", count: queryCount });
        queryResolve = this.device.createBuffer({ size: queryBytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        queryReadback = this.device.createBuffer({ size: queryBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      const mark = (index) => {
        if (!queries) return;
        const pass = encoder.beginComputePass({ timestampWrites: { querySet: queries, beginningOfPassWriteIndex: index } });
        pass.end();
      };
      mark(0);
      for (let step = 0; step < burstLength; step++) {
      inputs = { ...baseInputs, position: baseInputs.position + step, tokenBuffer: chainedToken };
      values = new Map(Object.entries(inputs));
      const processedBatchNodes = new Set();
      for (const [nodeIndex, node] of graph.nodes.entries()) {
        if (processedBatchNodes.has(node.id)) continue;
        if (skipOutputs && graph.outputs.includes(node.id)) continue;
        if (signal?.aborted) throw new DOMException("Nano graph execution cancelled.", "AbortError");
        if (typeof node.id !== "string" || typeof node.op !== "string" || !Array.isArray(node.inputs)) {
          throw new Error("Nano graph contains a malformed node.");
        }
        if (queries) mark(2 + nodeIndex * 2);
        const args = node.inputs.map((id) => {
          const value = values.get(id);
          if (value === undefined || value === null) throw new Error(`Nano graph input is unavailable: ${id}`);
          return value;
        });
        let output;
        if (node.op === "matvec") {
          const matvecStart = performance.now();
          const projection = await this.weights.projection(node.weight);
          // Grouped prefill nodes are adjacent and have independent inputs.
          // Pack activations, dispatch one z dimension for the whole group,
          // then scatter results back to the existing graph buffers.
          const siblings = [];
          if (node.prefillTokenId !== undefined && node.id.endsWith("@0") &&
              this.weights.model.findTensor(node.weight).encoding === "NANO_A4B128") {
            const base = node.id.slice(0, -2);
            for (let i = nodeIndex; i < graph.nodes.length; i++) {
              const candidate = graph.nodes[i];
              if (candidate.id !== `${base}@${siblings.length}` || candidate.op !== "matvec" || candidate.weight !== node.weight) break;
              siblings.push(candidate);
            }
          }
          if (siblings.length > 1) {
            const packedInput = this.device.createBuffer({ size: siblings.length * projection.columns * 4, usage: OUTPUT_USAGE });
            const packedOutput = this.device.createBuffer({ size: siblings.length * projection.rows * 4, usage: OUTPUT_USAGE });
            owned.add(packedInput); owned.add(packedOutput);
            for (const [index, sibling] of siblings.entries()) {
              const input = values.get(sibling.inputs[0]);
              if (!input) throw new Error(`Nano batched projection input unavailable: ${sibling.inputs[0]}`);
              encoder.copyBufferToBuffer(input, 0, packedInput, index * projection.columns * 4, projection.columns * 4);
            }
            await projection.encodeBatch(encoder, packedInput, packedOutput, siblings.length);
            for (const [index, sibling] of siblings.entries()) {
              const result = allocateNode(sibling.id, projection.rows);
              owned.add(result); values.set(sibling.id, result); processedBatchNodes.add(sibling.id);
              encoder.copyBufferToBuffer(packedOutput, index * projection.rows * 4, result, 0, projection.rows * 4);
            }
            continue;
          }
          output = allocateNode(node.id, projection.rows);
          projection.encode(encoder, args[0], output);
          if (profile) {
            const elapsed = performance.now() - matvecStart;
            if (graph.outputs.includes(node.id)) profile.cpuLmHeadMs += elapsed;
            else profile.cpuMatvecMs += elapsed;
          }
        } else if (node.op === "embedding") {
          if (!Number.isSafeInteger(inputs.tokenId)) throw new Error("Embedding graph node requires inputs.tokenId.");
          const result = await this.weights.encodeEmbeddingRow(encoder, node.prefillTokenId ?? inputs.tokenId, node.role || "token_embedding", inputs.tokenBuffer);
          output = result.buffer;
          cleanupResources.push(() => result.dispose());
        } else if (node.op === "rms_norm") {
          // Per-head RMS repeats one learned vector across the entire projection.
          const length = node.headSize ? args[0].size / 4 : node.length ?? this.weights.model.findTensor(node.weight).elements;
          if (node.headSize && length % node.headSize) throw Error("Invalid RMS head width");
          output = allocateNode(node.id, length);
          cleanupResources.push(this.weights.ops.encodeRmsNorm(encoder, args[0], await this.weights.vector(node.weight), output,
            node.headSize ?? length, node.epsilon, node.weightOffset || 0, node.headSize ? length / node.headSize : 1));
        } else if (node.op === "add") {
          const length = node.length ?? Math.floor(args[0].size / 4);
          output = allocateNode(node.id, length);
          cleanupResources.push(this.weights.ops.encodeResidualAdd(encoder, args[0], args[1], output, length));
        } else if (node.op === "gelu_multiply") {
          const length = node.length ?? Math.floor(args[0].size / 4);
          output = allocateNode(node.id, length);
          cleanupResources.push(this.weights.ops.encodeGeluMultiply(encoder, args[0], args[1], output, length));
        } else if (node.op === "silu_multiply") {
          const length = node.length ?? Math.floor(args[0].size / 4);
          output = allocateNode(node.id, length);
          cleanupResources.push(this.weights.ops.encodeSiluMultiply(encoder, args[0], args[1], output, length));
        } else if (node.op === "kv_append") {
          // A raw graph probe uses FP32 and must not overwrite live packed chat KV.
          const cache = this.weights.streamDecode
            ? (this.probeCache ??= new NanoGpuKvCache(this.device, this.weights.config.contextLength))
            : this.kvCache;
          if (this.weights.streamDecode) cache.reservedTokens = Math.max(cache.reservedTokens || 0, inputs.position + 1);
          output = await cache.encodeAppend(encoder, {
            layer: node.layer,
            keyInput: args[0],
            valueInput: args[1],
            position: node.prefillPosition ?? inputs.position,
            kvHeads: node.kvHeads,
            headSize: node.headSize,
            windowSize: node.windowSize || 0,
            retired: cleanupResources,
          });
        } else if (node.op === "attention") {
          const cache = args.length === 2 ? args[1] : null;
          const keys = cache?.keys ?? args[1];
          const values = cache?.values ?? args[2];
          const { queryHeads, kvHeads, headSize } = node;
          const contextLength = cache?.contextLength ?? node.contextLength;
          const cacheCapacity = cache?.cacheCapacity ?? contextLength;
          const startPosition = cache?.startPosition ?? 0;
          output = allocateNode(node.id, queryHeads * headSize);
          let scratch = burstScratch.get(node.id);
          if (!scratch) {
            scratch = this.weights.attentionKernel.createScratch(queryHeads, contextLength + burstLength - 1);
            burstScratch.set(node.id, scratch);
            cleanupResources.push(() => scratch.dispose());
          }
          cleanupResources.push(this.weights.attentionKernel.encode(encoder, {
            query: args[0], keys, values, output,
            scores: scratch.scores, probabilities: scratch.probabilities,
            queryHeads, kvHeads: cache?.kvHeads ?? kvHeads, headSize: cache?.headSize ?? headSize,
            contextLength, cacheCapacity, startPosition,
          }));
        } else if (node.op === "rope") {
          const elements = Math.floor(args[0].size / 4);
          output = allocateNode(node.id, elements);
          cleanupResources.push(this.weights.ropeKernel.encode(encoder, args[0], output, {
            elements,
            headSize: node.headSize,
            rotaryDimensions: node.rotaryDimensions,
            position: node.position ?? node.prefillPosition ?? inputs.position,
            theta: node.theta, layout: node.layout,
          }));
        } else {
          throw new Error(`Nano graph operation is not implemented: ${node.op}`);
        }
        values.set(node.id, output);
        if (typeof output?.destroy === "function") owned.add(output);
        if (queries) {
          mark(3 + nodeIndex * 2);
          const tensor = node.weight ? this.weights.model.findTensor(node.weight) : null;
          profiledNodes.push({ index: nodeIndex, id: node.id, op: node.op, weightBytes: tensor?.encoding === "NANO_A4B128" ? tensor.payload_bytes : 0 });
        }
      }

      for (const outputId of skipOutputs ? [] : graph.outputs) {
        if (!values.has(outputId)) throw new Error(`Nano graph output is unavailable: ${outputId}`);
      }
      if (readbackArgmax) {
        if (!this.argmaxPipeline) {
          const response = await fetchShader("./nano-argmax.wgsl");
          if (!response.ok) throw new Error(`Could not load argmax shader: ${response.status}`);
          const module = this.device.createShaderModule({ code: await response.text() });
          this.argmaxPipeline = this.device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "argmax" } });
        }
        if (!selectedToken) {
          selectedToken = this.device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          owned.add(selectedToken);
        }
        const selected = selectedToken;
        const group = this.device.createBindGroup({ layout: this.argmaxPipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: values.get(graph.outputs[0]) } },
          { binding: 1, resource: { buffer: selected } },
        ] });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.argmaxPipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); pass.end();
        encoder.copyBufferToBuffer(selected, 0, burstBuffer, step * 4, 4);
        if (chainedToken && step + 1 < burstLength) encoder.copyBufferToBuffer(selected, 0, chainedToken, 0, 4);
      }
      }
      if (readbackArgmax) {
        readback = this.device.createBuffer({ size: burstLength * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        encoder.copyBufferToBuffer(burstBuffer, 0, readback, 0, burstLength * 4);
      }
      if (queries) {
        mark(1);
        encoder.resolveQuerySet(queries, 0, queryCount, queryResolve, 0);
      }
      encodeMs = performance.now() - started;
      if (profile) profile.cpuGraphMs = encodeMs;
      this.device.queue.submit([encoder.finish()]);
      encoderFinished = true;
      let tokenId, tokenIds;
      if (readback) {
        const mapStarted = performance.now();
        await readback.mapAsync(GPUMapMode.READ);
        mapWaitMs = performance.now() - mapStarted;
        if (profile) profile.mapWaitMs = mapWaitMs;
        tokenIds = Array.from(new Uint32Array(readback.getMappedRange().slice(0)));
        tokenId = tokenIds[0];
        readback.unmap(); readback.destroy(); readback = undefined;
      } else await this.device.queue.onSubmittedWorkDone();
      if (queries) {
        // Profiling metadata uses its own submission/readback after the measured
        // decode; it is deliberately excluded from decode submit/map counts.
        queue.submit = originalSubmit;
        bufferPrototype.mapAsync = originalMapAsync;
        const queryEncoder = this.device.createCommandEncoder({ label: "Nano profiling timestamps" });
        queryEncoder.copyBufferToBuffer(queryResolve, 0, queryReadback, 0, queryBytes);
        queue.submit([queryEncoder.finish()]);
        await queryReadback.mapAsync(GPUMapMode.READ);
        const timestamps = new BigUint64Array(queryReadback.getMappedRange());
        profile.gpuGraphMs = Number(timestamps[1] - timestamps[0]) / 1e6;
        profile.gpuOperations = profiledNodes.map(({ index, ...entry }) => ({ ...entry, ms: Number(timestamps[3 + index * 2] - timestamps[2 + index * 2]) / 1e6 }));
        profile.gpuLmHeadMs = profile.gpuOperations.filter((entry) => graph.outputs.includes(entry.id)).reduce((sum, entry) => sum + entry.ms, 0);
        profile.gpuNonLmHeadMs = profile.gpuGraphMs - profile.gpuLmHeadMs;
        queryReadback.unmap();
      } else if (profile) profile.gpuTimestampsAvailable = false;
      const outputs = Object.fromEntries((skipOutputs ? [] : graph.outputs).map((id) => [id, values.get(id)]));
      this.#cleanup(cleanupResources);
      return {
        outputs,
        tokenId,
        tokenIds,
        metrics: readbackArgmax ? { burstLength, encodeMs, mapWaitMs, submits: 1, maps: 1, bytes: burstLength * 4 } : null,
        profile,
        dispose() { for (const buffer of owned) buffer.destroy(); },
      };
    } catch (error) {
      if (!encoderFinished) {
        try { encoder.finish(); } catch { /* The encoder may already be invalid after an earlier failure. */ }
      }
      for (const buffer of owned) buffer.destroy();
      readback?.destroy();
      this.#cleanup(cleanupResources);
      this.reset();
      throw error;
    } finally {
      if (profile) { queue.submit = originalSubmit; bufferPrototype.mapAsync = originalMapAsync; }
      queries?.destroy(); queryResolve?.destroy(); queryReadback?.destroy();
    }
  }

  async prepareStream() {
    if (this.stream) return this.stream;
    const plan = new NanoStream(this.weights);
    try {
      await plan.prepare();
      this.stream = plan;
      return plan;
    } catch (error) {
      plan.dispose();
      throw error;
    }
  }

  reset() {
    this.stream?.dispose();
    this.stream = undefined;
    this.probeCache?.reset();
    this.kvCache.reset();
  }

  #allocate(length) {
    if (!Number.isSafeInteger(length) || length <= 0) throw new Error("Nano graph node has an invalid output length.");
    return this.device.createBuffer({ size: length * 4, usage: OUTPUT_USAGE });
  }

  #cleanup(resources) {
    for (const resource of resources) {
      if (typeof resource === "function") resource();
      else resource?.destroy?.();
    }
  }
}
