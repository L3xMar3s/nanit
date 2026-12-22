import { fetchShader } from "./nano-shaders.js";
const NANO_ATTENTION_WGSL_URL = "./nano-attention.wgsl";

/** Grouped-query attention over GPU-resident keys and values for a single decode step. */
export class NanoAttentionKernel {
  static async create(device) {
    const source = await (await fetchShader(NANO_ATTENTION_WGSL_URL)).text();
    const module = device.createShaderModule({ code: source });
    const pipelines = {
      scores: device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoAttentionScores" } }),
      softmax: device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoAttentionSoftmax" } }),
      values: device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoAttentionValues" } }),
    };
    return new NanoAttentionKernel(device, pipelines);
  }

  constructor(device, pipelines) { this.device = device; this.pipelines = pipelines; }

  createScratch(queryHeads, contextLength) {
    const bytes = queryHeads * contextLength * 4;
    return {
      scores: this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE }),
      probabilities: this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE }),
      dispose() { this.scores.destroy(); this.probabilities.destroy(); },
    };
  }

  encode(encoder, { query, keys, values, output, scores, probabilities, queryHeads, kvHeads, headSize, contextLength, cacheCapacity = contextLength, startPosition = 0 }) {
    if (![queryHeads, kvHeads, headSize, contextLength].every((value) => Number.isSafeInteger(value) && value > 0) || queryHeads % kvHeads !== 0) {
      throw new Error("Attention dimensions must be positive integers and query heads must be divisible by KV heads.");
    }
    if (!Number.isSafeInteger(cacheCapacity) || cacheCapacity < contextLength || !Number.isSafeInteger(startPosition) || startPosition < 0 || startPosition >= cacheCapacity) {
      throw new Error("Attention KV-cache range is invalid.");
    }
    const params = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(params, 0, new Uint32Array([queryHeads, kvHeads, headSize, contextLength, cacheCapacity, startPosition, 0, 0]));
    const shared = [query, keys, values, scores, probabilities, output, params];
    const usedBindings = { scores: [0, 1, 3, 6], softmax: [3, 4, 6], values: [2, 4, 5, 6] };
    const bindGroups = Object.fromEntries(Object.entries(this.pipelines).map(([name, pipeline]) => [name,
      this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: usedBindings[name].map((binding) => ({ binding, resource: { buffer: shared[binding] } })) }),
    ]));
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.scores); pass.setBindGroup(0, bindGroups.scores);
    pass.dispatchWorkgroups(queryHeads, Math.min(contextLength, 256), Math.ceil(contextLength / 256));
    pass.setPipeline(this.pipelines.softmax); pass.setBindGroup(0, bindGroups.softmax); pass.dispatchWorkgroups(queryHeads);
    pass.setPipeline(this.pipelines.values); pass.setBindGroup(0, bindGroups.values); pass.dispatchWorkgroups(queryHeads);
    pass.end();
    return params;
  }
}
