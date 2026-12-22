import { fetchShader } from "./nano-shaders.js";
const NANO_GPU_VECTOR_OPS_WGSL_URL = "./nano-gpu-vector-ops.wgsl";

/** WGSL vector primitives for manifest-defined transformer graphs. */
export class NanoGpuVectorOps {
  static async create(device) {
    const source = await (await fetchShader(NANO_GPU_VECTOR_OPS_WGSL_URL)).text();
    const module = device.createShaderModule({ code: source });
    const rms = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoRmsNorm" } });
    const add = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoResidualAdd" } });
    const geluMultiply = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoGeluMultiply" } });
    const siluMultiply = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoSiluMultiply" } });
    return new NanoGpuVectorOps(device, { rms, add, geluMultiply, siluMultiply });
  }

  constructor(device, pipelines) {
    this.device = device;
    this.pipelines = pipelines;
  }

  encodeRmsNorm(encoder, input, weights, output, length, epsilon, weightOffset = 0, heads = 1) {
    const uniform = this.#params(length, epsilon, weightOffset);
    const bindGroup = this.device.createBindGroup({ layout: this.pipelines.rms.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: weights } },
      { binding: 2, resource: { buffer: output } },
      { binding: 3, resource: { buffer: uniform } },
    ] });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.rms); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(1, 1, heads); pass.end();
    return uniform;
  }

  encodeResidualAdd(encoder, left, right, output, length) {
    return this.#encodeElementwise(encoder, this.pipelines.add, left, right, output, length);
  }

  encodeGeluMultiply(encoder, gate, up, output, length) {
    return this.#encodeElementwise(encoder, this.pipelines.geluMultiply, gate, up, output, length);
  }

  encodeSiluMultiply(encoder, gate, up, output, length) {
    return this.#encodeElementwise(encoder, this.pipelines.siluMultiply, gate, up, output, length);
  }

  #encodeElementwise(encoder, pipeline, left, right, output, length) {
    const uniform = this.#params(length, 0, 0);
    const bindGroup = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [
      { binding: 0, resource: { buffer: left } },
      { binding: 1, resource: { buffer: right } },
      { binding: 2, resource: { buffer: output } },
      { binding: 3, resource: { buffer: uniform } },
    ] });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(1, bindGroup); pass.dispatchWorkgroups(Math.ceil(length / 256)); pass.end();
    return uniform;
  }

  #params(length, epsilon, offset) {
    const buffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buffer, 0, new Uint32Array([length, new Uint32Array(new Float32Array([epsilon]).buffer)[0], offset, 0]));
    return buffer;
  }
}
