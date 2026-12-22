import { fetchShader } from "./nano-shaders.js";
const NANO_ROPE_WGSL_URL = "./nano-rope.wgsl";

/** Apply adjacent or split-half rotary position embedding using per-model parameters. */
export class NanoRopeKernel {
  static async create(device) {
    const source = await (await fetchShader(NANO_ROPE_WGSL_URL)).text();
    const module = device.createShaderModule({ code: source });
    const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoApplyRope" } });
    return new NanoRopeKernel(device, pipeline);
  }

  constructor(device, pipeline) { this.device = device; this.pipeline = pipeline; }

  encode(encoder, input, output, { elements, headSize, rotaryDimensions, position, theta, layout }) {
    if (![elements, headSize, rotaryDimensions, position].every(Number.isSafeInteger) || elements <= 0 || headSize <= 0 ||
        rotaryDimensions <= 0 || rotaryDimensions > headSize || rotaryDimensions % 2 || position < 0 || !(theta > 0)) {
      throw new Error("RoPE parameters are invalid.");
    }
    const uniform = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const values = new ArrayBuffer(32);
    const view = new DataView(values);
    view.setUint32(0, elements, true); view.setUint32(4, headSize, true);
    view.setUint32(8, rotaryDimensions, true); view.setUint32(12, position, true);
    view.setFloat32(16, theta, true);
    view.setUint32(20, Number(layout === "neox"), true);
    this.device.queue.writeBuffer(uniform, 0, values);
    const bindGroup = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }, { binding: 2, resource: { buffer: uniform } },
    ] });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(Math.ceil(elements / 256)); pass.end();
    return uniform;
  }
}
