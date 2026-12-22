import { fetchShader } from "./nano-shaders.js";
const batchPipelines = new WeakMap();

export const NANO_A4B128_BLOCK_VALUES = 128;
export const NANO_A4B128_BLOCK_BYTES = 68;
const NANO_A4B128_WGSL_URL = "./nano-a4b128.wgsl";

function roundToEven(value) {
  const floor = Math.floor(value);
  const fraction = value - floor;
  if (fraction < 0.5) return floor;
  if (fraction > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function quantizeA4B128(values) {
  const blocks = Math.ceil(values.length / NANO_A4B128_BLOCK_VALUES);
  const output = new Uint8Array(blocks * NANO_A4B128_BLOCK_BYTES);
  const view = new DataView(output.buffer);
  for (let block = 0; block < blocks; block++) {
    const start = block * NANO_A4B128_BLOCK_VALUES;
    const count = Math.min(NANO_A4B128_BLOCK_VALUES, values.length - start);
    let low = Infinity;
    let high = -Infinity;
    for (let i = 0; i < count; i++) {
      low = Math.min(low, values[start + i]);
      high = Math.max(high, values[start + i]);
    }
    const scale = high > low ? (high - low) / 15 : low < 0 ? -low / 15 : high > 0 ? high / 15 : 1;
    const zeroPoint = high > low ? Math.max(0, Math.min(15, roundToEven(-low / scale))) : low < 0 ? 15 : 0;
    const offset = block * NANO_A4B128_BLOCK_BYTES;
    view.setFloat16(offset, scale, true);
    output[offset + 2] = zeroPoint;
    for (let i = 0; i < NANO_A4B128_BLOCK_VALUES; i++) {
      const value = i < count ? values[start + i] : 0;
      const quantized = Math.max(0, Math.min(15, roundToEven(value / scale + zeroPoint)));
      output[offset + 4 + (i >> 1)] |= quantized << ((i & 1) * 4);
    }
  }
  return output;
}

export function dequantizeA4B128(encoded, count) {
  const output = new Float32Array(count);
  const view = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);
  for (let i = 0; i < count; i++) {
    const block = Math.floor(i / NANO_A4B128_BLOCK_VALUES);
    const within = i % NANO_A4B128_BLOCK_VALUES;
    const offset = block * NANO_A4B128_BLOCK_BYTES;
    const nibble = (encoded[offset + 4 + (within >> 1)] >> ((within & 1) * 4)) & 15;
    output[i] = (nibble - encoded[offset + 2]) * view.getFloat16(offset, true);
  }
  return output;
}

export function a4b128MatVecCpu(encodedWeights, input, rows, columns) {
  if (input.length !== columns || encodedWeights.length !== rows * Math.ceil(columns / 128) * NANO_A4B128_BLOCK_BYTES) {
    throw new Error("A4B128 matrix dimensions do not match the provided buffers.");
  }
  const output = new Float32Array(rows);
  const view = new DataView(encodedWeights.buffer, encodedWeights.byteOffset, encodedWeights.byteLength);
  const blocksPerRow = Math.ceil(columns / 128);
  for (let row = 0; row < rows; row++) {
    let sum = 0;
    for (let col = 0; col < columns; col++) {
      const blockOffset = (row * blocksPerRow + Math.floor(col / 128)) * NANO_A4B128_BLOCK_BYTES;
      const within = col % 128;
      const q = (encodedWeights[blockOffset + 4 + (within >> 1)] >> ((within & 1) * 4)) & 15;
      sum += (q - encodedWeights[blockOffset + 2]) * view.getFloat16(blockOffset, true) * input[col];
    }
    output[row] = sum;
  }
  return output;
}

/**
 * Persistent GPU projection for a row-major A4B128 tensor.
 * The weight buffer and compute pipeline are created once. Call encode() with
 * GPU-resident activations so projections can be chained without CPU readback.
 */
export class A4B128GpuMatVec {
  static async create(device, encodedWeights, rows, columns) {
    const kernel = await A4B128MatVecKernel.create(device);
    return kernel.createProjection(encodedWeights, rows, columns);
  }

  static fromKernel(kernel, encodedWeights, rows, columns) {
    if (!Number.isSafeInteger(rows) || rows <= 0 || !Number.isSafeInteger(columns) || columns <= 0 || columns % NANO_A4B128_BLOCK_VALUES !== 0) {
      throw new Error("A4B128 projection requires positive dimensions and columns divisible by 128.");
    }
    const expectedBytes = rows * (columns / NANO_A4B128_BLOCK_VALUES) * NANO_A4B128_BLOCK_BYTES;
    if (encodedWeights.byteLength !== expectedBytes) throw new Error("A4B128 weight buffer size does not match the matrix dimensions.");

    const { device, pipeline } = kernel;
    const weightBuffer = device.createBuffer({
      size: Math.ceil(encodedWeights.byteLength / 16) * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(weightBuffer, 0, encodedWeights);
    const paramsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([rows, columns, columns / NANO_A4B128_BLOCK_VALUES, 0]));
    return new A4B128GpuMatVec(device, rows, columns, pipeline, weightBuffer, paramsBuffer);
  }

  static fromBF16Kernel(kernel, encodedWeights, rows, columns) {
    if (!Number.isSafeInteger(rows) || rows <= 0 || !Number.isSafeInteger(columns) || columns <= 0 || columns % 2 !== 0) {
      throw new Error("BF16 projection requires positive dimensions and an even column count.");
    }
    if (encodedWeights.byteLength !== rows * columns * 2) throw new Error("BF16 weight buffer size does not match the matrix dimensions.");
    const { device, pipeline } = kernel;
    const weightBuffer = device.createBuffer({ size: Math.ceil(encodedWeights.byteLength / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(weightBuffer, 0, encodedWeights);
    const paramsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([rows, columns, 0, 0]));
    return new A4B128GpuMatVec(device, rows, columns, pipeline, weightBuffer, paramsBuffer);
  }

  constructor(device, rows, columns, pipeline, weightBuffer, paramsBuffer) {
    this.device = device;
    this.rows = rows;
    this.columns = columns;
    this.pipeline = pipeline;
    this.weightBuffer = weightBuffer;
    this.paramsBuffer = paramsBuffer;
    this.disposed = false;
  }

  encode(commandEncoder, inputBuffer, outputBuffer) {
    if (this.disposed) throw new Error("A4B128 projection has been disposed.");
    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.weightBuffer } },
        { binding: 1, resource: { buffer: inputBuffer } },
        { binding: 2, resource: { buffer: outputBuffer } },
        { binding: 3, resource: { buffer: this.paramsBuffer } },
      ],
    });
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.min(this.rows, 65535), Math.ceil(this.rows / 65535));
    pass.end();
  }

  async encodeBatch(commandEncoder, inputBuffer, outputBuffer, count) {
    if (this.disposed) throw new Error("A4B128 projection has been disposed.");
    let pipelinePromise = batchPipelines.get(this.device);
    if (!pipelinePromise) {
      pipelinePromise = (async () => {
        const response = await fetchShader(NANO_A4B128_WGSL_URL);
        if (!response.ok) throw new Error(`Could not load batched A4B128 shader: ${response.status}`);
        const module = this.device.createShaderModule({ code: await response.text() });
        return this.device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoA4B128BatchedMatVec" } });
      })();
      batchPipelines.set(this.device, pipelinePromise);
    }
    const batchPipeline = await pipelinePromise;
    const group = this.device.createBindGroup({ layout: batchPipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.weightBuffer } },
      { binding: 1, resource: { buffer: inputBuffer } },
      { binding: 2, resource: { buffer: outputBuffer } },
      { binding: 3, resource: { buffer: this.paramsBuffer } },
    ] });
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(batchPipeline); pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.min(this.rows, 65535), Math.ceil(this.rows / 65535), count);
    pass.end();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.weightBuffer.destroy();
    this.paramsBuffer.destroy();
  }
}

/** Reconstruct one compressed embedding row directly on the GPU. */
export class A4B128VectorKernel {
  static async create(device) {
    if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser.");
    const shader = await (await fetchShader(NANO_A4B128_WGSL_URL)).text();
    const module = device.createShaderModule({ code: shader });
    const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "nanoA4B128DequantizeVector" } });
    return new A4B128VectorKernel(device, pipeline);
  }

  constructor(device, pipeline) { this.device = device; this.pipeline = pipeline; }

  encode(commandEncoder, encodedBuffer, outputBuffer, length) {
    const paramsBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([length, Math.ceil(length / NANO_A4B128_BLOCK_VALUES), 0, 0]));
    const bindGroup = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(1), entries: [
      { binding: 0, resource: { buffer: encodedBuffer } }, { binding: 1, resource: { buffer: outputBuffer } }, { binding: 2, resource: { buffer: paramsBuffer } },
    ] });
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(this.pipeline); pass.setBindGroup(1, bindGroup); pass.dispatchWorkgroups(Math.ceil(length / 128)); pass.end();
    return paramsBuffer;
  }
}

/** Compile the shared A4B128 pipeline once and create persistent projections for many layers. */
export class A4B128MatVecKernel {
  static async create(device) {
    if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser.");
    const shader = await (await fetchShader(NANO_A4B128_WGSL_URL)).text();
    const module = device.createShaderModule({ code: shader });
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "nanoA4B128MatVec" },
    });
    return new A4B128MatVecKernel(device, pipeline);
  }

  constructor(device, pipeline) {
    this.device = device;
    this.pipeline = pipeline;
  }

  createProjection(encodedWeights, rows, columns) {
    return A4B128GpuMatVec.fromKernel(this, encodedWeights, rows, columns);
  }
}

export class BF16MatVecKernel {
  static async create(device) {
    if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser.");
    const shader = await (await fetchShader(NANO_A4B128_WGSL_URL)).text();
    const module = device.createShaderModule({ code: shader });
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "nanoBF16MatVec" },
    });
    return new BF16MatVecKernel(device, pipeline);
  }

  constructor(device, pipeline) {
    this.device = device;
    this.pipeline = pipeline;
  }

  createProjection(encodedWeights, rows, columns) {
    return A4B128GpuMatVec.fromBF16Kernel(this, encodedWeights, rows, columns);
  }
}

export async function createA4B128MatVec(device, encodedWeights, input, rows, columns) {
  if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser.");
  if (columns % NANO_A4B128_BLOCK_VALUES !== 0) throw new Error("A4B128 matrix-vector kernel currently requires columns divisible by 128.");
  const projection = await A4B128GpuMatVec.create(device, encodedWeights, rows, columns);
  const inputBuffer = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const outputBuffer = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readbackBuffer = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inputBuffer, 0, input);
  const encoder = device.createCommandEncoder();
  projection.encode(encoder, inputBuffer, outputBuffer);
  encoder.copyBufferToBuffer(outputBuffer, 0, readbackBuffer, 0, rows * 4);
  device.queue.submit([encoder.finish()]);
  await readbackBuffer.mapAsync(GPUMapMode.READ);
  const result = new Float32Array(readbackBuffer.getMappedRange().slice(0));
  readbackBuffer.unmap();
  for (const buffer of [inputBuffer, outputBuffer, readbackBuffer]) buffer.destroy();
  projection.dispose();
  return result;
}
