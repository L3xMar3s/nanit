import { fetchShader } from "./nano-shaders.js";
import { A4B128MatVecKernel, A4B128VectorKernel, BF16MatVecKernel } from "./nano-a4b128.js";
import { NanoGpuVectorOps } from "./nano-gpu-vector-ops.js";
import { NanoExecutionGraph } from "./nano-execution-graph.js";
import { NanoAttentionKernel } from "./nano-attention.js";
import { NanoRopeKernel } from "./nano-rope.js";

export function deriveNanoModelDescriptor(model) {
  const metadata = model.metadata;
  const architecture = metadata?.["general.architecture"] ?? (model.manifest.graph ? "graph" : null);
  if (typeof architecture !== "string" || !architecture) throw new Error("Nano v3 manifest is missing the GGUF architecture metadata.");
  const prefix = `${architecture}.`;
  const architectureMetadata = Object.fromEntries(Object.entries(metadata).filter(([key]) => key.startsWith(prefix)));
  const layerCount = architectureMetadata[`${architecture}.block_count`] ?? inferLayerCount(model.manifest.tensors);
  const tensors = model.manifest.tensors.map((tensor) => Object.freeze({
    name: tensor.name,
    role: tensor.role ?? inferTensorRole(tensor.name),
    dimensions: Object.freeze([...tensor.dimensions]),
    elements: tensor.elements,
    encoding: tensor.encoding,
    payloadOffset: tensor.payload_offset,
    payloadBytes: tensor.payload_bytes,
  }));
  const layers = Number.isSafeInteger(layerCount) && layerCount > 0
    ? Array.from({ length: layerCount }, (_, index) => Object.freeze({
      index,
      tensors: Object.freeze(tensors.filter((tensor) => tensor.name.startsWith(`blk.${index}.`))),
    }))
    : [];
  return Object.freeze({
    architecture,
    modelName: model.manifest.model_name,
    layerCount: layers.length,
    hiddenSize: architectureMetadata[`${architecture}.embedding_length`] ?? null,
    contextLength: model.manifest.graph?.contextLength ?? architectureMetadata[`${architecture}.context_length`] ?? null,
    architectureMetadata: Object.freeze(architectureMetadata),
    tensors: Object.freeze(tensors),
    layers: Object.freeze(layers),
    tokenizer: Object.freeze({
      model: metadata["tokenizer.ggml.model"] ?? null,
      tokens: metadata["tokenizer.ggml.tokens"] ?? null,
      scores: metadata["tokenizer.ggml.scores"] ?? null,
      merges: metadata["tokenizer.ggml.merges"] ?? null,
      bosTokenId: metadata["tokenizer.ggml.bos_token_id"] ?? null,
      eosTokenId: metadata["tokenizer.ggml.eos_token_id"] ?? null,
      chatTemplate: metadata["tokenizer.chat_template"] ?? null,
    }),
    roles: Object.freeze({
      ...Object.fromEntries(tensors.filter((tensor) => tensor.role).map((tensor) => [tensor.role, tensor.name])),
      ...(model.manifest.tensor_roles ?? {}),
      ...Object.fromEntries((model.manifest.graph?.nodes ?? [])
        .filter(n => n.op === "embedding" && n.weight)
        .map(n => [n.role ?? "token_embedding", n.weight])),
    }),
  });
}

function inferTensorRole(name) {
  if (/^(token_embd\.weight|embed_tokens\.weight|wte\.weight)$/.test(name)) return "token_embedding";
  if (/^(per_layer_token_embd\.weight|per_layer_embed_tokens\.weight)$/.test(name)) return "per_layer_token_embedding";
  if (/^(output\.weight|lm_head\.weight)$/.test(name)) return "language_model_head";
  if (/^(output_norm\.weight|norm\.weight|final_layernorm\.weight)$/.test(name)) return "final_norm";
  return null;
}

function inferLayerCount(tensors) {
  let highest = -1;
  for (const tensor of tensors) {
    const match = /^blk\.(\d+)\./.exec(tensor.name);
    if (match) highest = Math.max(highest, Number(match[1]));
  }
  return highest + 1;
}

/** Owns manifest-described compressed tensors and reusable projection pipelines. */
export class NanoGpuWeightStore {
  static async create(model, device, onProgress = () => {}, signal) {
    const config = deriveNanoModelDescriptor(model);
    const a4Kernel = await A4B128MatVecKernel.create(device);
    const embeddingKernel = await A4B128VectorKernel.create(device);
    const bf16Kernel = await BF16MatVecKernel.create(device);
    const ops = await NanoGpuVectorOps.create(device);
    const attentionKernel = await NanoAttentionKernel.create(device);
    const ropeKernel = await NanoRopeKernel.create(device);
    return new NanoGpuWeightStore(model, device, config, a4Kernel, embeddingKernel, bf16Kernel, ops, attentionKernel, ropeKernel, onProgress, signal);
  }

  constructor(model, device, config, a4Kernel, embeddingKernel, bf16Kernel, ops, attentionKernel, ropeKernel, onProgress, signal) {
    this.model = model;
    this.device = device;
    this.config = config;
    this.a4Kernel = a4Kernel;
    this.embeddingKernel = embeddingKernel;
    this.bf16Kernel = bf16Kernel;
    this.ops = ops;
    this.attentionKernel = attentionKernel;
    this.ropeKernel = ropeKernel;
    this.graph = new NanoExecutionGraph(this);
    this.onProgress = onProgress;
    this.signal = signal;
    this.projections = new Map();
    this.vectors = new Map();
    this.inFlight = new Map();
    this.residentBytes = 0;
    this.disposed = false;
  }

  async projection(name) {
    if (this.disposed) throw new Error("Nano GPU weight store has been disposed.");
    if (this.signal?.aborted) throw new DOMException("Model initialization cancelled.", "AbortError");
    if (this.projections.has(name)) return this.projections.get(name);
    if (this.inFlight.has(name)) return this.inFlight.get(name);
    const loading = this.#loadProjection(name).finally(() => this.inFlight.delete(name));
    this.inFlight.set(name, loading);
    return loading;
  }

  async #loadProjection(name) {
    const tensor = this.model.findTensor(name);
    const [columns, rows, depth = 1, batches = 1] = tensor.dimensions;
    if (depth !== 1 || batches !== 1) throw new Error(`Tensor ${name} is not a two-dimensional matrix.`);
    let projection;
    if (tensor.encoding === "NANO_A4B128") {
      const { encoded } = await this.model.readA4B128Matrix(name, this.signal);
      projection = this.a4Kernel.createProjection(encoded, rows, columns);
      this.residentBytes += encoded.byteLength;
    } else if (tensor.encoding === "GGML_30_PRESERVED") {
      const { encoded } = await this.model.readBF16Matrix(name, this.signal);
      projection = this.bf16Kernel.createProjection(encoded, rows, columns);
      this.residentBytes += encoded.byteLength;
    } else {
      throw new Error(`Tensor ${name} has no GPU matrix kernel for encoding ${tensor.encoding}.`);
    }
    this.projections.set(name, projection);
    this.onProgress({ phase: "gpu-weights", completedBytes: this.residentBytes, message: `GPU-resident compressed weights: ${name}` });
    return projection;
  }

  async vector(name) {
    if (this.vectors.has(name)) return this.vectors.get(name);
    if (this.inFlight.has(name)) return this.inFlight.get(name);
    const loading = this.#loadVector(name).finally(() => this.inFlight.delete(name));
    this.inFlight.set(name, loading);
    return loading;
  }

  async #loadVector(name) {
    if (this.signal?.aborted) throw new DOMException("Model initialization cancelled.", "AbortError");
    const { values } = await this.model.readF32Vector(name, this.signal);
    const buffer = this.device.createBuffer({ size: values.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buffer, 0, values);
    this.vectors.set(name, buffer);
    this.residentBytes += values.byteLength;
    this.onProgress({ phase: "gpu-weights", completedBytes: this.residentBytes, message: `GPU-resident vector: ${name}` });
    return buffer;
  }

  async tokenEmbedding(tokenId) {
    const tensorName = this.config.roles.token_embedding;
    if (!tensorName) throw new Error("Nano manifest does not declare the token_embedding tensor role.");
    const matrix = await this.model.readA4B128Rows(tensorName, tokenId, 1, this.signal);
    return matrix.encoded;
  }

  async perLayerTokenEmbedding(tokenId) {
    const tensorName = this.config.roles.per_layer_token_embedding;
    if (!tensorName) throw new Error("Nano manifest does not declare the per_layer_token_embedding tensor role.");
    const matrix = await this.model.readA4B128Rows(tensorName, tokenId, 1, this.signal);
    return matrix.encoded;
  }

  async encodeProjection(commandEncoder, tensorName, inputBuffer, outputBuffer) {
    const projection = await this.projection(tensorName);
    projection.encode(commandEncoder, inputBuffer, outputBuffer);
    return projection.rows;
  }

  executeGraph(graph, inputs, options) {
    return this.graph.execute(graph, inputs, options);
  }

  async encodeEmbeddingRow(commandEncoder, tokenId, role = "token_embedding", gpuTokenBuffer = null) {
    if (!Number.isSafeInteger(tokenId) || tokenId < 0) throw new Error("Token ID is invalid.");
    const tensorName = this.config.roles[role];
    if (!tensorName) throw new Error(`Nano manifest does not declare the ${role} tensor role.`);
    if ((this.plan || this.projections.has(tensorName)) && role === "token_embedding" && this.model.findTensor(tensorName).encoding === "NANO_A4B128") {
      const projection = await this.projection(tensorName);
      if (tokenId >= projection.rows) throw new Error("Token ID is outside the embedding vocabulary.");
      if (!this.tokenGatherPipeline) {
        const response = await fetchShader("./nano-token-embedding.wgsl");
        if (!response.ok) throw new Error(`Could not load token embedding shader: ${response.status}`);
        const module = this.device.createShaderModule({ code: await response.text() });
        this.tokenGatherPipeline = this.device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "gather" } });
      }
      const tokenBuffer = gpuTokenBuffer || this.device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
      if (!gpuTokenBuffer) {
        new Uint32Array(tokenBuffer.getMappedRange())[0] = tokenId;
        tokenBuffer.unmap();
      }
      const output = this.device.createBuffer({ size: projection.columns * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const group = this.device.createBindGroup({ layout: this.tokenGatherPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: projection.weightBuffer } },
        { binding: 1, resource: { buffer: tokenBuffer } },
        { binding: 2, resource: { buffer: output } },
        { binding: 3, resource: { buffer: projection.paramsBuffer } },
      ] });
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this.tokenGatherPipeline); pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(projection.columns / 128)); pass.end();
      return { buffer: output, dispose: () => { if (!gpuTokenBuffer) tokenBuffer.destroy(); } };
    }
    if (gpuTokenBuffer) throw new Error("GPU-chained embeddings are unavailable for this model.");
    const { encoded, columns } = await this.model.readA4B128Rows(tensorName, tokenId, 1, this.signal);
    const packed = this.device.createBuffer({ size: encoded.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = this.device.createBuffer({ size: columns * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.device.queue.writeBuffer(packed, 0, encoded);
    const params = this.embeddingKernel.encode(commandEncoder, packed, output, columns);
    return {
      buffer: output,
      dispose: () => { params.destroy(); packed.destroy(); },
    };
  }

  async preloadModelWeights() {
    const streamedRoles = new Set(Object.values(this.config.roles));
    const tensors = this.model.manifest.tensors.filter((tensor) =>
      !streamedRoles.has(tensor.name) &&
      (tensor.encoding === "NANO_A4B128" || tensor.encoding === "GGML_30_PRESERVED") && tensor.dimensions.length >= 2 &&
      tensor.dimensions[2] === 1 && (tensor.dimensions[3] ?? 1) === 1
    );
    for (let index = 0; index < tensors.length; index++) {
      if (this.signal?.aborted) throw new DOMException("Model initialization cancelled.", "AbortError");
      await this.projection(tensors[index].name);
      this.onProgress({ phase: "gpu-weights", tensorIndex: index + 1, tensorCount: tensors.length, completedBytes: this.residentBytes, message: `Loaded weight matrix ${index + 1}/${tensors.length}` });
    }
    const vectors = this.model.manifest.tensors.filter((tensor) => tensor.encoding === "GGML_0_PRESERVED" && tensor.dimensions.slice(1).every((dimension) => dimension === 1));
    for (let index = 0; index < vectors.length; index++) {
      if (this.signal?.aborted) throw new DOMException("Model initialization cancelled.", "AbortError");
      await this.vector(vectors[index].name);
      this.onProgress({ phase: "gpu-weights", tensorIndex: tensors.length + index + 1, tensorCount: tensors.length + vectors.length, completedBytes: this.residentBytes, message: `Loaded vector ${index + 1}/${vectors.length}` });
    }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.graph.reset();
    for (const projection of this.projections.values()) projection.dispose();
    for (const buffer of this.vectors.values()) buffer.destroy();
    this.projections.clear();
    this.vectors.clear();
    this.inFlight.clear();
  }
}
