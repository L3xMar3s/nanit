import {compactHistory} from "./nano-history.js";
import {jsonVerifier} from "./nano-json.js";
import { shareNano } from "./nano-shared.js";
import { NanoV3ModelFile, HttpRangeSource } from "./nano-v3-reader.js";
import { acquireModel } from "./nano-model-manager.js";
import { tuneDecode } from "./nano-autotune.js";
import { memoryPlan } from "./nano-memory.js";
import { preparePrefix } from "./nano-prefix.js";
import { compileStreamPipelines } from "./nano-stream.js";
import { A4B128MatVecKernel, a4b128MatVecCpu } from "./nano-a4b128.js";
import { NanoGpuWeightStore } from "./nano-model-runtime.js";
import { resolveNanoGraph } from "./nano-graph-builder.js";
import { NanoTokenizer } from "./nano-tokenizer.js";
import { generateNano } from "./nano-generation.js";
import { selectChatRoute } from "./nano-chat-route.js";
import { formatNanoChat } from "./nano-chat-template.js";

let nanoGraphState;
const stageMode = new URL(self.location.href).searchParams.get("profile") === "stages";
const profileMode = new URL(self.location.href).searchParams.get("profile") === "1";

const DB_NAME = "friday-nano-cache-v1";
const NANO_V2_MAGIC = "FRNANO2\0";
const WLLAMA_VERSION = "4.0.0";
const WLLAMA_MODULE_URL = `https://cdn.jsdelivr.net/npm/@wllama/wllama@${WLLAMA_VERSION}/esm/index.js`;
const WLLAMA_WASM_URL = `https://cdn.jsdelivr.net/npm/@wllama/wllama@${WLLAMA_VERSION}/esm/wasm/wllama.wasm`;
let activeLoadController;
let activeRunController;
let loadQueue = Promise.resolve();
let inferenceEngine;
let activeModelId;
let activeBackend;

let inferenceQueue = Promise.resolve();
let generation = 0;
const shared=typeof SharedWorkerGlobalScope!=="undefined" && self instanceof SharedWorkerGlobalScope
  ? shareNano({execute:handleMessage,releaseDevice:()=>{
    const state = nanoGraphState;
    nanoGraphState = undefined;
    try { state?.weights.dispose(); } finally { state?.device?.destroy(); }
  },state:()=>nanoGraphState,cancel:()=>{
    activeLoadController?.abort();
    activeRunController?.abort();
  }}) : null;
const postMessage=message=>shared ? shared.send(message) : self.postMessage(message);
if(shared)self.onconnect=event=>shared.connect(event.ports[0],async(state,options)=>{
  const controller=activeLoadController=new AbortController();
  try{return await preparePrefix(state,options,controller.signal);}
  finally{activeLoadController=undefined;}
});
else self.addEventListener("message", ({data})=>{
  if(data?.type==="CANCEL" || data?.type==="INIT_NANO_GRAPH"){
    generation++;
    activeLoadController?.abort();
    activeRunController?.abort();
  }
  if(["INIT_NANO_GRAPH","NANO_GENERATE","RUN_NANO_GRAPH","RESET_CHAT"].includes(data?.type) ||
      (data?.type==="RUN" && (nanoGraphState || !inferenceEngine))){
    const epoch=generation;
    inferenceQueue=inferenceQueue.then(()=>{
      if(epoch===generation)return handleMessage(data);
      if(data.requestId)postMessage({type:"ERROR",requestId:data.requestId,message:"Request cancelled."});
    }).catch(error=>postMessage({type:"ERROR",requestId:data.requestId,message:error.message}));
  }else void handleMessage(data);
});

async function handleMessage(data) {
  if(data?.type==="RESET_CHAT"){
    if(nanoGraphState?.qwen35){nanoGraphState.qwen35.reset?.();return;}
    const w=nanoGraphState?.weights;
    if(w){
      w.nanoConversation=null;
      w.nanoEvaluatedTokens=[];
      w.graph.kvCache.truncate(0);
      w.graph.stream?.compact?.reset();
    }
    return;
  }
  if (data?.type === "NANO_GENERATE") {
    if (!nanoGraphState) {
      postMessage({ type: "ERROR", requestId: data.requestId, message: "Initialize the Nano graph before generation." });
      return;
    }
    activeRunController?.abort();
    const controller = new AbortController();
    activeRunController = controller;
    try {
      const state = nanoGraphState;
      if(state.qwen35){
        const result=await state.qwen35.generate(data.prompt,data.maxTokens??state.weights.chatLimit,controller.signal,
          token=>postMessage({type:"NANO_TOKEN",requestId:data.requestId,...token}));
        if(!controller.signal.aborted)postMessage({type:"NANO_GENERATION_DONE",requestId:data.requestId,...result});
        return;
      }
      const tokenizer = state.tokenizer ??= new NanoTokenizer(state.model.metadata);
      const result = await generateNano({ prompt: data.prompt, tokenizer, weights: state.weights, graph: state.graph,
        eosTokenId: state.model.metadata?.["tokenizer.ggml.eos_token_id"], maxTokens: data.maxTokens,
        signal: controller.signal, onToken: (token) => postMessage({ type: "NANO_TOKEN", requestId: data.requestId, ...token }) });
      if (!controller.signal.aborted) postMessage({ type: "NANO_GENERATION_DONE", requestId: data.requestId, ...result });
    } catch (error) {
      postMessage({ type: "ERROR", requestId: data.requestId, message: String(error?.message || error) });
    } finally { if (activeRunController === controller) activeRunController = undefined; }
    return;
  }
  if (data?.type === "NANO_TOKENIZE" || data?.type === "NANO_DETOKENIZE") {
    try {
      if (!nanoGraphState) throw new Error("Initialize the Nano graph before tokenizing.");
      const tokenizer = nanoGraphState.tokenizer ??= new NanoTokenizer(nanoGraphState.model.metadata);
      const result = await (data.type === "NANO_TOKENIZE" ? tokenizer.encode(data.text) : tokenizer.decode(data.ids));
      postMessage({ type: "NANO_TOKENIZER_RESULT", requestId: data.requestId, result });
    } catch (error) {
      postMessage({ type: "ERROR", requestId: data.requestId, message: String(error?.message || error) });
    }
    return;
  }
  if (data?.type === "INIT_NANO_GRAPH") {
    activeLoadController?.abort();
    activeRunController?.abort();
    const controller = new AbortController();
    activeLoadController = controller;
    let device,fallbackModel;
    try {
      await nanoGraphState?.weights.dispose();
      nanoGraphState?.device?.destroy();
      nanoGraphState = undefined;
      const cpu=data.options?.backend==="wasm";
      const format=data.options?.format;
      let gguf=format==="gguf";
      if(!format&&(data.file||(data.url&&data.options?.modelCache!=="offline"))){
        const magic=data.file?new Uint8Array(await data.file.slice(0,4).arrayBuffer()):
          await new HttpRangeSource(data.url,controller.signal).read(0,4);
        gguf=new TextDecoder().decode(magic)==="GGUF";
      }
      const model=gguf?await (await import("./nano-gguf.js")).openGGUF(data,controller.signal,postMessage):
        !cpu&&data.options?.architecture==="qwen35"?null:await acquireModel(data,controller.signal,postMessage);
      if(cpu&&!model.decoder&&model.metadata?.["general.architecture"]!=="qwen35")throw Error("CPU backend requires a supported dense GGUF or preserved Qwen3.5 model");
      if(!model||model.metadata?.["general.architecture"]==="qwen35"||model.directGGUF){
        const options=data.options??{};

        if(!cpu && !options.buildShard && !options.profileStages && !options.moe && !options.lora &&
          (model?.decoder||model?.metadata?.["general.architecture"]==="qwen35") && model.manifest?.quantization==="NANO_GGML_PRESERVED")
          fallbackModel=model;
        const started=performance.now();
        const qwen35=cpu
          ?await (await import("./nano-qwen35-wasm.js")).loadCpu(model,options,controller.signal,
            {module:WLLAMA_MODULE_URL,wasm:WLLAMA_WASM_URL})
          :await (await import("./nano-qwen35.js")).loadDecoder(model??data.file??data.url,options,controller.signal,postMessage);
        device=qwen35.device;
        controller.signal.throwIfAborted();
        const weights={graph:qwen35,chatLimit:options.maxTokens??128,dispose:qwen35.dispose};
        const state={qwen35,weights,device,decoder:model?.decoder,tokenizer:qwen35.tokenizer,model:{metadata:qwen35.meta},
          graph:{chat:{assistantPrefix:model?.decoder?.assistantPrefix??"<think>\n\n</think>\n\n"}},chatReady:true,systemPrompt:options.systemPrompt};
        nanoGraphState=state;
        device?.lost.then(info=>{
          if(nanoGraphState!==state||info.reason==="destroyed")return;
          nanoGraphState=undefined;
          activeRunController?.abort();
          const event={type:"DEVICE_LOST",message:info.message};
          if(shared)shared.invalidate(event);else postMessage(event);
        });
        postMessage({type:"NANO_GRAPH_READY",requestId:data.requestId,architecture:qwen35.meta["general.architecture"],toolFormat:model?.decoder?.chat==="llama3"?null:"chatml",
          gpuPlan:null,modelName:qwen35.meta["general.name"],runtime:cpu?"Nano via wllama "+WLLAMA_VERSION:"Nano "+qwen35.diagnostics.format,backend:cpu?"WASM CPU":"WebGPU",
          payloadBytes:qwen35.diagnostics.payloadBytes,shardCount:model?.manifest.shards.length??1,sourceFormat:gguf?"gguf":"nano",storage:model?.storage,cache:"direct",warmupMs:performance.now()-started,
          diagnostics:qwen35.diagnostics});
        return;
      }
      const graph = resolveNanoGraph(model.manifest);
      const tokenizer = new NanoTokenizer(model.metadata);
      const initialize = async attempt => {
        controller.signal.throwIfAborted();
        const adapter = await navigator.gpu?.requestAdapter();
        if (!adapter) throw new Error("WebGPU is unavailable.");
        const requiredFeatures = [];
        if ((profileMode || stageMode) && adapter.features.has("timestamp-query")) requiredFeatures.push("timestamp-query");
        if (adapter.features.has("shader-f16")) requiredFeatures.push("shader-f16");
        // Some vocabulary matrices exceed the default WebGPU binding, even
        // when the adapter supports the full tensor. Request only what's used.
        const matrices = new Set(graph.nodes.filter(n => n.op === "matvec" || n.op === "embedding").map(n => n.weight));
        const largest = model.manifest.tensors.reduce((size,tensor) =>
          matrices.has(tensor.name) || tensor.role === "token_embedding"
            ? Math.max(size, tensor.payload_bytes) : size, 0);
        if (largest > Math.min(adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize)) {
          throw Error("A model matrix exceeds the adapter storage binding limit (" + largest + " bytes).");
        }
        const requiredLimits = { maxStorageBufferBindingSize: largest, maxBufferSize: largest };
        device = await adapter.requestDevice({requiredFeatures, requiredLimits});
        const currentDevice = device;
        const lost = message => {
          if (nanoGraphState?.device !== currentDevice) return;
          const old = nanoGraphState;
          nanoGraphState = undefined;
          activeRunController?.abort();
          old.weights.dispose();
          currentDevice.destroy();
          const event = {type:"DEVICE_LOST", message};
          if (shared) shared.invalidate(event);
          else postMessage(event);
        };
        device.lost.then(info => lost(info.message || "GPU device lost"));
        device.addEventListener("uncapturederror", event => {
          if (event.error instanceof GPUOutOfMemoryError) {
            lost("GPU out of memory");
            return;
          }
          if (nanoGraphState?.device === currentDevice) {
            activeRunController?.abort();
            postMessage({type:"ERROR", message:event.error.message});
          }
        });
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        const weights = await NanoGpuWeightStore.create(model, device, undefined, controller.signal);
        weights.profileDecode = profileMode;
        weights.profileStages = stageMode && device.features.has("timestamp-query");
        const options = new URL(self.location.href).searchParams;
        if(data.options?.buildShard)options.set("kv","q8");
        weights.plan = memoryPlan(adapter,device,model,weights.config,graph,options,data.options ?? {},attempt,profileMode);
        weights.streamDecode = !profileMode && !!weights.plan;
        if (!weights.streamDecode && (data.options?.quantization || data.options?.context !== undefined)) throw Error("Quantization and context settings require a Nano stream graph");
        if (!weights.streamDecode && ["window","sinks","context","kv","dequant","rope","ropeFactor","attention","kvBudgetMiB"].some(k=>options.has(k))) {
          throw Error("Extended context options require the compatible Nano stream graph with profiling off.");
        }
        weights.tokenizer=tokenizer;
        weights.eosId=model.metadata?.["tokenizer.ggml.eos_token_id"];
        const requestedBurst = Number(new URL(self.location.href).searchParams.get("burst") || 4);
        if (![1, 4, 8].includes(requestedBurst)) throw new Error("Burst must be 1, 4, or 8.");
        weights.burstSize = requestedBurst;
        const limit=Number(data.options?.maxTokens ?? options.get("maxTokens") ?? 128);
        if(!Number.isSafeInteger(limit) || limit<=0)throw Error("Invalid chat token limit");
        weights.chatLimit=limit;
        weights.prefillBatchSize = weights.plan?.batch;
        const warmStart = performance.now();
        if (!weights.plan) {
          console.warn("Model or device outside the optimized Nano tensor contract. Using the reference graph.");
        }
        if (weights.streamDecode) {
          postMessage({type:"PROGRESS", phase:"runtime", message:"Loading GPU weights and warming up Nano"});
          if (!attempt && !stageMode && data.options?.autotune !== false) {
            await weights.projection(weights.plan.output);
            try {
            await tuneDecode(adapter,weights,controller.signal);
          } catch (error) {
            controller.signal.throwIfAborted();
            if (error instanceof GPUOutOfMemoryError) throw error;
            weights.plan.tuning = {source:"fallback",samples:[],reason:error.message};
            console.warn("Using default decode configuration",error);
          }
          }
          // Overlap the selected pipeline compilation with the remaining uploads.
          weights.streamPipelines = compileStreamPipelines(device, weights.plan, weights.eosId);
          const upload = async () => {
            for (const node of graph.nodes) {
              controller.signal.throwIfAborted();
              if (node.op === "matvec") await weights.projection(node.weight);
              if (node.op === "rms_norm") await weights.vector(node.weight);
            }
            await weights.projection(weights.plan.embedding);
          };
          await Promise.all([weights.streamPipelines, upload()]);
          weights.graph.kvCache.plan = weights.plan;
          weights.graph.kvCache.reservePacked();
          const plan = await weights.graph.prepareStream();
          const validation = await device.popErrorScope();
          const allocation = await device.popErrorScope();
          if (allocation) throw allocation;
          if (validation) throw Error(validation.message);
          device.pushErrorScope("out-of-memory");
          device.pushErrorScope("validation");
          await plan.prefill([0, 0], 0);
          await plan.run(0, 2, 1);
          weights.graph.kvCache.truncate(0);
        }
        controller.signal.throwIfAborted();
        const warmupMs = performance.now() - warmStart;
        nanoGraphState?.weights.dispose();
        nanoGraphState?.device?.destroy();
        const state = { model, device, weights, graph, tokenizer, chatReady: true };
        if (data.options?.systemPrompt) {
          if (!weights.streamDecode && data.options.buildShard) throw Error("Shard export requires a stream graph");
          state.systemPrompt=data.options.systemPrompt;
          if (weights.streamDecode) {
            state.prefix=await preparePrefix(state,data.options,controller.signal);
            weights.stableTokens=state.prefix.tokens;
          }
        }
        controller.signal.throwIfAborted();
        const validation = await device.popErrorScope();
        const allocation = await device.popErrorScope();
        if (allocation) throw allocation;
        if (validation) throw Error(validation.message);
        nanoGraphState = state;
        postMessage({ type: "NANO_GRAPH_READY", storage:model.storage, prefix:state.prefix, gpuPlan: weights.streamDecode ? weights.plan : null, warmupMs, requestId: data.requestId, architecture: weights.config.architecture, toolFormat: graph.chat?.toolFormat ?? null, modelName: model.manifest.model_name, payloadBytes: model.payloadBytes, shardCount: model.manifest.shards.length, backend: "WebGPU", runtime: "Nano v3", cache: "direct" });
      };
      for (let attempt=0;;attempt++) {
        try {
          await initialize(attempt);
          break;
        } catch (error) {
          if (controller.signal.aborted || attempt>=2 ||
              !(error instanceof GPUOutOfMemoryError || /out of memory/i.test(error?.message))) throw error;
          device?.destroy();
          postMessage({type:"PROGRESS",phase:"runtime",message:"Reducing GPU allocations and retrying"});
        }
      }
    } catch (error) {
      device?.destroy();
      let message=String(error?.message || error);
      let canFallback=false;
      if(fallbackModel && error?.gpuInit && !controller.signal.aborted){
        try{
          const {checkCpuModel}=await import("./nano-qwen35-wasm.js");
          checkCpuModel(fallbackModel);
          canFallback=true;
        }catch(reason){
          if(data.options?.backend==="auto")message+=". "+reason.message;
        }
      }
      if (activeLoadController === controller) postMessage({ type: "ERROR", requestId: data.requestId,
        canFallback:canFallback && !controller.signal.aborted,
        message: controller.signal.aborted ? "Loading cancelled." : message });
    } finally {
      if (activeLoadController === controller) activeLoadController = undefined;
    }
    return;
  }
  if (data?.type === "RUN_NANO_GRAPH") {
    try {
      if (!nanoGraphState) throw new Error("Initialize the Nano graph before execution.");
      const result = await nanoGraphState.weights.executeGraph(nanoGraphState.graph, data.inputs || {});
      result.dispose();
      postMessage({ type: "NANO_GRAPH_DONE", requestId: data.requestId });
    } catch (error) {
      postMessage({ type: "ERROR", requestId: data.requestId, message: String(error?.message || error) });
    }
    return;
  }
  if (data?.type === "CANCEL") {
    activeLoadController?.abort();
    activeRunController?.abort();
    return;
  }
  if (data?.type === "RUN") {
    await runPrompt(data);
    return;
  }
  if (data?.type === "PROBE_NANO_V3_TENSOR") {
    await runNanoV3TensorProbe(data);
    return;
  }
  if (data?.type !== "LOAD_URL" && data?.type !== "LOAD_FILE") return;

  activeLoadController?.abort();
  activeRunController?.abort();
  const controller = new AbortController();
  activeLoadController = controller;
  loadQueue = loadQueue.catch(() => {}).then(() => loadNano(data, controller));
  await loadQueue;
}

async function loadNano(data, controller) {
  try {
    controller.signal.throwIfAborted();
    const source = data.type === "LOAD_FILE"
      ? new FileSource(data.file)
      : new HttpSource(data.url, controller.signal);
    const packageIndex = await NanoPackageIndex.open(source);
    const manifestBytes = await packageIndex.readManifest();
    const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
    validateManifest(manifest, packageIndex.formatVersion);
    const modelId = manifest.compiled_payload_sha256;
    const cached = await findCachedModel(modelId, manifest.compiled_payload_size_bytes);
    if (cached) {
      postMessage({ type: "PROGRESS", phase: "runtime", completedBytes: cached.payloadBytes, totalBytes: cached.payloadBytes, message: "Starting the local browser inference runtime…" });
      const backend = await initializeInference(cached);
      controller.signal.throwIfAborted();
      postMessage({ type: "READY", ...cached, modelName: manifest.model_name, cache: "reused", backend, runtime: `wllama ${WLLAMA_VERSION}` });
      return;
    }

    const storage = await navigator.storage.estimate();
    const freeBytes = storage.quota == null ? null : storage.quota - (storage.usage || 0);
    if (freeBytes != null && freeBytes < manifest.compiled_payload_size_bytes * 1.05) {
      throw new Error(`Not enough browser storage. Model needs about ${formatBytes(manifest.compiled_payload_size_bytes)}; estimated free space is ${formatBytes(Math.max(0, freeBytes))}.`);
    }
    const root = await navigator.storage.getDirectory();
    const filename = `friday-nano-${modelId}.gguf`;
    const handle = await root.getFileHandle(filename, { create: true });
    const output = await handle.createWritable({ keepExistingData: false });
    const totalBytes = manifest.compiled_payload_size_bytes;
    let completedBytes = 0;
    try {
      if (packageIndex.formatVersion === 2) {
        const prefix = await packageIndex.readPrefix();
        if (prefix.byteLength !== manifest.gguf_prefix_size_bytes || await sha256(prefix) !== manifest.gguf_prefix_sha256) {
          throw new Error("Nano v2 GGUF prefix checksum failed.");
        }
        await output.write({ type: "write", position: 0, data: prefix });
        completedBytes = prefix.byteLength;
      }
      for (const [shardIndex, shard] of manifest.shards.entries()) {
        controller.signal.throwIfAborted();
        const content = await packageIndex.readShard(shard);
        if (content.byteLength !== shard.size_bytes) throw new Error(`Shard size mismatch: ${shard.path || shard.id}`);
        const digest = await sha256(content);
        if (digest !== shard.sha256) throw new Error(`Shard SHA-256 mismatch: ${shard.path || shard.id}`);
        const writePosition = packageIndex.formatVersion === 2
          ? manifest.gguf_prefix_size_bytes + shard.offset_bytes
          : completedBytes;
        await output.write({ type: "write", position: writePosition, data: content });
        if (packageIndex.formatVersion === 1) completedBytes += content.byteLength;
        else completedBytes = manifest.gguf_prefix_size_bytes + shard.offset_bytes + content.byteLength;
        postMessage({ type: "PROGRESS", phase: "extract", completedBytes, totalBytes, message: `Verified shard ${shardIndex + 1}/${manifest.shards.length}: ${shard.path || shard.id}` });
      }
      if (completedBytes !== totalBytes) throw new Error("Shard total does not match the payload size in the manifest.");
      await output.truncate(totalBytes);
      await output.close();
    } catch (error) {
      await output.abort();
      await root.removeEntry(filename).catch(() => {});
      throw error;
    }

    const entry = {
      modelId,
      modelPath: filename,
      modelName: manifest.model_name,
      payloadBytes: totalBytes,
      shardCount: manifest.shards.length,
      savedAt: Date.now(),
    };
    await storeCachedModel(entry);
    postMessage({ type: "PROGRESS", phase: "runtime", completedBytes: totalBytes, totalBytes, message: "Starting the local browser inference runtime…" });
    const backend = await initializeInference(entry);
    controller.signal.throwIfAborted();
    postMessage({ type: "READY", ...entry, cache: "created", backend, runtime: `wllama ${WLLAMA_VERSION}` });
  } catch (error) {
    if (activeLoadController !== controller) return;
    postMessage({ type: "ERROR", message: controller.signal.aborted ? "Loading cancelled." : String(error?.message || error) });
  }
}

async function runNanoV3TensorProbe({ requestId, url, file, tensorName }) {
  let device;
  let projection;
  const buffers = [];
  try {
    if (!tensorName) throw new Error("Choose an A4B128 tensor name for the Nano v3 projection probe.");
    postMessage({ type: "V3_PROBE_PROGRESS", requestId, phase: "manifest", message: "Reading Nano v3 header and tensor index…" });
    const model = file ? await NanoV3ModelFile.fromFile(file) : await NanoV3ModelFile.fromUrl(url);
    postMessage({ type: "V3_PROBE_PROGRESS", requestId, phase: "weights", message: `Reading compressed tensor ${tensorName}…` });
    const matrix = await model.readA4B128Matrix(tensorName);
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("WebGPU adapter is unavailable.");
    device = await adapter.requestDevice();
    const kernel = await A4B128MatVecKernel.create(device);
    projection = kernel.createProjection(matrix.encoded, matrix.rows, matrix.columns);

    const input = new Float32Array(matrix.columns);
    let state = 0x9e3779b9;
    for (let index = 0; index < input.length; index++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      input[index] = (state / 0xffffffff) * 2 - 1;
    }
    const inputBuffer = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outputBuffer = device.createBuffer({ size: matrix.rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readbackBuffer = device.createBuffer({ size: matrix.rows * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    buffers.push(inputBuffer, outputBuffer, readbackBuffer);
    device.queue.writeBuffer(inputBuffer, 0, input);
    const encoder = device.createCommandEncoder();
    projection.encode(encoder, inputBuffer, outputBuffer);
    encoder.copyBufferToBuffer(outputBuffer, 0, readbackBuffer, 0, matrix.rows * 4);
    const startedAt = performance.now();
    device.queue.submit([encoder.finish()]);
    await readbackBuffer.mapAsync(GPUMapMode.READ);
    const gpuOutput = new Float32Array(readbackBuffer.getMappedRange().slice(0));
    readbackBuffer.unmap();
    const elapsedMs = performance.now() - startedAt;
    const cpuOutput = a4b128MatVecCpu(matrix.encoded, input, matrix.rows, matrix.columns);
    let maxAbsoluteError = 0;
    let squaredError = 0;
    for (let index = 0; index < gpuOutput.length; index++) {
      const error = Math.abs(gpuOutput[index] - cpuOutput[index]);
      maxAbsoluteError = Math.max(maxAbsoluteError, error);
      squaredError += error * error;
    }
    postMessage({
      type: "V3_PROBE_RESULT",
      requestId,
      status: maxAbsoluteError < 0.02 ? "PASS" : "FAIL",
      modelName: model.manifest.model_name,
      tensorName,
      matrix: `${matrix.rows} × ${matrix.columns}`,
      compressedWeightBytes: matrix.encoded.byteLength,
      webgpuDispatchAndReadbackMs: Number(elapsedMs.toFixed(3)),
      maxAbsoluteErrorVsCpu: Number(maxAbsoluteError.toExponential(3)),
      rmsErrorVsCpu: Number(Math.sqrt(squaredError / gpuOutput.length).toExponential(3)),
      scope: "Actual Nano v3 tensor weights × deterministic probe vector; this validates one projection, not full chat inference.",
    });
  } catch (error) {
    postMessage({ type: "V3_PROBE_ERROR", requestId, message: String(error?.message || error) });
  } finally {
    projection?.dispose();
    for (const buffer of buffers) buffer.destroy();
    device?.destroy();
  }
}

function validateManifest(manifest, version) {
  if (version === 1 && (manifest?.format !== "Friday Nano Package" || manifest.format_version !== 1 || manifest.container !== "zip64-stored-shards" || manifest.payload_format !== "GGUF")) {
    throw new Error("Unsupported .nano v1 package. Expected a stored-shard GGUF package.");
  }
  if (version === 2 && (manifest?.format !== "Friday Nano Tensor Model" || manifest.format_version !== 2 || manifest.container !== "friday-nano-binary" || manifest.source_format !== "GGUF")) {
    throw new Error("Unsupported .nano v2 tensor model.");
  }
  if (!Array.isArray(manifest.shards) || manifest.shards.length === 0) throw new Error("The .nano manifest has no weight shards.");
  if (!Number.isSafeInteger(manifest.compiled_payload_size_bytes) || manifest.compiled_payload_size_bytes <= 0) throw new Error("Invalid model payload size.");
  if (!/^[a-f0-9]{64}$/i.test(manifest.compiled_payload_sha256 || "")) throw new Error("Invalid payload SHA-256 in manifest.");
  for (const [index, shard] of manifest.shards.entries()) {
    if ((version === 1 && typeof shard.path !== "string") || (version === 2 && shard.id !== index) || !Number.isSafeInteger(shard.size_bytes) || shard.size_bytes < 0 || !/^[a-f0-9]{64}$/i.test(shard.sha256 || "")) {
      throw new Error("Invalid shard descriptor in manifest.");
    }
  }
  if (version === 2 && (!Number.isSafeInteger(manifest.gguf_prefix_size_bytes) || !/^[a-f0-9]{64}$/i.test(manifest.gguf_prefix_sha256 || "") || !Number.isSafeInteger(manifest.tensor_data_size_bytes))) {
    throw new Error("Invalid Nano v2 tensor data or GGUF metadata prefix descriptor.");
  }
}

async function initializeInference(entry) {
  if (inferenceEngine && activeModelId === entry.modelId) return activeBackend;
  if (inferenceEngine) await inferenceEngine.exit();
  const { Wllama } = await import(WLLAMA_MODULE_URL);
  const root = await navigator.storage.getDirectory();
  const modelFile = await (await root.getFileHandle(entry.modelPath)).getFile();
  const makeEngine = () => new Wllama({ default: WLLAMA_WASM_URL }, { allowOffline: true });
  const hasWebGPU = typeof navigator.gpu !== "undefined";

  if (hasWebGPU) {
    const gpuAttempts = [
      { label: "automatic WebGPU offload", params: {} },
      { label: "WebGPU offload capped at 24 layers", params: { n_gpu_layers: 24 } },
      { label: "WebGPU offload capped at 12 layers", params: { n_gpu_layers: 12 } },
      { label: "WebGPU offload capped at 6 layers", params: { n_gpu_layers: 6 } },
    ];
    for (const [index, attempt] of gpuAttempts.entries()) {
      const gpuEngine = makeEngine();
      try {
        await gpuEngine.loadModel([modelFile], attempt.params);
        inferenceEngine = gpuEngine;
        activeModelId = entry.modelId;
        activeBackend = attempt.label;
        return activeBackend;
      } catch (gpuError) {
        await gpuEngine.exit().catch(() => {});
        if (index < gpuAttempts.length - 1) {
          postMessage({ type: "PROGRESS", phase: "runtime", completedBytes: entry.payloadBytes, totalBytes: entry.payloadBytes, message: `${attempt.label} failed; trying a lower GPU memory allocation (${gpuError.message}).` });
        }
      }
    }
  }

  const cpuEngine = makeEngine();
  await cpuEngine.loadModel([modelFile], { n_gpu_layers: 0 });
  inferenceEngine = cpuEngine;
  activeModelId = entry.modelId;
  activeBackend = "WASM CPU (GPU unavailable or insufficient memory)";
  return activeBackend;
}

import {samplingOptions} from "./nano-sampling.js";
async function runPrompt({ requestId, messages, compacted, responseFormat, generationOptions }) {
  const route = selectChatRoute(nanoGraphState, inferenceEngine);
  if (!nanoGraphState?.chatReady) {
    postMessage({ type: "ERROR", requestId, message: "Nano v3 model is not initialized." });
    return;
  }
  if (route === "nano") {
    activeRunController?.abort();
    const controller = new AbortController();
    activeRunController = controller;
    const started = performance.now();
    let first = null;
    try {
      const state = nanoGraphState;
      const verify=state.qwen35?jsonVerifier(responseFormat):null;
      const timer = state.weights.graph.stream?.profiler;
      timer?.reset();
      if (state.systemPrompt) messages=[{role:"system",content:state.systemPrompt},...messages];
      if (responseFormat && responseFormat.type!=="text") {
        const instruction=responseFormat.type==="json_schema"
          ? "Return only JSON matching this schema: "+JSON.stringify(responseFormat.schema)
          : "Return only a JSON object.";
        const last=messages.findLastIndex(m=>m.role==="user");
        messages=messages.map((m,i)=>i===last ? {...m,content:m.content+"\n"+instruction} : m);
      }
      postMessage({type:"PREPARING",requestId});
      const ranges=state.weights.plan?.kvCompaction ? [] : undefined;
      const render=items=>formatNanoChat(items,state.model.metadata?.["tokenizer.chat_template"],ranges,state.decoder)+(state.graph.chat?.assistantPrefix??"");
      const sampling=samplingOptions(generationOptions);
      if(sampling.temperature&&!state.qwen35)throw Error("Sampling requires Qwen3.5");
      const maxTokens=generationOptions?.maxTokens ?? state.weights.chatLimit;
      if(!Number.isSafeInteger(maxTokens) || maxTokens<1 || maxTokens>state.weights.chatLimit) throw Error("Invalid output limit");
      let compressed;
      const chat=generationOptions?.manageHistory&&state.qwen35;
      if(chat){
        // Reserving the entire window for automatic output would summarize every turn.
        const reserve=generationOptions?.untilEOS ? Math.min(512,Math.floor(state.qwen35.diagnostics.context/4)) : maxTokens;
        compressed=await compactHistory(messages,render,state.qwen35,reserve,controller.signal,
          ()=>postMessage({type:"SUMMARIZING",requestId}));
      }
      const prompt=render(compressed?.messages??messages);
      if(state.qwen35){
        const result=await state.qwen35.generate(prompt,maxTokens,controller.signal,({text,count})=>{
          const now=performance.now();first??=now;
          postMessage({type:"TOKEN",requestId,text,tokenCount:count,firstTokenMs:first-started,decodeMs:now-first});
        },{sampling,manageHistory:!!chat,burstSize:generationOptions?.burstSize,progress:chat?(completed,total)=>postMessage({type:"PREFILL",requestId,completed,total}):undefined});
        const totalMs=performance.now()-started;
        if(state.qwen35.diagnostics.expertPool&&state.qwen35.profileDecode&&!controller.signal.aborted)
          result.gpuStages=await state.qwen35.profileDecode(prompt);
        if(!controller.signal.aborted)postMessage({type:"DONE",requestId,...result,compression:compressed?.info,
          firstTokenMs:first===null?null:first-started,totalMs,json:verify?.(result.text)});
        return;
      }
      const result = await generateNano({ responseFormat, requestedBurst:generationOptions?.burstSize, compacted, ranges, prompt, maxTokens, tokenizer: state.tokenizer, weights: state.weights, graph: state.graph,
        eosTokenId: state.model.metadata?.["tokenizer.ggml.eos_token_id"], signal: controller.signal,
        onPrefill: (completed, total) => {
          if (!controller.signal.aborted) postMessage({type: "PREFILL", requestId, completed, total});
        },
        onToken: ({ text, count }) => { if (!text) return; const now=performance.now(); first ??= now; postMessage({ type: "TOKEN", requestId, text, tokenCount:count, decodeMs:now-first, firstTokenMs: first - started }); } });
      const completed = performance.now();
      const decodeMs = first === null ? 0 : completed - first;
      const stages = stageMode ? (timer ? await timer.report() : "GPU timestamps unavailable") : undefined;
      if (!controller.signal.aborted) postMessage({ type: "DONE", requestId, json:result.json, tokenCount: result.tokenIds.length,
        lastStopTokenId: result.lastStopTokenId, stopReason: result.stopReason, tokenIds: result.tokenIds, decodedTokens: result.decodedTokens,
        eosTrace:result.eosTrace, retireMs:result.retireMs, promptTokenCount: result.promptTokenCount, reusedTokens: result.reusedTokens, decodeProfile: stages ?? result.decodeProfile, prefillBatchSize: result.prefillBatchSize, burstSize: result.burstSize, burstMetrics: result.burstMetrics,
        tokensPerSecond: decodeMs > 0 ? result.tokenIds.length * 1000 / decodeMs : 0,
        firstTokenMs: first === null ? null : first - started, decodeMs, totalMs: completed - started });
    } catch (error) {
      if (!controller.signal.aborted) postMessage({ type: "ERROR", requestId, message: String(error?.message || error) });
    } finally { if (activeRunController === controller) activeRunController = undefined; }
    return;
  }
  if (!inferenceEngine || !activeModelId) {
    postMessage({ type: "ERROR", requestId, message: "Load a .nano model before sending a prompt." });
    return;
  }
  activeRunController?.abort();
  const controller = new AbortController();
  activeRunController = controller;
  try {
    const requestStartedAt = performance.now();
    let firstTokenAt = null;
    let responseText = "";
  let streamedChunks = 0;
  let lastMetricsAt = requestStartedAt;
    const chunks = await inferenceEngine.createChatCompletion({
      messages,
      cache_prompt: true,
      temperature: 0.7,
      top_p: 0.9,
      stream: true,
      abortSignal: controller.signal,
    });
    for await (const chunk of chunks) {
      if (controller.signal.aborted) break;
      const text = chunk.choices?.[0]?.delta?.content;
      if (text) {
        const isFirstToken = firstTokenAt === null;
        firstTokenAt ??= performance.now();
        responseText += text;
        streamedChunks += 1;
        const firstTokenMs = firstTokenAt - requestStartedAt;
        postMessage({ type: "TOKEN", requestId, text, firstTokenMs: isFirstToken ? firstTokenMs : undefined });
        const now = performance.now();
        if (now - lastMetricsAt >= 300) {
          lastMetricsAt = now;
          const tokenCount = streamedChunks;
          const decodeMs = Math.max(1, now - firstTokenAt);
          postMessage({
            type: "METRICS",
            requestId,
            tokenCount,
            streamedChunks,
            tokensPerSecond: tokenCount / (decodeMs / 1000),
            firstTokenMs,
            elapsedMs: now - requestStartedAt,
          });
        }
      }
    }
    if (!controller.signal.aborted) {
      const completedAt = performance.now();
      const tokenCount = responseText ? (await inferenceEngine.tokenize(responseText)).length : 0;
      const decodeMs = firstTokenAt == null ? 0 : completedAt - firstTokenAt;
      postMessage({
        type: "DONE",
        requestId,
        tokenCount,
        tokensPerSecond: decodeMs > 0 ? tokenCount / (decodeMs / 1000) : 0,
        firstTokenMs: firstTokenAt === null ? null : firstTokenAt - requestStartedAt,
        decodeMs,
        totalMs: completedAt - requestStartedAt,
      });
    }
  } catch (error) {
    if (!controller.signal.aborted) postMessage({ type: "ERROR", requestId, message: String(error?.message || error) });
  }
}

async function sha256(bytes) {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(hash)].map((value) => value.toString(16).padStart(2, "0")).join("");
}

async function openDb() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => request.result.createObjectStore("models", { keyPath: "modelId" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function findCachedModel(modelId, payloadBytes) {
  const db = await openDb();
  const entry = await new Promise((resolve, reject) => {
    const request = db.transaction("models").objectStore("models").get(modelId);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  db.close();
  if (!entry || entry.payloadBytes !== payloadBytes) return null;
  const root = await navigator.storage.getDirectory();
  try {
    const file = await (await root.getFileHandle(entry.modelPath)).getFile();
    return file.size === payloadBytes ? entry : null;
  } catch {
    return null;
  }
}

async function storeCachedModel(entry) {
  const db = await openDb();
  await new Promise((resolve, reject) => {
    const request = db.transaction("models", "readwrite").objectStore("models").put(entry);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
  db.close();
}

class FileSource {
  constructor(file) { this.file = file; this.size = file.size; }
  async read(start, end) { return new Uint8Array(await this.file.slice(start, end).arrayBuffer()); }
}

class NanoPackageIndex {
  static async open(source) {
    const signature = new TextDecoder().decode(await source.read(0, 8));
    if (signature === NANO_V2_MAGIC) return NanoBinaryIndex.open(source);
    return NanoZipIndex.open(source);
  }
}

class HttpSource {
  constructor(url, signal) { this.url = url; this.signal = signal; this.size = null; this.fullFile = null; }
  async read(start, end) {
    if (this.fullFile) return new Uint8Array(await this.fullFile.slice(start, end).arrayBuffer());
    const response = await fetch(this.url, { headers: { Range: `bytes=${start}-${end - 1}` }, signal: this.signal });
    if (response.status === 206) {
      const range = response.headers.get("Content-Range");
      const match = range?.match(/bytes\s+\d+-\d+\/(\d+)/i);
      if (!match) throw new Error("Model host returned an invalid Content-Range header.");
      this.size = Number(match[1]);
      return new Uint8Array(await response.arrayBuffer());
    }
    if (!response.ok) throw new Error(`Model download failed (${response.status}).`);
    this.fullFile = await response.blob();
    this.size = this.fullFile.size;
    if (end > this.size) throw new Error("Requested archive range exceeds the downloaded file.");
    return new Uint8Array(await this.fullFile.slice(start, end).arrayBuffer());
  }
}

class NanoZipIndex {
  constructor(source, entries) { this.source = source; this.entries = entries; this.formatVersion = 1; }
  static async open(source) {
    let size = source.size;
    if (size == null && source instanceof HttpSource) {
      await source.read(0, 1);
      size = source.size;
    }
    if (!Number.isSafeInteger(size) || size < 22) throw new Error("Invalid or oversized .nano archive.");
    const tailStart = Math.max(0, size - 65557);
    const tail = await source.read(tailStart, size);
    const tailView = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
    let eocd = -1;
    for (let offset = tail.length - 22; offset >= 0; offset--) {
      if (tailView.getUint32(offset, true) === 0x06054b50) { eocd = offset; break; }
    }
    if (eocd < 0) throw new Error("ZIP end record not found.");
    let entryCount = tailView.getUint16(eocd + 10, true);
    let centralSize = tailView.getUint32(eocd + 12, true);
    let centralOffset = tailView.getUint32(eocd + 16, true);
    if (entryCount === 0xffff || centralSize === 0xffffffff || centralOffset === 0xffffffff) {
      const locatorOffset = eocd - 20;
      if (locatorOffset < 0 || tailView.getUint32(locatorOffset, true) !== 0x07064b50) throw new Error("ZIP64 locator not found.");
      const zip64RecordOffset = safeNumber(tailView.getBigUint64(locatorOffset + 8, true));
      const record = await source.read(zip64RecordOffset, zip64RecordOffset + 56);
      const view = new DataView(record.buffer, record.byteOffset, record.byteLength);
      if (view.getUint32(0, true) !== 0x06064b50) throw new Error("Invalid ZIP64 end record.");
      entryCount = safeNumber(view.getBigUint64(32, true));
      centralSize = safeNumber(view.getBigUint64(40, true));
      centralOffset = safeNumber(view.getBigUint64(48, true));
    }
    const central = await source.read(centralOffset, centralOffset + centralSize);
    const entries = new Map();
    const view = new DataView(central.buffer, central.byteOffset, central.byteLength);
    let cursor = 0;
    for (let index = 0; index < entryCount; index++) {
      if (view.getUint32(cursor, true) !== 0x02014b50) throw new Error("Invalid ZIP central directory entry.");
      const method = view.getUint16(cursor + 10, true);
      if (method !== 0) throw new Error("Compressed .nano members are unsupported; expected stored shards.");
      let compressedSize = view.getUint32(cursor + 20, true);
      const nameLength = view.getUint16(cursor + 28, true);
      const extraLength = view.getUint16(cursor + 30, true);
      const commentLength = view.getUint16(cursor + 32, true);
      let localOffset = view.getUint32(cursor + 42, true);
      const name = new TextDecoder().decode(central.subarray(cursor + 46, cursor + 46 + nameLength));
      const extra = central.subarray(cursor + 46 + nameLength, cursor + 46 + nameLength + extraLength);
      if (compressedSize === 0xffffffff || localOffset === 0xffffffff) {
        let extraCursor = 0;
        while (extraCursor + 4 <= extra.length) {
          const id = new DataView(extra.buffer, extra.byteOffset + extraCursor, 4).getUint16(0, true);
          const length = new DataView(extra.buffer, extra.byteOffset + extraCursor, 4).getUint16(2, true);
          if (id === 0x0001) {
            let valueCursor = extraCursor + 4;
            if (view.getUint32(cursor + 24, true) === 0xffffffff) valueCursor += 8;
            if (view.getUint32(cursor + 20, true) === 0xffffffff) { compressedSize = safeNumber(new DataView(extra.buffer, extra.byteOffset + valueCursor, 8).getBigUint64(0, true)); valueCursor += 8; }
            if (view.getUint32(cursor + 42, true) === 0xffffffff) localOffset = safeNumber(new DataView(extra.buffer, extra.byteOffset + valueCursor, 8).getBigUint64(0, true));
            break;
          }
          extraCursor += 4 + length;
        }
      }
      entries.set(name, { size: compressedSize, localOffset });
      cursor += 46 + nameLength + extraLength + commentLength;
    }
    return new NanoZipIndex(source, entries);
  }

  async readManifest() { return this.read("nano-format.json"); }

  async readShard(shard) { return this.read(shard.path); }

  async read(path) {
    const entry = this.entries.get(path);
    if (!entry) throw new Error(`Missing .nano member: ${path}`);
    const header = await this.source.read(entry.localOffset, entry.localOffset + 30);
    const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
    if (view.getUint32(0, true) !== 0x04034b50) throw new Error(`Invalid local ZIP header: ${path}`);
    const dataStart = entry.localOffset + 30 + view.getUint16(26, true) + view.getUint16(28, true);
    return this.source.read(dataStart, dataStart + entry.size);
  }
}

class NanoBinaryIndex {
  constructor(source, manifest, prefixOffset, dataOffset) {
    this.source = source;
    this.manifest = manifest;
    this.prefixOffset = prefixOffset;
    this.dataOffset = dataOffset;
    this.formatVersion = 2;
  }

  static async open(source) {
    const header = await source.read(0, 40);
    const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
    const magic = new TextDecoder().decode(header.subarray(0, 8));
    const version = view.getUint32(8, true);
    const flags = view.getUint32(12, true);
    const manifestSize = safeNumber(view.getBigUint64(16, true));
    const prefixSize = safeNumber(view.getBigUint64(24, true));
    const dataOffset = safeNumber(view.getBigUint64(32, true));
    if (magic !== NANO_V2_MAGIC || version !== 2 || flags !== 0) throw new Error("Unsupported Nano binary header.");
    const prefixOffset = 40 + manifestSize;
    if (dataOffset !== prefixOffset + prefixSize) throw new Error("Nano v2 section offsets are inconsistent.");
    const manifestBytes = await source.read(40, prefixOffset);
    const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
    if (manifest.gguf_prefix_size_bytes !== prefixSize) throw new Error("Nano v2 prefix size does not match the manifest.");
    return new NanoBinaryIndex(source, manifest, prefixOffset, dataOffset);
  }

  async readManifest() {
    return new TextEncoder().encode(JSON.stringify(this.manifest));
  }

  async readPrefix() {
    return this.source.read(this.prefixOffset, this.prefixOffset + this.manifest.gguf_prefix_size_bytes);
  }

  async readShard(shard) {
    return this.source.read(this.dataOffset + shard.offset_bytes, this.dataOffset + shard.offset_bytes + shard.size_bytes);
  }
}

function safeNumber(value) {
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number < 0) throw new Error("This browser cannot address this .nano archive size.");
  return number;
}

function formatBytes(bytes) {
  return bytes < 1024 ** 3 ? `${(bytes / 1024 ** 2).toFixed(0)} MB` : `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}
