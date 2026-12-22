import { inspectGraph, lowerStream } from "./nano-program.js";

// Match the tensor contract, independent of the model name or GPU vendor.
export function streamPlan(adapter, device, model, config, graph, options) {
  const { maxStorageBufferBindingSize, maxBufferSize, minStorageBufferOffsetAlignment,
    maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupStorageSize,
    maxComputeWorkgroupsPerDimension, maxStorageBuffersPerShaderStage } = device.limits;
  const limits = { maxStorageBufferBindingSize, maxBufferSize, minStorageBufferOffsetAlignment,
    maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupStorageSize,
    maxComputeWorkgroupsPerDimension, maxStorageBuffersPerShaderStage };
  const threads = Math.min(maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup);
  const binding = Math.min(maxBufferSize, maxStorageBufferBindingSize);
  const info = inspectGraph(model,config,graph);
  const ir = lowerStream(info,binding);
  if (!ir || threads < 256 || maxComputeWorkgroupStorageSize < 16384 || maxStorageBuffersPerShaderStage < 8) return null;
  const {hidden,layers,heads,kv,dim,ffn,theta,epsilon,qkEpsilon,normalizeQK,ropeLayout,
    embedding,output,vocab,program,activation} = ir;
  const queryWidth = heads*dim, kvWidth = kv*dim;
  const transformQK = normalizeQK || ropeLayout === "neox";
  if (dim < 8 || dim%8 || dim > threads || queryWidth%128 || kvWidth%32 ||
      queryWidth/2 > maxComputeWorkgroupsPerDimension || hidden%128 || ffn%128 ||
      ffn > maxComputeWorkgroupsPerDimension || vocab%8 || vocab/8 > maxComputeWorkgroupsPerDimension) return null;
  const nativeContext = graph.contextLength ?? config.contextLength;
  if (!Number.isSafeInteger(nativeContext) || nativeContext < 3) throw Error("Invalid Nano context length");
  let zeroWidth=0, rmsWidth=hidden, largestWidth=queryWidth;
  for (const op of program.commands) {
    if (op.kind==="project" && op.inputs.length===1) zeroWidth=Math.max(zeroWidth,op.width);
    if (op.kind==="norm") rmsWidth=Math.max(rmsWidth,op.width);
    if (op.kind!=="head") largestWidth=Math.max(largestWidth,op.width);
  }
  if (largestWidth/4 > maxComputeWorkgroupsPerDimension) return null;
  const activationWidth = program.slots.reduce((sum,width) => sum + width,queryWidth+zeroWidth);

  const integer = (name, fallback, min, max) => {
    const n = Number(options.get(name) ?? fallback);
    if (!Number.isSafeInteger(n) || n < min || n > max) throw Error("Invalid Nano option "+name);
    return n;
  };
  // Explicit extrapolation only. Absolute positions must still be exact in f32.
  const budget = integer("kvBudgetMiB",2048,1,65536)*1048576;
  const format = options.get("kv") ?? "fp16";
  if (!["fp16","q8"].includes(format)) throw Error("Expected kv=fp16 or kv=q8");
  const words = format==="q8" ? 1+dim/4 : dim/2;
  const pageBytes = Math.ceil(128*kv*words*4/minStorageBufferOffsetAlignment)*minStorageBufferOffsetAlignment;
  // The advertised context is a logical limit, not a reservation request.
  // Never shrink an explicit request or a circular model's logical horizon.
  const maxPages = Math.floor(Math.min(binding, budget / (2 * layers)) / pageBytes);
  const automatic = Number(options.get("window")) > 0 ? nativeContext :
    Math.min(nativeContext, 128 * Math.min(maxPages, 512));
  const context = integer("context", automatic, 3, 2**24-1);
  // Fix the rotation basis for the entire cache lifetime, including prefix reuse.
  const rope = options.get("rope") ?? "native";
  if (!["native","ntk"].includes(rope)) throw Error("Expected rope=native or rope=ntk");
  const ropeFactor = Number(options.get("ropeFactor") ?? Math.max(1,context/nativeContext));
  if (!Number.isFinite(ropeFactor) || ropeFactor<1 || ropeFactor>64 ||
      (options.has("ropeFactor") && rope!=="ntk")) throw Error("Invalid NTK scaling factor");
  const effectiveTheta = rope==="ntk" ? theta * ropeFactor ** (dim/(dim-2)) : theta;
  const window = integer("window",0,0,context);
  const sinks = integer("sinks",window ? Math.min(4,context-window) : 0,0,window ? context-window : 0);
  let attention = options.get("attention") ?? (window ? "tiled" : "flash");
  if (!["flash","tiled"].includes(attention) || (window && attention==="flash"))
    throw Error("Flash prefill requires full attention. Use attention=tiled with a circular window.");
  const visible = window ? window+sinks : context;
  const splits = Math.ceil(visible/128);
  const dequant = options.get("dequant") ?? "fp16";
  if (!["reference","fp16"].includes(dequant)) throw Error("Invalid dequant precision");
  // Extra slots protect the oldest live keys from writes later in a chunk or burst.
  const slots = Math.min(context, visible+64);
  const pages = Math.ceil(slots/128);
  const poolBytes = pages*pageBytes;
  const kvBytes = poolBytes*layers*2;
  if (poolBytes>binding || kvBytes>budget || splits>Math.min(512,maxComputeWorkgroupsPerDimension))
    throw Error("KV plan exceeds device or memory budget. Reduce context or set window, kv=q8 or kvBudgetMiB.");
  // The circular arena protects only 64 speculative writes. Full flash
  // attention can safely process a larger block with bounded split storage.
  const precision = options.get("activations") ?? "auto";
  if (!["auto","f32","f16"].includes(precision)) throw Error("Invalid activation precision");
  const useHalf = precision!=="f32" && device.features?.has("shader-f16") && rmsWidth<=4096;
  const activationType = useHalf ? "f16" : "f32";
  const activationBytes = useHalf ? 2 : 4;
  const precisionFallback = useHalf || precision==="f32" ? null :
    (rmsWidth>4096 ? "FP32 RMS pipeline required for this width" : "shader-f16 unavailable");
  // A 128-wide FP32 panel would exceed the WebGPU 16 KiB minimum.
  const halfPanel = !!useHalf && format==="fp16";
  // Other widths use the same tiled attention dispatch, one output per lane.
  const pairedTiles = dim === 64 || dim === 128;
  if (!pairedTiles || (dim > 64 && !halfPanel)) attention="tiled";
  const scratchSplits = attention==="flash" ? Math.min(8,splits) : splits;
  const sizes = [512,256,128,64,32,8];
  const requested = Number(options.get("prefillBatchSize") || 512);
  if (!sizes.includes(requested)) throw Error("Invalid prefill batch size");
  const batch = sizes.find(n => {
    if (n>requested || (n>64 && (attention!=="flash" || n>context))) return false;
    const rows=Math.max(n,32);
    const scratch=Math.max(splits,n*scratchSplits)*heads*(dim+2)*4;
    const activations=rows*(activationBytes*activationWidth+(format==="q8"?kvWidth*4:0));
    return (n+8)*4<=(device.limits.maxUniformBufferBindingSize ?? 16384) &&
      Math.max(rows*largestWidth*activationBytes,rows*kvWidth*2,scratch)<=binding &&
      activations+scratch<=budget/4;
  });
  if (!batch) throw Error("Insufficient attention scratch budget");
  const wide=kvWidth%64===0 && activationType==="f16" && attention==="flash" && format==="fp16" &&
    batch>=64 && threads>=256 && maxComputeWorkgroupStorageSize>=16384;
  const gemmTile=wide ? 64 : 32;
  // Opt in only on the 64x64 fp16 path. Compact loads remain the control.
  const gemmInputBits=wide && options.get("gemmInputBits")==="128" ? 128 : activationBytes*32;
  const flashRows=wide && dim===64 ? 32 : 16;
  const workspaceBytes = Math.max(32,batch)*(activationBytes*activationWidth+(format==="q8"?kvWidth*4:0))
    + Math.max(splits,batch*scratchSplits)*heads*(dim+2)*4;
  const plan = {workspaceBytes,activation, zeroWidth, rmsWidth, qkEpsilon:qkEpsilon ?? epsilon, slotCount:program.slots.length,
    commandCount:program.commands.length,headSize:dim,pairedTiles,queryWidth,kvWidth,normalizeQK,transformQK,ropeLayout,halfPanel,gemmTile,gemmInputBits,flashRows,limits, binding, subgroupsAvailable:adapter.features.has("subgroups"), reduction:"shared",
    activationType, activationBytes, precisionFallback, dequant, argmaxThreads:Math.min(threads >= 512 ? 512 : 256,vocab < 32768 ? 128 : 512),
    dotThreads:[256,128,64].find(n => n<=threads && n*32<=maxComputeWorkgroupStorageSize &&
      vocab%(n/16)===0 && (n<=128 || hidden>=4096)),
    hidden, layers, heads, kv, ffn, theta:effectiveTheta, nativeTheta:theta, rope, ropeFactor:rope==="ntk"?ropeFactor:1, epsilon, embedding, output, batch,
    context, nativeContext, extrapolated:context>nativeContext,
    attention, scratchSplits, window, sinks, visible, slots, pages, pageBytes, poolBytes, kvBytes, splits, format, words};
  // Keep the full instruction list local to the worker, out of READY reports.
  Object.defineProperty(plan,"program",{value:program});
  return plan;
}
