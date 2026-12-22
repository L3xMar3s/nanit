import { JSON_WORDS, vocabularyWords } from "./nano-json.js";
import { streamPlan } from "./nano-plan.js";
import { configureCompaction } from "./nano-compact.js";

const MiB=1024**2;

// WebGPU has no free-VRAM counter. Treat deviceMemory as a conservative
// system-memory hint, then enforce binding limits and check real allocations.
export function memoryPlan(adapter,device,model,config,graph,options,settings,attempt,profile) {
  const params = new URLSearchParams(options);
  if (settings.context !== undefined) params.set("context", String(settings.context));
  const mode = params.get("kv") ?? settings.quantization ?? "fp16";
  if (!["fp16","q8","auto"].includes(mode)) throw Error("Invalid KV quantization");
  // Select once before allocating pages. A live cache never changes representation.
  function candidate(format) {
    params.set("kv",format);
    const plan = fit(adapter,device,model,config,graph,params,settings,attempt,profile);
    if (plan) plan.quantization = {requested:mode, kv:format, weights:"A4B128"};
    return plan;
  }
  if (mode !== "auto") return candidate(mode);
  let half;
  try { half = candidate("fp16"); }
  catch (error) {
    if (!/KV plan exceeds|No GPU plan fits|Invalid Nano option context|Insufficient attention scratch budget/.test(error.message)) throw error;
    return candidate("q8");
  }
  if (!half || !half.memory.contextLimited || half.window) return half;
  try {
    const compact = candidate("q8");
    return compact?.context > half.context ? compact : half;
  } catch (error) {
    half.quantization.fallback = error.message;
    return half;
  }
}

function fit(adapter,device,model,config,graph,options,settings,attempt,profile) {
  const hint = navigator.deviceMemory;
  const budgetMiB = settings.gpuBudgetMiB ?? Math.min(4096,Math.max(768,(hint || 6)*512));
  if (!Number.isSafeInteger(budgetMiB) || budgetMiB<1 || budgetMiB>65536) throw Error("Invalid gpuBudgetMiB");
  const budgetBytes = budgetMiB*MiB;
  const tensors = new Set(graph.nodes.map(n => n.op==="embedding"
    ? n.weight ?? config.roles[n.role ?? "token_embedding"] : n.weight).filter(Boolean));
  let weightBytes=0;
  for (const name of tensors) weightBytes+=model.findTensor(name).payload_bytes;
  const reserveBytes = Math.max(32*MiB,Math.ceil(budgetBytes*0.06));
  const available = budgetBytes-weightBytes-reserveBytes;
  if (available<MiB) throw Error("GPU budget cannot hold weights and safety reserve. Increase gpuBudgetMiB or use a smaller model.");
  const params = new URLSearchParams(options);
  const requested = Number(params.get("kvBudgetMiB") ?? 2048);
  if (!Number.isSafeInteger(requested) || requested<1 || requested>65536) throw Error("Invalid kvBudgetMiB");
  // On actual OOM release the old device and retry with a smaller arena.
  let cap = Math.floor(Math.min(available/MiB,requested)/2**attempt);
  if (attempt) {
    const previous = Number(params.get("prefillBatchSize") ?? 512);
    params.set("prefillBatchSize",String(Math.min(previous,attempt===1?64:8)));
  }
  for (let tries=0; tries<5 && cap>0;tries++) {
    params.set("kvBudgetMiB",String(cap));
    const plan = streamPlan(adapter,device,model,config,graph,params);
    if (!plan) return null;
    configureCompaction(settings.kvCompaction ?? params.get("kvCompaction"),plan,!profile);
    const c=plan.kvCompaction;
    const keep=c ? Math.max(c.targetLen,Math.min(1024,plan.context)) : 0;
    const compactionBytes=c ? 4*(2*plan.context+2*keep+2*keep*plan.kv*plan.words+
      (c.mode==="h2o" ? (plan.context+keep)*plan.heads : 1)+1) : 0;
    const vocab=model.findTensor(plan.output).dimensions[1];
    const scratchBytes=plan.workspaceBytes+compactionBytes+plan.pages*4+
      (vocab+JSON_WORDS+vocabularyWords(model.metadata["tokenizer.ggml.tokens"],vocab))*4;
    const estimateBytes=weightBytes+scratchBytes+plan.kvBytes+reserveBytes;
    if (estimateBytes<=budgetBytes) {
      plan.memory={budgetBytes,weightBytes,scratchBytes,reserveBytes,estimateBytes,attempt,
        contextLimited:plan.context<plan.nativeContext && !options.has("context")};
      return plan;
    }
    cap=Math.min(cap-1,Math.floor((available-scratchBytes)/MiB));
  }
  throw Error("No GPU plan fits the memory budget. Reduce context or increase gpuBudgetMiB.");
}
