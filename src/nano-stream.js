import { JSON_WORDS, packVocabulary, prepareJson } from "./nano-json.js";
import { makeCompactor } from "./nano-compact.js";

// Compile on the target device before uploading model tensors. No weights
// or KV arenas are required to validate a manifest's shader specializations.
export async function compileStreamPipelines(d, plan, eosId, probe = false) {
  const {hidden, ffn, theta, argmaxThreads, window, sinks, slots, visible, splits, words} = plan;
  const {headSize, queryWidth, kvWidth, transformQK, normalizeQK, ropeLayout, halfPanel} = plan;
  const q8 = plan.format === "q8", flash = plan.attention === "flash";
  const pages = await fetch(new URL("./nano-pages.wgsl",import.meta.url));
  if (!pages.ok) throw Error("Failed to load KV page shader");
  const common = await pages.text();
  const layout = "const RING="+!!window+"; const SINKS="+sinks+"u; const PERIOD="+(slots-sinks)+
    "u; const VISIBLE="+visible+"u; const SPLITS="+splits+"u; const WORDS="+words+"u;\n";
  const {dotThreads,dequant} = plan;
  const precision = plan.activationType==="f16"
    ? "enable f16; alias Activation=f16;\n" : "alias Activation=f32;\n";
  const policy=plan.kvCompaction;
  const watch=policy && (policy.eosDiagnostics || policy.repetitionPenalty>1);
  const {gemmTile,flashRows}=plan;
  const constants = precision + layout + common + `
    alias Panel = ${halfPanel ? "f16" : "f32"};
    const GEMM = ${gemmTile}u;
    const FLASH_ROWS = ${flashRows}u;
    const PROMPT_VECTORS = ${plan.batch/4}u;
    const DOT_THREADS = ${dotThreads}u;
    const HALF = ${dequant==="fp16"};
    const BATCH_ROWS = ${Math.max(32,plan.batch)}u;
    const RMS_WIDTH = ${Math.min(4096,plan.rmsWidth)}u;
    const H = ${hidden}u;
    const F = ${ffn}u;
    const BLOCKS = H/128u;
    const HEAD = ${headSize}u;
    const REDUCTION = ${2 ** Math.ceil(Math.log2(headSize))}u;
    const Q_WIDTH = ${queryWidth}u;
    const KV_WIDTH = ${kvWidth}u;
    const Q8 = ${q8};
    const TRANSFORM_QK = ${transformQK};
    const NORMALIZE_QK = ${normalizeQK};
    const NEOX = ${ropeLayout==="neox"};
    const RMS_EPS:f32 = ${plan.qkEpsilon};
    const GELU = ${plan.activation === "gelu_multiply"};
    const ATTN_SCALE:f32 = ${1/Math.sqrt(headSize)};
    const THETA:f32 = ${theta};
  `;
  const compile = async (file, names, masked=false) => {
    const response = await fetch(new URL(file, import.meta.url));
    if (!response.ok) throw Error("Failed to load " + file);
    let code = await response.text();
    if (file.endsWith("nano-stream.wgsl")) {
      // Remove the unused binding and all f16 types on the compact path.
      if (plan.kvCompaction) {
        // Physical row for KV addressing, original global position for RoPE.
        code=code.replace("const COMPACT_KV=false;", "const COMPACT_KV=true;");
      }
      const wideInput = gemmTile === 64 && plan.gemmInputBits === 128;
      code = code.replace(/\/\/ BEGIN wide input([\s\S]*?)\/\/ ELSE compact input([\s\S]*?)\/\/ END input/,
        wideInput ? "$1" : "$2");
    }
    if (file.endsWith("argmax.wgsl")) {
      code = code.replace("const ARG_THREADS = 256u;", "const ARG_THREADS = "+argmaxThreads+"u;");
    }
    if (watch && file.endsWith("nano-argmax.wgsl")) {
      const ext=await fetch(new URL("./nano-stop.wgsl",import.meta.url));
      if(!ext.ok)throw Error("Cannot load EOS monitor");
      code=code.replace("let value = logits[i];","let value = candidate(i,logits[i]);")
        .replace("    selected[8u + selected[7]]", "    observe(bestIndices[0],bestValues[0]);\n    selected[8u + selected[7]]")
        .replaceAll("  selectBest(lane);","  selectBest(lane); storageBarrier();");
      code+="\nconst PENALTY:f32="+policy.repetitionPenalty+"; const EOS_ID="+eosId+"u;\n"+await ext.text();
    }
    if (masked) {
      const ext=await fetch(new URL("./nano-json.wgsl",import.meta.url));
      if(!ext.ok)throw Error("Cannot load JSON transitions");
      if(!code.includes("if (value > best || (value == best && i < index))") || !code.includes("    selected[8u + selected[7]]"))
        throw Error("Incompatible JSON argmax shader");
      // Check grammar only for candidates that could beat the lane's winner.
      code=code.replace("if (value > best || (value == best && i < index))",
        "if ((value > best || (value == best && i < index)) && jsonTransition(i).x != 0u)")
        .replace("    selected[8u + selected[7]]","    commitJson(bestIndices[0]);\n    selected[8u + selected[7]]");
      if(!watch)code=code.replaceAll("  selectBest(lane);","  selectBest(lane); storageBarrier();");
      code+="\n"+await ext.text();
    }
    if (file.endsWith("nano-tiled.wgsl")) {
      // Packed half pairs already have the desired bit layout. Avoid a
      // float unpack/repack round trip when copying KV to the shared panel.
      for (const [label,buf,loader] of [["Key","k","key4"],["Value","v","value4"]]) {
        const load = halfPanel
          ? "bitcast<vec4<f16>>(vec2("+buf+"[b+2u*i],"+buf+"[b+2u*i+1u]))"
          : "vec4<Panel>("+loader+"(b,i))";
        code+="\nfn loadPanel"+label+"(b:u32,i:u32)->vec4<Panel>{return "+load+";}";
      }
    }
    const module = d.createShaderModule({ code: constants + code });
    return Promise.all(names.map(entryPoint => d.createComputePipelineAsync({
      layout: "auto", compute: { module, entryPoint }
    })));
  };
  if (probe) {
    const [[head],[select]] = await Promise.all([
      compile("./nano-stream.wgsl",["lmHead"]), compile("./nano-argmax.wgsl",["argmax"])
    ]);
    return {head,select};
  }
  const pipelines = await Promise.all([
    compile("./nano-stream.wgsl", ["embedding", "qkv", "swiglu", "projectAdd", "lmHead",
      "prefillQkv", "prefillSwiGLU", "prefillAdd", "prefillKV", "cachedRms", "retireSuffix", "residualAdd", "siluMultiply", "geluMultiply", ...(transformQK ? ["transformHeads"] : [])]),
    compile("./nano-argmax.wgsl", ["advance"]),
    compile("./nano-tiled.wgsl", ["tileAttention", "mergeAttention", ...(flash ? ["flashPrefill"] : plan.pairedTiles ? ["tileFour"] : []), ...(flash && !q8 ? ["decodePage"] : [])]),
    q8 ? compile("./nano-q8.wgsl",["compress"]) : [],
    compile("./nano-argmax.wgsl",["advance"],true)
  ]);
  return { pipelines, constants, watch: !!watch, trace: !!policy?.eosDiagnostics };
}

// Persistent single-request decode plan for the manifest-defined A4B128 graph.
// Activations are reused only after their final consumer in dispatch order.
export class NanoStream {
  constructor(weights) {
    this.weights = weights;
    this.device = weights.device;
    this.buffers = [];
    this.ops = [];
  }

  dispose() {
    this.profiler?.queries.destroy();
    for (const buffer of this.buffers) buffer.destroy();
    this.buffers.length = this.ops.length = 0;
  }

  async prepare() {
    const { weights: w, device: d } = this;
    const {hidden, ffn, heads, kv, layers, gemmTile, flashRows} = w.plan;
    const {window, visible, splits} = w.plan;
    this.visible = visible;
    this.flash = w.plan.attention==="flash";
    this.scratchSplits = w.plan.scratchSplits;
    const pages = w.graph.kvCache.pageTable;
    const {headSize, queryWidth, kvWidth, transformQK, normalizeQK} = w.plan;
    const q8 = w.plan.format === "q8";
    const rows = w.plan.dotThreads/16;
    w.streamPipelines ??= compileStreamPipelines(d, w.plan, w.eosId);
    const { pipelines, constants, watch, trace } = await w.streamPipelines;
    this.trace = trace;
    this.watch = watch;
    if(watch && (!Number.isInteger(w.eosId) || w.eosId<0 || w.eosId>=w.projections.get(w.plan.output).rows))
      throw Error("EOS monitoring requires a valid tokenizer EOS ID");
    const [[embedding, qkv, swiglu, projectAdd, lmHead, q, gate, project, kvOnly, cachedRms, retireSuffix, residualAdd, siluMultiply, geluMultiply, transformHeads], [advance], tiledOps, [compress], [maskedAdvance]] = pipelines;
    const prefillPipelines = new Map([[qkv,q],[swiglu,gate],[projectAdd,project]]);
    const U = GPUBufferUsage;
    const alloc = (words = hidden, usage = U.STORAGE) => {
      const buffer = d.createBuffer({ size: words * 4, usage });
      this.buffers.push(buffer);
      return buffer;
    };
    this.batch = w.plan.batch;
    this.upload = new Uint32Array(8+this.batch);
    const state = this.state = alloc(this.upload.length+(watch?74:0), U.UNIFORM | U.STORAGE | U.COPY_SRC | U.COPY_DST);
    this.readback = alloc(this.trace?16:8, U.MAP_READ | U.COPY_DST);
    const capacity = w.graph.kvCache.layers.get(0).capacity;
    const batch = Math.max(32, this.batch);
    const vector = (width=hidden) => alloc(batch * width * w.plan.activationBytes/4);
    const { commands, slots } = w.plan.program;
    const buffers = slots.map(vector);
    const query = vector(queryWidth);
    const zero = w.plan.zeroWidth ? vector(w.plan.zeroWidth) : null;
    const tempK = q8 ? alloc(batch*kvWidth/2) : null;
    const tempV = q8 ? alloc(batch*kvWidth/2) : null;
    const scores = alloc(Math.max(splits,this.batch*this.scratchSplits)*heads*(headSize+2));
    const uniforms = new Map();
    function rmsParams(epsilon,width) {
      const key = width + "/" + epsilon;
      if (!uniforms.has(key)) {
        const params = alloc(4, U.UNIFORM | U.COPY_DST);
        const data = new Uint32Array([width,0,0,0]);
        new Float32Array(data.buffer)[1] = epsilon;
        d.queue.writeBuffer(params,0,data);
        uniforms.set(key,params);
      }
      return uniforms.get(key);
    }
    this.body = [];
    this.retirePipeline = retireSuffix;
    this.retireGroups = [];
    const addOp = (pipeline, buffers, x, y = 1, slot = 0) => {
      const entries = [];
      buffers.forEach((buffer,binding) => {
        if (buffer) entries.push({binding, resource:{buffer}});
      });
      const group = d.createBindGroup({layout:pipeline.getBindGroupLayout(slot), entries});
      const op = {pipeline, group, x, y, slot, merge:pipeline === tiledOps[1]};
      // Keep tileAttention for the short prefill fallback (dispatch Z > 1).
      if (pipeline===tiledOps[0] && tiledOps[3]) {
        const decode=tiledOps[3];
        const bindings=entries.map(e=>e.binding===1 ? {...e,binding:7} : e);
        this.ops.push({...op,pipeline:decode,group:d.createBindGroup({
          layout:decode.getBindGroupLayout(0),entries:bindings
        })});
      } else this.ops.push(op);
      const packed = prefillPipelines.get(pipeline);
      if (packed) {
        // Batched GEMM reads aligned vectors, decode uses scalar indexing.
        entries.find(e=>e.binding===1).binding=12;
        if (pipeline !== qkv) entries.unshift({binding:0,resource:{buffer:state}});
        this.body.push({pipeline:packed, group:d.createBindGroup({layout:packed.getBindGroupLayout(slot), entries}),
          x: (packed===kvOnly ? kvWidth : pipeline===qkv ? queryWidth : pipeline===swiglu ? 2*ffn : x*rows)/gemmTile,
          y: packed===kvOnly ? 2 : y, slot, gemm:true, tile:gemmTile});
      } else if (pipeline === tiledOps[0] && !window && w.plan.pairedTiles) {
        const attention = tiledOps[2];
        this.body.push({pipeline:attention, group:d.createBindGroup({layout:attention.getBindGroupLayout(0), entries:this.flash ? entries.filter(e=>e.binding!==5) : entries}),
          x, y, slot, tile:this.flash ? flashRows : 4, flash:this.flash, fallback:op});
      } else this.body.push(op);
    };
    const matrix = name => w.projections.get(name).weightBuffer;
    // Resolve the complete program once. Decode only replays bound dispatches.
    const stream=this;
    const kernels = {
      embedding(op, inputs, out) {
        addOp(embedding,[state,null,matrix(op.weight),null,null,out],hidden/128);
      },
      norm(op,[input],out) {
        const scale = w.vectors.get(op.weight), params = rmsParams(op.epsilon,op.width);
        if (op.width<=4096) addOp(cachedRms,[null,input,scale,null,null,out,null,null,null,null,params],1);
        else addOp(w.ops.pipelines.rms,[input,scale,out,params],1);
      },
      gate(op,[input],out) {
        addOp(swiglu,[null,input,matrix(op.gate),matrix(op.up),null,out],ffn);
      },
      project(op,[input,skip],out) {
        addOp(projectAdd,[null,input,matrix(op.weight),null,null,out,null,null,skip ?? zero],op.width/rows);
      },
      add(op,[left,right],out) {
        addOp(residualAdd,[null,left,null,null,null,out,null,null,right],op.width/128);
      },
      silu_multiply(op,[left,right],out) {
        addOp(siluMultiply,[null,left,null,null,null,out,null,null,right],op.width/128);
      },
      gelu_multiply(op,[left,right],out) {
        addOp(geluMultiply,[null,left,null,null,null,out,null,null,right],op.width/128);
      },
      attention: (op,[input],out) => {
        const {keys,values} = w.graph.kvCache.layers.get(op.layer);
        if (!window) this.retireGroups.push(d.createBindGroup({
          layout:retireSuffix.getBindGroupLayout(0),
          entries:[state,keys,values,pages].map((buffer,i)=>({binding:[0,6,7,9][i],resource:{buffer}}))
        }));
        // No subsequent KV write can depend on the final attention output.
        const last = op.layer === layers-1;
        if (last) prefillPipelines.set(qkv,kvOnly);
        addOp(qkv,[state,input,matrix(op.q),matrix(op.k),matrix(op.v),query,
          tempK ?? keys,tempV ?? values,null,pages],queryWidth/2,3);
        if (transformQK) {
          const qScale = normalizeQK ? w.vectors.get(op.qNorm) : matrix(op.q);
          const kScale = normalizeQK ? w.vectors.get(op.kNorm) : matrix(op.k);
          addOp(transformHeads,[state,null,qScale,kScale,null,query,tempK ?? keys,null,null,pages],heads+kv);
          if (last) this.body[this.body.length-1]={...this.body.at(-1),x:kv};
        }
        if (q8) addOp(compress,[state,tempK,tempV,keys,values,null,null,null,null,pages],kv,2);
        if (last) this.prefillOps = this.body.length;
        addOp(tiledOps[0],[query,keys,values,scores,null,out,state,null,null,pages],heads,0);
        addOp(tiledOps[1],[null,null,null,scores,null,out,state],heads);
      },
      head(op,[input]) {
        const head = w.projections.get(op.weight);
        const logits = alloc(head.rows);
        addOp(lmHead,[null,input,head.weightBuffer,null,null,null,null,null,null,null,null,logits],head.rows/rows);
        addOp(advance,[logits,state],1);
        stream.advance=advance;
        stream.vocab=head.rows;
        stream.grammar=alloc(JSON_WORDS,U.STORAGE|U.COPY_DST);
        prepareJson(w.tokenizer,w.eosId);
        const bytes=packVocabulary(w.tokenizer,head.rows);
        const vocab=alloc(bytes.length,U.STORAGE|U.COPY_DST);
        d.queue.writeBuffer(vocab,0,bytes);
        stream.masked={pipeline:maskedAdvance,slot:0,x:1,y:1,
          group:d.createBindGroup({layout:maskedAdvance.getBindGroupLayout(0),
            entries:[logits,state,stream.grammar,vocab].map((buffer,binding)=>({binding,resource:{buffer}}))})};
      }
    };
    for (const op of commands) kernels[op.kind](op,op.inputs.map(i => buffers[i]),buffers[op.dest]);
    this.body.length = this.prefillOps;
    const compact=this.compact=w.plan.kvCompaction
      ? await makeCompactor(w,state,query,scores,alloc,constants) : null;
    if(compact?.scores){
      let layer=0;
      this.scoredOps=this.ops.flatMap(op=>op.merge?[op,compact.scoring[layer++]]:[op]);
      layer=0;
      for(const op of this.body) if(op.merge) op.seed=compact.scoring[layer++];
    }
    if (w.profileStages) {
      this.profiler = new StageTimer(d,alloc,this.ops.length+(compact?.ops.length??0)+(compact?.scoring.length??0),new Map([
        ...(compact?.stages??[]),
        [siluMultiply,"gateUp"],[geluMultiply,"gateUp"],[residualAdd,"residual"],[embedding,"embedding"],[cachedRms,"rms"],[w.ops.pipelines.rms,"rms"],
        [transformHeads,"qkNormRope"],[qkv,"qkv"],[q,"qkv"],[kvOnly,"qkv"],[compress,"kvPack"],
        ...tiledOps.map(p=>[p,"attention"]),[projectAdd,"outputAndDown"],[project,"outputAndDown"],
        [gate,"gateUp"],[swiglu,"gateUp"],[lmHead,"head"],[advance,"argmax"],[maskedAdvance,"argmax"]
      ]));
    }
    this.params = new Uint32Array([heads,kv,headSize,0,capacity,0,0,0]);
  }

  async retireSuffix(begin,end) {
    if (!this.retireGroups.length || begin>=end) return null;
    const start=performance.now();
    const d=this.device;
    d.queue.writeBuffer(this.state,12,new Uint32Array([begin,end]));
    const encoder=d.createCommandEncoder();
    const pass=encoder.beginComputePass();
    pass.setPipeline(this.retirePipeline);
    for(const group of this.retireGroups){
      pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(Math.ceil((end-begin)/4),this.weights.plan.kv);
    }
    pass.end();
    d.queue.submit([encoder.finish()]);
    await d.queue.onSubmittedWorkDone();
    return performance.now()-start;
  }

  prefill(tokens, position, signal, tail=false) {
    if (!tokens.length || tokens.length > this.batch || position + tokens.length > this.params[4]) {
      throw Error("Invalid prompt chunk");
    }
    const layers = this.weights.graph.kvCache.layers;
    for (const layer of layers.values()) {
      if (layer.totalTokens !== position) throw Error("Stale prefill position");
    }
    signal?.throwIfAborted();
    const data = this.upload;
    data.set(this.params);
    if(this.compact){
      data[2]=this.compact.dropped;
      position-=data[2];
    }
    data[3] = position + 1;
    const flash = this.flash && position+tokens.length>128;
    if (flash) data[5] = Math.min(this.scratchSplits, Math.ceil((position+tokens.length)/512));
    data[6] = tokens[0];
    data[7] = tokens.length;
    data.set(tokens, 8);
    // writeBuffer snapshots this range. Queue order protects it from the
    // next upload while the worker encodes the following block.
    this.device.queue.writeBuffer(this.state, 0, data, 0, 8+tokens.length);
    const encoder = this.device.createCommandEncoder();
    this.compact?.begin(encoder);
    const seed=tail && flash && this.compact?.scores && this.compact.seedPrefill &&
      this.params[4]-data[2]>=this.compact.highWatermark;
    const pass = this.profiler?.sample(encoder,"prefill",position,tokens.length,seed)
      ?? encoder.beginComputePass();
    for (const entry of this.body) {
      const op = this.flash && !flash && entry.fallback ? entry.fallback : entry;
      if (op.merge && Math.min(position+tokens.length,this.visible) <= 128) continue;
      pass.setPipeline(op.pipeline);
      pass.setBindGroup(op.slot, op.group);
      if (op.gemm || op.flash) {
        // Adjacent token blocks reuse either the same Q4 weights or the same KV head.
        pass.dispatchWorkgroups(Math.ceil(tokens.length/op.tile),op.y || data[5],op.x);
      } else pass.dispatchWorkgroups(op.x, op.y || data[5] || Math.ceil(Math.min(position+tokens.length,this.visible)/128), Math.ceil(tokens.length / (op.tile ?? 1)));
      if(seed && op.seed){
        pass.setPipeline(op.seed.pipeline);
        pass.setBindGroup(0,op.seed.group);
        pass.dispatchWorkgroups(op.seed.x,Math.ceil((position+tokens.length)/128));
      }
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    // Queue order makes these positions available to subsequent submissions.
    for (const layer of layers.values()) layer.totalTokens += tokens.length;
    return this.device.queue.onSubmittedWorkDone();
  }

  async run(token, position, count, signal, decode=false, constraint=null) {
    const {device, state, readback, params} = this;
    const cache = this.weights.graph.kvCache;
    if (this.busy || count < 1 || count > 8 || position + count > params[4]) throw Error("Invalid decode range");
    for (const layer of cache.layers.values()) {
      if (layer.totalTokens !== position) throw Error("Stale decode position");
    }
    signal?.throwIfAborted();
    if (constraint && !decode) device.queue.writeBuffer(this.grammar,0,constraint.data);
    const start = performance.now();
    const c=this.compact;
    const before=position-(c?.dropped??0);
    const trigger=decode && c?.eviction;
    const physical=trigger?c.keep:before;
    if(c)params[2]=c.dropped;
    params[3] = before + 1;
    params[6] = token;
    const capacity=params[4];
    // Word 4 is unused by decode. Snapshot the dynamic retention budget
    // in the existing burst upload without touching the prefill capacity.
    if(trigger)params[4]=physical;
    device.queue.writeBuffer(state,0,params);
    params[4]=capacity;
    const encoder = device.createCommandEncoder();
    c?.begin(encoder);
    if(this.watch && !decode)encoder.clearBuffer(state,4*this.upload.length,74*4);
    const timed = this.profiler?.sample(encoder,"decode",position,1,trigger);
    // After the final reachable eviction, no future selection can consume
    // scores. A branch resets the policy. Never guess based on maxTokens.
    const scoring=decode && this.scoredOps && physical>=128 &&
      (c.scoreAlways || physical+params[4]-position>=c.highWatermark);
    let ops=scoring ? this.scoredOps : this.ops;
    const sampled=scoring && c.scoreStride>1;
    let scoreSteps=0;
    let pass = timed ?? encoder.beginComputePass();
    let dispatches = 0;
    if(trigger){
      for(const op of c.ops){
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(0,op.group);
        pass.dispatchWorkgroups(op.x,op.y);
        dispatches++;
      }
    }
    for (let i=0; i<count; i++) {
      if (timed && i===1) {
        pass.end();
        pass = encoder.beginComputePass();
      }
      if(sampled)ops=(physical+i)%c.scoreStride===0 ? this.scoredOps : this.ops;
      if(scoring && ops===this.scoredOps)scoreSteps++;
      const length = Math.min(physical+i+1,this.visible);
      for (let op of ops) {
        if (constraint && op.pipeline===this.advance) op=this.masked;
        if (op.merge && length <= 128) continue;
        dispatches++;
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(op.slot,op.group);
        if (op.y) pass.dispatchWorkgroups(op.x,op.y);
        else pass.dispatchWorkgroups(op.x,Math.ceil(length/128));
      }
    }
    pass.end();
    const bytes = (this.trace?8:4)*count;
    encoder.copyBufferToBuffer(state,32,readback,0,4*count);
    if(this.trace)encoder.copyBufferToBuffer(state,4*this.upload.length,readback,4*count,4*count);
    const commands = encoder.finish();
    const encodeMs = performance.now()-start;
    device.queue.submit([commands]);
    // The eviction is queued even if the request is cancelled while mapping.
    if(trigger)c.committed(position,physical);
    const wait = performance.now();
    this.busy = true;
    try {
      await readback.mapAsync(GPUMapMode.READ,0,bytes);
      const mapWaitMs = performance.now()-wait;
      signal?.throwIfAborted();
      const mapped=readback.getMappedRange(0,bytes);
      const tokenIds=Array.from(new Uint32Array(mapped,0,count));
      const eosTrace=this.trace ? Array.from(new Float32Array(mapped,count*4,count),
        value=>({gap:Math.abs(value),loop:value<0 || Object.is(value,-0)})) : undefined;
      for (const layer of cache.layers.values()) layer.totalTokens += count;

      return {tokenIds, eosTrace, dispose() {}, metrics:{burstLength:count, encodeMs, mapWaitMs,
        ...(c?{protectedRows:c.protectedCount,scoring:!!scoring,scoreSteps,activeKvLen:physical+count,globalPos:position+count,compactedFrom:trigger?before:0,retained:trigger?physical:0}:{}),
        submits:1, maps:1, bytes, dispatches, passes:timed ? timed.passes+(count>1?1:0) : 1, writes:constraint && !decode?2:1}};
    } finally {
      if (readback.mapState === "mapped") readback.unmap();
      this.busy = false;
    }
  }
}

// Opt-in only. Sample a few chunks and the first decode step. Split passes
// only for those samples. Resolve in the existing submission and map once
// after generation so no timestamp readback stalls the next chunk.
class StageTimer {
  constructor(device, alloc, ops, names) {
    this.names = names;
    this.stride = ops*16;
    this.queries = device.createQuerySet({type:"timestamp",count:2*ops});
    const U = GPUBufferUsage;
    this.resolve = alloc(this.stride/4,U.QUERY_RESOLVE|U.COPY_SRC);
    this.limit = [...names.values()].includes("selection") ? 16 : 9;
    this.read = alloc(this.limit*this.stride/4,U.COPY_DST|U.MAP_READ);
  }

  reset() {
    this.samples = [];
    this.promptComplete = false;
    this.nextSample = 0;
    this.decoded = false;
  }

  sample(encoder,phase,position,tokens,trigger=false) {
    if (!this.samples) return; // pipeline warm-up
    if (phase==="prefill") {
      if ((!trigger && position<this.nextSample) || this.samples.length>=(trigger?9:8)) return;
      this.nextSample = position+2048;
    } else {
      if (!this.promptComplete) { this.promptComplete=true; return; }
      if ((this.decoded && !trigger) || this.samples.length>=this.limit) return;
      this.decoded = true;
    }
    const names = [];
    const offset = this.samples.length*this.stride;
    this.samples.push({phase,position,tokens,names,offset});
    const timer = this;
    let pass;
    return {
      get passes(){return names.length;},
      setPipeline(pipeline) {
        const name = timer.names.get(pipeline);
        if (!pass || names.at(-1)!==name) {
          pass?.end();
          const i = names.length*2;
          names.push(name);
          pass = encoder.beginComputePass({timestampWrites:{querySet:timer.queries,
            beginningOfPassWriteIndex:i,endOfPassWriteIndex:i+1}});
        }
        pass.setPipeline(pipeline);
      },
      setBindGroup(...args){pass.setBindGroup(...args);},
      dispatchWorkgroups(...args){pass.dispatchWorkgroups(...args);},
      end(){
        pass.end();
        encoder.resolveQuerySet(timer.queries,0,2*names.length,timer.resolve,0);
        encoder.copyBufferToBuffer(timer.resolve,0,timer.read,offset,16*names.length);
      }
    };
  }

  async report() {
    if (!this.samples.length) return [];
    const bytes = this.samples.length*this.stride;
    await this.read.mapAsync(GPUMapMode.READ,0,bytes);
    try {
      const t = new BigUint64Array(this.read.getMappedRange(0,bytes));
      return this.samples.map(({phase,position,tokens,names,offset})=>{
        const ms = {};
        const start = offset/8;
        names.forEach((name,i)=>{
          const j = start+i*2;
          ms[name]=(ms[name]??0)+Number(t[j+1]-t[j])/1e6;
        });
        return {phase,position,tokens,ms,intervalMs:Number(t[start+2*names.length-1]-t[start])/1e6};
      });
    } finally { this.read.unmap(); }
  }
}
