import { compileStreamPipelines } from "./nano-stream.js";
import { digest, openStorage, transact } from "./nano-storage.js";

function candidates(plan, vocab) {
  const limits = plan.limits;
  const max = Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup);
  const pairs = [[plan.dotThreads,plan.argmaxThreads],[64,128],[128,256],[256,256]];
  return pairs.filter(([dot,arg],i) =>
    dot<=max && arg<=max && dot*32<=limits.maxComputeWorkgroupStorageSize &&
    vocab%(dot/16)===0 && pairs.findIndex(([a,b])=>dot===a && arg===b)===i);
}

// Probe only the real compressed vocabulary projection and greedy reduction.
// Independent workgroup sizes preserve each row's 16-lane reduction tree.
async function measure(weights, choices, signal) {
  const {plan,device:d} = weights, U = GPUBufferUsage;
  const output = weights.projections.get(plan.output);
  const owned = [];
  function alloc(size,usage) {
    const b=d.createBuffer({size,usage});
    owned.push(b);
    return b;
  }
  const group = (pipeline,bindings) => d.createBindGroup({
    layout:pipeline.getBindGroupLayout(0),
    entries:bindings.map(([binding,buffer]) => ({binding,resource:{buffer}}))
  });
  try {
    const x = alloc(plan.hidden*plan.activationBytes,U.STORAGE|U.COPY_DST);
    const input = plan.activationBytes===2 ? new Uint16Array(plan.hidden) : new Float32Array(plan.hidden);
    for(let i=0;i<input.length;i++) input[i]=plan.activationBytes===2 ? 0x3000+(i*17%1024) : (i%32)/32;
    d.queue.writeBuffer(x,0,input);
    const logits = alloc(output.rows*4,U.STORAGE);
    const id = alloc(4,U.STORAGE|U.COPY_SRC);
    const read = alloc(4,U.MAP_READ|U.COPY_DST);
    const probes = [];
    for (const [dotThreads,argmaxThreads] of choices) {
      signal.throwIfAborted();
      const {head,select} = await compileStreamPipelines(d,
        {...plan,kvCompaction:undefined,dotThreads,argmaxThreads},weights.eosId,true);
      const projection = group(head,[[1,x],[2,output.weightBuffer],[11,logits]]);
      const greedy = group(select,[[0,logits],[1,id]]);
      probes.push({times:[],dotThreads,argmaxThreads,run: async () => {
        signal.throwIfAborted();
        const encoder = d.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (let i=0;i<4;i++) {
          pass.setPipeline(head); pass.setBindGroup(0,projection);
          pass.dispatchWorkgroups(output.rows/(dotThreads/16));
          pass.setPipeline(select); pass.setBindGroup(0,greedy); pass.dispatchWorkgroups(1);
        }
        pass.end();
        encoder.copyBufferToBuffer(id,0,read,0,4);
        const commands = encoder.finish();
        const start = performance.now();
        d.queue.submit([commands]);
        await read.mapAsync(GPUMapMode.READ);
        const elapsed = (performance.now()-start)/4;
        const token = new Uint32Array(read.getMappedRange())[0];
        read.unmap();
        return {elapsed,token};
      }});
    }
    let reference;
    for (let round=0;round<4;round++) {
      for (let j=0;j<probes.length;j++) {
        const p=probes[(round+j)%probes.length];
        const {elapsed,token}=await p.run();
        reference ??= token;
        if (reference !== token) throw Error("Inconsistent GPU tuning result");
        if (round) p.times.push(elapsed);
      }
    }
    const samples = probes.map(p => ({dotThreads:p.dotThreads,argmaxThreads:p.argmaxThreads,
      ms:p.times.sort((a,b)=>a-b)[1]}));
    const best = samples.reduce((a,b)=>a.ms<=b.ms?a:b);
    // Keep the original plan for differences within timing noise.
    const winner = best.ms < samples[0].ms*0.95 ? best : samples[0];
    return {dotThreads:winner.dotThreads,argmaxThreads:winner.argmaxThreads,samples};
  } finally { for (const b of owned) b.destroy(); }
}

export async function tuneDecode(adapter,weights,signal) {
  const {plan,model} = weights;
  const choices = candidates(plan,weights.projections.get(plan.output).rows);
  const info=adapter.info ?? {};
  const key = await digest(JSON.stringify(["decode-v1",info.vendor,info.architecture,info.device,
    info.description,navigator.userAgent,plan.limits,plan.activationType,plan.dequant,
    plan.hidden,plan.output,model.manifest.payload_sha256,choices]));
  const db = await openStorage().catch(()=>null);
  try {
    const saved = db && await transact(db,"tuning",s=>s.get(key)).catch(()=>null);
    const hit = saved && choices.some(([dot,arg])=>saved.dotThreads===dot && saved.argmaxThreads===arg);
    const result = hit ? saved : await measure(weights,choices,signal);
    signal.throwIfAborted();
    if (db && !hit) await transact(db,"tuning",s=>s.put(result,key),true).catch(()=>{});
    plan.dotThreads = result.dotThreads;
    plan.argmaxThreads = result.argmaxThreads;
    plan.tuning = {source:hit?"cached":"measured",samples:result.samples};
  } finally { db?.close(); }
}
