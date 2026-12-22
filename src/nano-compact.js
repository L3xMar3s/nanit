import { fetchShader } from "./nano-shaders.js";
import { protectedRows } from "./nano-chat-template.js";

// Opt-in only. A single physical layout across all layers and KV heads keeps
// the existing contiguous 128-row attention pages and their reduction order.
export function configureCompaction(raw,plan,stream) {
  const request = typeof raw==="string" ? JSON.parse(raw) : raw;
  if (request?.enabled!==true) return;
  if (!stream || plan.activationType!=="f16" || plan.format!=="fp16" ||
      plan.window || plan.attention!=="flash") {
    console.warn("Nano kvCompaction bypassed: requires stream FP16 FlashAttention, no circular window.");
    return;
  }
  const c={mode:"h2o",highWatermark:8192,targetLen:4096,sinkTokens:8,
    recentWindow:512,scoreDecay:0.9,seedPrefill:true,scoreAlways:false,scoreStride:1,repetitionPenalty:1,eosDiagnostics:false,...request};
  const {mode,highWatermark:high,targetLen:target,sinkTokens:sink,recentWindow:recent,scoreDecay}=c;
  if (!["h2o","sink_recent"].includes(mode) ||
      ![high,target,sink,recent].every(Number.isSafeInteger) ||
      sink<4 || sink>16 || recent<1 || sink+recent>=target || high-target<128 ||
      typeof scoreDecay!=="number" || !(scoreDecay>=0 && scoreDecay<=1) ||
      !Number.isFinite(c.repetitionPenalty) || c.repetitionPenalty<1 || c.repetitionPenalty>1.3 ||
      typeof c.eosDiagnostics!=="boolean" ||
      ![1,2,4,8].includes(c.scoreStride) || typeof c.scoreAlways!=="boolean" || typeof c.seedPrefill!=="boolean") throw Error("Invalid kvCompaction policy (minimum hysteresis 128 tokens)");
  if(high>plan.context || plan.context*plan.heads*4>plan.binding){
    console.warn("Nano kvCompaction bypassed: watermark or score buffer exceeds context/device limits.");
    return;
  }
  plan.kvCompaction=c;
}

export async function makeCompactor(w,state,query,tiles,alloc,constants) {
  const {plan:p,device:d}=w;
  const c=p.kvCompaction;
  const h2o=c.mode==="h2o";
  const keep=Math.max(c.targetLen,Math.min(1024,p.context));
  const mask=new Uint32Array(p.context),counts=new Uint32Array(p.context+1);
  const pins=alloc(p.context,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
  const response=await fetchShader("./nano-compact.wgsl");
  if(!response.ok) throw Error("Failed to load Nano KV compaction");
  const code=constants+`
    const CAP=${p.context}u;
    const H2O=${h2o};
    const KEEP=${keep}u;

    const RECENT=${c.recentWindow}u;
    const SCORE_STRIDE:f32=${c.scoreStride};
    const DECAY:f32=${c.scoreDecay};
  `+await response.text();
  const module=d.createShaderModule({code});
  const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==="error");
  if(errors.length)throw Error(errors.map(m=>m.lineNum+" "+m.message).join("\n"));
  const names=["selectRows","gather","scatter","commit",...(h2o?["score","gatherMass","scatterMass"]:[])];
  const pipelines=new Map(await Promise.all(names.map(async entryPoint=>[entryPoint,
    await d.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint}})])));
  const cache=w.graph.kvCache;
  const copyable=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST;
  const scores=alloc(h2o?p.context*p.heads:1,copyable);
  const origins=alloc(keep+1,copyable);
  const resources=[state,scores,alloc(keep),alloc(p.context),null,null,
    alloc(keep*p.kv*p.words),alloc(keep*p.kv*p.words),state,cache.pageTable,h2o?alloc(keep*p.heads):null,query,tiles,pins,origins];
  const op=(name,bindings,x=1,y=1)=>{
    const pipeline=pipelines.get(name);
    const entries=bindings.map(binding=>({binding,resource:{buffer:resources[binding]}}));
    return {pipeline,group:d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries}),slot:0,x,y};
  };
  const ops=[op("selectRows",[0,1,2,3,13,14])];
  const scoring=[];
  if(h2o){
    ops.push(op("gatherMass",[0,1,2,10],Math.ceil(keep/128),p.heads),
      op("scatterMass",[0,1,10],Math.ceil(p.context/128),p.heads));
  }
  for(const {keys,values} of cache.layers.values()){
    resources[4]=keys;
    resources[5]=values;
    ops.push(op("gather",[0,2,4,5,6,7,9],Math.ceil(keep*p.words/512),p.kv),
      op("scatter",[0,4,5,6,7,9],Math.ceil(keep*p.words/512),p.kv));
    if(h2o)scoring.push(op("score",[0,1,4,9,11,12],p.heads,0));
  }
  ops.push(op("commit",[8]));
  return {
    ...c,keep,ops,scoring,scores:h2o?scores:null,dropped:0,clear:true,
    stages:names.map(n=>[pipelines.get(n),n==="score"?"score":n==="selectRows"?"selection":"movement"]),
    begin(encoder){
      if(this.clear && this.scores) encoder.clearBuffer(this.scores);
      this.clear=false;
    },
    // Only the small mutable policy state needs a private GPU snapshot.
    // KV pages themselves remain parked in the shared arena. No CPU readback.
    createSnapshot(){
      const saved=d.createBuffer({size:scores.size+origins.size,
        usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
      const savedCounts=new Uint32Array(counts.length);
      const policy=this;
      let meta;
      function transfer(save){
        const enc=d.createCommandEncoder();
        for(const [buffer,offset] of [[scores,0],[origins,scores.size]]){
          if(save)enc.copyBufferToBuffer(buffer,0,saved,offset,buffer.size);
          else enc.copyBufferToBuffer(saved,offset,buffer,0,buffer.size);
        }
        d.queue.submit([enc.finish()]);
      }
      return {
        save(){
          const {promptEnd,dropped,next,clear}=policy;
          meta={promptEnd,dropped,next,clear};
          savedCounts.set(counts);
          transfer(true);
        },
        restore(){
          Object.assign(policy,meta);
          counts.set(savedCounts);
          transfer(false);
        },
        destroy(){saved.destroy();}
      };
    },
    committed(position,retained){
      this.dropped=position-retained;
      // Adaptive retention may exceed the old threshold. Wait a full
      // hysteresis interval before another eviction, including across turns.
      this.next=Math.max(c.highWatermark,retained+c.highWatermark-c.targetLen);
    },
    reset(){
      this.next=c.highWatermark;
      this.dropped=0;
      this.clear=true;
    },
    prepareMask(ids,tokenizer,ranges,prefix){
      // Raw generation has no trusted document boundaries.
      if(ranges)protectedRows(ids,tokenizer,ranges,c.sinkTokens,mask);
      else mask.fill(1,0,ids.length);
      // A caller can mark a previously evictable message as pinned. Rebuild
      // the prefix in this case, since the GPU may have removed some rows.
      let rebuild=false;
      if(this.dropped){
        const end=Math.min(prefix,this.promptEnd);
        for(let i=0;i<end;i++)if(mask[i] && counts[i+1]===counts[i]){rebuild=true;break;}
      }
      this.promptEnd=ids.length;
      for(let i=0;i<ids.length;i++)counts[i+1]=counts[i]+mask[i];
      mask.fill(1,ids.length); // the whole response in progress
      d.queue.writeBuffer(pins,0,mask);
      return rebuild;
    },
    limit(position){
      const active=position-this.dropped;
      const end=Math.min(this.promptEnd,Math.max(0,position-c.recentWindow));
      this.protectedCount=counts[end]+position-end;
      this.keep=this.protectedCount;
      if(h2o){
        // When the configured target has no room for even one H2O page,
        // apply the requested retention ratio to the evictable rows only.
        const eligible=active-this.protectedCount;
        const pages=Math.max(1,Math.ceil(eligible*c.targetLen/(128*c.highWatermark)));
        this.keep=c.targetLen>=this.protectedCount+128 ? c.targetLen : this.protectedCount+128*pages;
      }
      const threshold=this.next??c.highWatermark;
      this.eviction=active>=threshold && this.keep<=keep && active-this.keep>=128;
      // When all new rows belong to the answer, waiting for another turn
      // is safer than evicting protected rows to satisfy a numeric target.
      return active<threshold ? threshold-active : 8;
    }
  };
}
