// GGUF expert bank. Tensor layout and routing policy are independent of
// the attention executor. No checkpoint names, device IDs or training traces.
const MiB=1024**2;
export function isMoE(meta){
  return Number(meta?.[meta["general.architecture"]+".expert_count"])>0;
}

export function expertPlan(model){
  const {meta,tensors}=model,arch=meta["general.architecture"];
  const read=k=>meta[arch+"."+k];
  const total=read("expert_count"),active=read("expert_used_count"),width=read("embedding_length");
  const count=read("block_count");
  const unsupported=reason=>{throw Error("Unsupported GGUF MoE ("+arch+"): "+reason);};
  if(![total,active,width,count].every(n=>Number.isSafeInteger(n)&&n>0)||active>total||
     total>4096||count>tensors.size||width%128)unsupported("expert counts or width");
  if((read("expert_gating_func")??1)!==1||(read("expert_group_count")??1)>1||
     read("expert_weights_norm")===false||(read("expert_weights_scale")??1)!==1)
    unsupported("requires normalized softmax top-k routing");
  const layers=[],banks=[];
  for(let i=0;i<count;i++){
    const prefix="blk."+i+".",get=k=>tensors.get(prefix+k+".weight");
    const router=get("ffn_gate_inp");
    if(!router){layers.push(null);continue;}
    const matrix=(t,dims)=>t&&t.dims.length===dims.length&&dims.every((d,j)=>t.dims[j]===d);
    const weights=["gate","up","down"].map(k=>get("ffn_"+k+"_exps"));
    const ff=weights[0]?.dims[1];
    if(router.kind!==0||!matrix(router,[width,total])||tensors.has(prefix+"ffn_exp_probs_b.bias")||
       tensors.has(prefix+"ffn_gate_inp.bias"))unsupported("router "+i);
    if(!ff||ff%128||!weights.every((t,j)=>matrix(t,j===2?[ff,width,total]:[width,ff,total])&&t.stride))
      unsupported("expected separate gate/up/down expert tensors in block "+i);
    const shared=get("ffn_gate_shexp")?.dims[1]??0;
    const gated=!!get("ffn_gate_inp_shexp");
    if(shared&&(!matrix(get("ffn_gate_shexp"),[width,shared])||
       !matrix(get("ffn_up_shexp"),[width,shared])||!matrix(get("ffn_down_shexp"),[shared,width])||
       shared%128))unsupported("shared expert "+i);
    if(gated&&(!shared||get("ffn_gate_inp_shexp").kind!==0))unsupported("shared gate "+i);
    const bank={i,ff,shared,gated,weights,index:banks.length};
    layers.push(bank);banks.push(bank);
  }
  if(!banks.length)unsupported("missing routed layers");
  const formats=banks[0].weights.map(t=>t.codec);
  if(!banks.every(b=>b.ff===banks[0].ff&&b.weights.every((t,i)=>t.codec===formats[i])))
    unsupported("inconsistent expert widths or encodings");
  return {total,active,width,banks,layers,formats,ff:banks[0].ff};
}

export function sizePool(plan,limit,fixedBytes,options={},deviceGiB=globalThis.navigator?.deviceMemory){
  const gpuMiB=options.gpuMiB??Math.min(4096,Math.max(1024,(deviceGiB??4)*512));
  const ramMiB=options.ramMiB??Math.min(1024,(deviceGiB??4)*96);
  if(!Number.isSafeInteger(gpuMiB)||gpuMiB<1||!Number.isSafeInteger(ramMiB)||ramMiB<0)
    throw Error("Invalid MoE memory budget");
  let stride=0,largest=0;
  for(const bank of plan.banks)for(const t of bank.weights){
    const bytes=t.stride*t.dims[1];
    largest=Math.max(largest,bytes);
    stride+=bytes;
  }
  const slots=Math.min(plan.total,Math.floor(limit/largest),Math.floor((gpuMiB*MiB-fixedBytes)/stride));
  if(slots<plan.active)throw Error("Insufficient WebGPU budget or binding size for "+plan.active+" active experts");
  return {slots,gpuMiB,ramMiB,expertBytes:slots*stride,fixedBytes};
}

// Bounded, per-model LRU. Never keep a slice of a larger download alive.
export class ExpertCache {
  constructor(file,plan,budget,adaptive=false){
    this.file=file;this.plan=plan;this.budget=budget;
    this.ram=new Map();this.bytes=0;
    // Count repeat loads, not hits in VRAM. A hot resident needs no host copy.
    if(adaptive&&budget.ramMiB){
      this.heat=new Uint16Array(plan.banks.length*plan.total);
      this.owner=new Map();
      this.loads=0;
    }
    this.ids=plan.banks.map(b=>new Int32Array(budget.layerSlots?.[b.index]??budget.slots).fill(-1));
  }
  retain(key,data,owner){
    const cap=this.budget.ramMiB*MiB;
    if(data.length>cap)return;
    while(this.bytes+data.length>cap){
      let victim=this.ram.keys().next().value;
      if(this.heat){
        // Bounded LFU sample, with LRU tie breaking and admission control.
        let n=0;
        for(const candidate of this.ram.keys()){
          if(this.heat[this.owner.get(candidate)]<this.heat[this.owner.get(victim)])victim=candidate;
          if(++n===24)break;
        }
        if(this.heat[owner]<this.heat[this.owner.get(victim)])return;
        this.owner.delete(victim);
      }
      this.bytes-=this.ram.get(victim).length;
      this.ram.delete(victim);
    }
    const row=data.buffer.byteLength===data.length?data:data.slice();
    this.owner?.set(key,owner);
    this.ram.set(key,row);this.bytes+=row.length;
  }
  async prepare(scores,queue,signal,only,prefetch){
    const {total,banks}=this.plan,{slots}=this.budget;
    const stats={slots,reused:0,changed:0,readBytes:0,ramHitBytes:0,uploadBytes:0};
    const jobs=[];
    const grouped=Array.isArray(only);
    const selected=grouped?only:only?[only]:banks;
    const uploads=grouped?new Map():null;
    const stage=(dst,slot,row)=>{
      if(!uploads)queue.writeBuffer(dst,slot*row.length,row);
      else{
        if(!uploads.has(dst))uploads.set(dst,[]);
        uploads.get(dst).push({slot,row});
      }
    };
    for(const b of selected){
      const ids=this.ids[b.index],base=only&&!grouped?0:b.index*total;
      const slots=ids.length;
      const rank=Array.from({length:total},(_,i)=>i);
      if(scores)rank.sort((a,c)=>scores[base+c]-scores[base+a]||a-c);
      const wanted=new Set(rank.slice(0,slots)),free=[];
      ids.forEach((id,j)=>{if(wanted.delete(id))stats.reused++;else free.push(j);});
      // Keep boundary experts in RAM: the most likely to leave VRAM on
      // the next request. Give every layer its share of a small cache.
      const bytesPerId=b.weights.reduce((n,t)=>n+t.stride*t.dims[1],0);
      // Leave room for two distinct selections (A, B, then back to A).
      // A single full-capacity scan would evict A before the first hit.
      const share=Math.floor(this.budget.ramMiB*MiB/(2*banks.length*bytesPerId));
      const cacheable=new Set(rank.slice(Math.max(0,slots-share),slots));
      const changes=[...wanted].sort((a,c)=>a-c).map((id,j)=>({id,slot:free[j]}));
      if(this.heat)for(const {id} of changes){
        if(++this.loads%Math.max(256,this.heat.length)===0)
          for(let k=0;k<this.heat.length;k++)this.heat[k]>>=1;
        const key=b.index*total+id;
        if(this.heat[key]<65535)this.heat[key]++;
      }
      stats.changed+=changes.length;
      for(const {slot} of changes)ids[slot]=-1;
      if(prefetch)await prefetch.take(b,changes);
      for(let j=0;j<3;j++){
        const t=b.weights[j],width=t.stride*t.dims[1],dst=b.buffers[j];
        const start=this.file.payloadOffset+t.offset;
        let range;
        for(const {id,slot,parts} of changes){
          if(parts){
            stage(dst,slot,parts[j]);
            stats.uploadBytes+=width;
            continue;
          }
          const at=start+width*id,hit=this.ram.get(at);
          if(hit){
            this.ram.delete(at);this.ram.set(at,hit);
            stage(dst,slot,hit);
            stats.ramHitBytes+=width;stats.uploadBytes+=width;
          }else{
            if(!range||range.end!==at||range.end-range.start+width>8*MiB){
              range={start:at,end:at,width,dst,slots:[],keep:[],owner:b.index*total+id};jobs.push(range);
            }
            range.end+=width;range.slots.push(slot);range.keep.push(this.heat?this.heat[b.index*total+id]>=2:cacheable.has(id));
          }
        }
      }
      // Do not retain the transient host copies on the bank.
      b.next=prefetch?changes.map(({id,slot})=>({id,slot})):changes;
    }
    // Prefetch a bounded window. On cancellation drain all reads before
    // accepting a new request. Invalidated slots stay invalid until commit.
    let cursor=0,error;
    const pump=async()=>{
      try{
        while(!error&&cursor<jobs.length){
          signal?.throwIfAborted();
          const job=jobs[cursor++],{start,end,width,dst}=job;
          const data=await this.file.source.read(start,end,signal);
          signal?.throwIfAborted();
          if(data.byteLength!==end-start)throw Error("Truncated GGUF expert");
          stats.readBytes+=data.length;
          job.slots.forEach((slot,i)=>{
            const row=data.subarray(i*width,(i+1)*width);
            if(job.keep[i])this.retain(start+i*width,row,job.owner+i);
            stage(dst,slot,row);
            stats.uploadBytes+=width;
          });
          if(!grouped&&cursor%64===0)await queue.onSubmittedWorkDone();
        }
      }catch(e){error??=e;}
    };
    const running=Array.from({length:Math.min(6,jobs.length)},pump);
    // Demand reads go first. Use their wait time to prepare the next bank.
    if(prefetch)prefetch.advance(only.index+1);
    await Promise.all(running);
    if(error)throw error;
    signal?.throwIfAborted();
    if(uploads){
      stats.writes=0;
      // Coalesce adjacent destinations only. Never overwrite untouched slots.
      for(const [dst,rows] of uploads){
        rows.sort((a,b)=>a.slot-b.slot);
        const width=rows[0].row.length;
        for(let i=0;i<rows.length;){
          let end=i+1;
          while(end<rows.length&&rows[end].slot===rows[end-1].slot+1&&(end-i+1)*width<=8*MiB)end++;
          let data=rows[i].row;
          if(end>i+1){
            data=new Uint8Array((end-i)*width);
            for(let j=i;j<end;j++)data.set(rows[j].row,(j-i)*width);
          }
          queue.writeBuffer(dst,rows[i].slot*width,data);
          stats.writes++;
          i=end;
        }
      }
    }
    for(const b of selected){
      const ids=this.ids[b.index];
      for(const {id,slot} of b.next)ids[slot]=id;
      if(b.next.length)queue.writeBuffer(b.mapping,0,ids);
    }
    return {...stats,ramBytes:this.bytes};
  }
  clear(){this.ram.clear();this.owner?.clear();this.heat?.fill(0);this.bytes=0;}
}

// Accumulate normalized top-k mass over the first prompt chunk.
// The score vector has one entry per expert, never per vocabulary token.
export function rankExperts(logits,{total,active},required){
  if(logits.length%total||!logits.every(Number.isFinite))throw Error("Invalid router logits");
  const scores=new Float64Array(total),order=Array.from(scores,(_,i)=>i);
  for(let base=0;base<logits.length;base+=total){
    order.sort((a,b)=>logits[base+b]-logits[base+a]||a-b);
    const peak=logits[base+order[0]];
    let sum=0;
    for(let i=0;i<active;i++)sum+=Math.exp(logits[base+order[i]]-peak);
    for(let i=0;i<active;i++){
      // Track membership separately even when exp() underflows to zero.
      required?.add(order[i]);
      scores[order[i]]+=Math.exp(logits[base+order[i]]-peak)/sum;
    }
  }
  return scores;
}

// Short-lived, host-only reads from draft hints. Only prepare() may write
// live weights, after the exact router has selected the destination slots.
export class VerificationPrefetch {
  constructor(pool,stats,signal,hints,start,end){
    this.pool=pool;
    this.stats=stats;
    this.controller=new AbortController();
    this.signal=signal?AbortSignal.any([signal,this.controller.signal]):this.controller.signal;
    this.jobs=new Map();
    this.closed=false;
    this.hints=hints;
    this.start=start;
    this.end=end;
  }
  advance(index){
    const bank=this.pool.plan.banks[index];
    const {hints,start,end}=this;
    if(!bank||this.closed||this.signal?.aborted)return;
    const {active,total}=this.pool.plan;
    const ranks=new Map(),votes=new Map();
    for(let i=start;i<end;i++)for(let j=0;j<active;j++){
      const flag=hints[(bank.index*12+i)*active+j];
      const id=flag&0x7fffffff;
      if(!(flag>>>31)||id>=total||this.pool.ids[bank.index].includes(id))continue;
      ranks.set(id,(ranks.get(id)??0)+active-j);
      votes.set(id,(votes.get(id)??0)+1);
    }
    const jobs=new Map();
    this.jobs.set(bank,jobs);
    for(const [id] of [...ranks].sort((a,b)=>b[1]-a[1])){
      if(jobs.size>=this.stats.slots)break;
      if(end-start>1&&votes.get(id)<2)continue;
      const job={ready:false,retired:false};
      jobs.set(id,job);
      this.stats.requested++;
      job.done=this.load(bank,id,job).catch(()=>{this.stats.errors++;});
    }
  }
  async load(bank,id,job){
    const {file,ram}=this.pool;
    const parts=await Promise.allSettled(bank.weights.map(async t=>{
      const size=t.stride*t.dims[1],at=file.payloadOffset+t.offset+id*size;
      const hit=ram.get(at);
      const data=hit??await file.source.read(at,at+size,this.signal);
      if(!hit)this.stats.readBytes+=data.byteLength;
      if(data.byteLength!==size)throw Error("Truncated speculative expert");
      return data;
    }));
    if(this.closed||this.signal?.aborted||job.retired)return;
    if(parts.some(p=>p.status==="rejected")){this.stats.errors++;return;}
    job.parts=parts.map(p=>p.value);
    job.ready=true;
  }
  async take(bank,changes){
    const jobs=this.jobs.get(bank);
    if(!jobs)return;
    this.stats.needed+=changes.length;
    const needed=changes.filter(c=>jobs.has(c.id));
    this.stats.predicted+=needed.length;
    this.stats.ready+=needed.filter(c=>jobs.get(c.id).ready).length;
    // A confirmed request joins its in-flight read. Failed reads fall
    // through to the ordinary demand path. Never wait for rejected hints.
    await Promise.all(needed.map(c=>jobs.get(c.id).done));
    this.signal.throwIfAborted();
    for(const c of needed){
      const job=jobs.get(c.id);
      if(!job.ready)continue;
      c.parts=job.parts;
      this.stats.used++;
    }
    for(const job of jobs.values())job.retired=true;
    this.jobs.delete(bank);
  }
  close(){this.closed=true;this.controller.abort();}
}
