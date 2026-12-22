import {rankExperts} from "./nano-moe.js";

// Disk reads only populate the inactive buffer. Only commit() touches WebGPU,
// synchronously between submissions, after all three matrices have arrived.
export class BurstRefresh {
  constructor(pool,policy,signal){
    this.pool=pool;
    this.policy=policy;
    this.signal=signal;
    this.controller=new AbortController();
    this.pending=new Set();
    this.ready=[];
    this.check=[];
    this.stats={samples:0,requested:0,applied:0,checked:0,useful:0,errors:0,
      readBytes:0,uploadBytes:0,routerBytes:0,topHits:0,topTotal:0};
  }
  // Purely CPU-side decision phase, also used to replay recorded router logits.
  decide(values,end,sampleIds=this.pool.ids){
    const {plan,ids}=this.pool,{banks,total,active}=plan,s=this.stats;
    s.samples++;s.routerBytes+=values.byteLength;
    const candidates=[];
    for(const b of banks){
      const offset=b.index*total,logits=values.subarray(offset,offset+total);
      const top=new Set(),scores=rankExperts(logits,plan,top),resident=ids[b.index];
      for(const id of top)if(sampleIds[b.index].includes(id))s.topHits++;
      s.topTotal+=active;
      const history=this.policy.layers[b.index];
      history.prev=null;
      for(const change of this.check)if(change.b===b&&change.end<=end){
        s.checked++;
        if(top.has(change.id)){
          s.useful++;
          if(change.outside&&this.policy.geometry)this.policy.stats.outsideHits++;
        }
        if(change.outside&&this.policy.geometry)this.policy.stats.outsideChecked++;
        history.prev={...change.decision,prefetched:change.id};
      }
      const priority=this.policy.geometry?values.subarray(banks.length*total+offset,banks.length*total+offset+total):null;
      const {action,best}=this.policy.rank(b,resident,top,logits,scores,true,true,priority);
      const retention=action===1?history.freq:history.recent;
      if(this.pending.has(b)||this.check.some(change=>change.b===b&&change.end>end))continue;
      let slot=-1,id=-1;
      for(let j=0;j<resident.length;j++){
        if(top.has(resident[j]))continue;
        if(slot<0||retention[resident[j]]<retention[resident[slot]]||
          (retention[resident[j]]===retention[resident[slot]]&&logits[resident[j]]<logits[resident[slot]]))slot=j;
      }
      if(slot<0)continue;
      if(priority){
        for(let k=0;k<total;k++)if(scores[k]>0&&!resident.includes(k)){
          if(id<0||scores[k]>scores[id])id=k;
        }
      }else for(const k of top)if(!resident.includes(k)&&(id<0||scores[k]>scores[id]))id=k;
      // Only speculate beyond the global top-k when it is already resident.
      if(id<0&&action===2)id=best;
      if(id>=0)candidates.push({b,id,slot,decision:history.prev,outside:!top.has(id),priority:scores[id]});
    }
    this.check=this.check.filter(change=>change.end>end);
    candidates.sort((a,b)=>b.priority-a.priority);
    return candidates;
  }
  observe(values,end,sampleIds){
    if(this.signal?.aborted||this.controller.signal.aborted)return;
    const candidates=this.decide(values,end,sampleIds),s=this.stats;
    for(const job of candidates){
      if(this.pending.size>=8)break;
      job.sample=end;
      this.pending.add(job.b);
      s.requested++;
      this.fetch(job).catch(()=>{
        this.pending.delete(job.b);
        if(!this.controller.signal.aborted)s.errors++;
      });
    }
  }
  async fetch(job){
    const {file,ram}=this.pool,{signal}=this.controller;
    const parts=await Promise.all(job.b.weights.map(async t=>{
      const size=t.stride*t.dims[1],start=file.payloadOffset+t.offset+size*job.id;
      const cached=ram.get(start);
      const bytes=cached??await file.source.read(start,start+size,signal);
      signal.throwIfAborted();
      if(bytes.byteLength!==size)throw Error("Truncated expert");
      if(!cached)this.stats.readBytes+=size;
      return bytes;
    }));
    if(!signal.aborted)this.ready.push({...job,parts});
  }
  commit(queue,end,onCommit){
    if(this.signal?.aborted||this.controller.signal.aborted)return;
    // The single WebGPU queue orders all writes after the previous burst.
    // No await or other submission may split a slot update from its mapping.
    for(const job of this.ready.splice(0,4)){
      const {b,id,slot,parts,decision,outside}=job;
      this.pending.delete(b);
      const ids=this.pool.ids[b.index];
      for(const [j,row] of parts.entries()){
        queue.writeBuffer(b.buffers[j],slot*row.byteLength,row);
        this.stats.uploadBytes+=row.byteLength;
      }
      ids[slot]=id;
      queue.writeBuffer(b.mapping,0,ids);
      if(outside&&this.policy.geometry)this.policy.stats.outsideTop++;
      this.stats.applied++;
      onCommit?.(job);
      this.check.push({b,id,end,decision,outside});
      this.policy.stats.predictions++;
    }
  }
  close(){
    this.controller.abort();
    this.ready.length=0;
    this.pending.clear();
  }
}
