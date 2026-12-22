// One policy instance per conversation. Summary text and reloadable RAG
// handles are supplied by the site. No private transcript is persisted.
export class NanoConversation {
  constructor(client,{target,measurements=[],threshold,recentTurns=2,summarize}){
    if(typeof summarize!=="function" || !Number.isInteger(recentTurns) || recentTurns<1)
      throw Error("Provide a summarizer and at least one recent turn");
    this.client=client;
    this.target=target;
    this.threshold=threshold ?? [...measurements].sort((a,b)=>a.context-b.context)
      .find(row=>row.tps<target)?.context ?? Infinity;
    this.recentTurns=recentTurns;
    this.summarize=summarize;
    this.tail=Promise.resolve();
  }

  run(messages){
    const snapshot=structuredClone(messages);
    const job=this.tail.then(()=>this.request(snapshot));
    this.tail=job.catch(()=>{});
    return job;
  }

  exchange(type,send){
    return new Promise((resolve,reject)=>{
      const id=crypto.randomUUID();
      const off=this.client.subscribe(event=>{
        if(event.requestId!==id || ![type,"ERROR"].includes(event.type))return;
        off();
        if(event.type==="ERROR")reject(Error(event.message));
        else resolve(event);
      });
      send(id);
    });
  }

  async count(messages){
    const text=messages.map(m=>m.role+"\n"+m.content).join("\n");
    if(!text)return 0;
    const event=await this.exchange("NANO_TOKENIZER_RESULT",requestId=>
      this.client.worker.postMessage({type:"NANO_TOKENIZE",requestId,text}));
    return event.result.length;
  }

  async request(messages){
    const started=performance.now();
    // Never cut through a turn. Only a leading system section may be outside
    // turns. A later system instruction disables compaction across it.
    const start=messages.findIndex(m=>m.role==="user");
    const safe=start>=0 && messages.slice(0,start).every(m=>m.role==="system") &&
      !messages.slice(start).some(m=>m.role==="system" || m.pinned);
    const turns=[];
    if(safe)messages.forEach((m,i)=>{if(m.role==="user")turns.push(i);});
    const cut=turns.at(-this.recentTurns);
    let next=messages;
    let summary=this.summary;
    if(!safe || !summary || summary.end>cut || summary.source!==JSON.stringify(messages.slice(0,summary.end)))
      summary=null;
    const from=summary?.end ?? start;
    const combine=s=>s ? [...messages.slice(0,start),{role:"user",content:"Earlier conversation summary:\n"+s.text},
      ...messages.slice(s.end)] : messages;
    next=combine(summary);
    const before=await this.count(next.filter(m=>m.role!=="system"));
    let after=before;
    if(cut>from && (before>=this.threshold || this.lastRate<this.target)){
      const old=messages.slice(from,cut);
      // Only remove standalone documents explicitly marked reloadable.
      const retained=old.filter(m=>!(m.role==="rag" && m.reloadKey && !m.tool_call_id));
      const text=await this.summarize({previous:summary?.text??"",messages:retained,
        documents:old.filter(m=>!retained.includes(m)).map(m=>m.reloadKey),
        preserve:["names","preferences","promises","open tasks","tool results"]});
      if(typeof text==="string" && text.trim()){
        const candidate={text,end:cut,source:JSON.stringify(messages.slice(0,cut))};
        const compact=combine(candidate);
        const size=await this.count(compact.slice(start));
        if(size<before){next=compact;summary=candidate;after=size;}
      }
    }
    const planningMs=performance.now()-started;
    const result=await this.exchange("DONE",id=>this.client.run(next,id,after<before));
    this.summary=summary;
    const rateBefore=this.lastRate;
    if(result.tokenCount>=8)this.lastRate=result.tokensPerSecond;
    return {...result,compaction:{before,after,planningMs,retireMs:result.retireMs,rateBefore,rateAfter:result.tokensPerSecond}};
  }
}
