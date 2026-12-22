// One serialized GPU command stream for all ports of a Nano model.
// Only the active session is bound to the device's page table.
export function shareNano({execute,state,cancel,releaseDevice}) {
  const instance=crypto.randomUUID();
  const sessions = new Set();
  const parked=new Set();
  let active,owner,ready,key,tail=Promise.resolve(),pool;

  function release(session){
    if(parked.delete(session)){
      for(const page of session.pages)pool.free.push(page);
      session.pages=null;
      session.ids=null;
    }
  }

  function switchTo(session){
    if(owner===session)return;
    const s=state(),w=s.weights,cache=w.graph.kvCache;
    if(!w.streamDecode){
      if(owner){owner.history=w.nanoConversation;if(s.qwen35)s.qwen35.reset?.();else w.graph.reset();}
      w.nanoConversation=session?.history??null;
      w.nanoEvaluatedTokens=[];
      s.systemPrompt=session?.systemPrompt;
      if(session)w.chatLimit=session.limit;
      owner=session;
      return;
    }
    const compact=w.graph.stream.compact;
    if(!pool){
      cache.truncate(0);
      pool=cache.sharedPool={
        free:Array.from(cache.freePages),
        take(){
          // Reclaim the least recently used idle prefix, never live pages.
          if(!this.free.length && parked.size)release(parked.values().next().value);
          if(!this.free.length)throw Error("Nano KV page pool exhausted");
          return this.free.pop();
        }
      };
    }
    if(owner){
      owner.history=w.nanoConversation;
      if(owner.closed){
        cache.truncate(0);
        owner.ids=null;
      }else{
        owner.ids=w.nanoEvaluatedTokens??[];
        // Release speculative capacity. Absolute RoPE positions are restored
        // separately from the shorter list of resident physical pages.
        cache.truncate(owner.ids.length-(compact?.dropped??0));
        if(cache.mappedPages)owner.snapshot?.save();
        owner.pages=cache.offsets.slice(0,cache.mappedPages);
        if(owner.pages.length)parked.add(owner);
      }
    }
    compact?.reset();
    cache.mappedPages=session?.pages?.length??0;
    if(cache.mappedPages){
      parked.delete(session);
      cache.offsets.set(session.pages);
      s.device.queue.writeBuffer(cache.pageTable,0,session.pages);
      session.pages=null;
      session.snapshot?.restore();
    }
    w.nanoEvaluatedTokens=session?.ids??[];
    w.nanoConversation=session?.history??null;
    for(const layer of cache.layers.values())layer.totalTokens=w.nanoEvaluatedTokens.length;
    w.stableTokens=session?.prefix?.tokens??0;
    s.systemPrompt=session?.systemPrompt;
    s.prefix=session?.prefix;
    if(session)w.chatLimit=session.limit;
    owner=session;
  }

  async function process(session,data){
    if(data.type==="CLOSE"){
      if(owner===session)switchTo(null);
      release(session);
      session.snapshot?.destroy();
      sessions.delete(session);
      session.port.close();
      if (!sessions.size) {
        ready = key = pool = owner = null;
        parked.clear();
        releaseDevice?.();
      }
      return;
    }
    if(data.type==="INIT_NANO_GRAPH"){
      const identity=JSON.stringify([data.url,data.options?.format,data.options?.architecture,data.options?.lora,data.options?.burst,data.options?.kvCompaction??null,
        data.options?.quantization??"fp16",data.options?.context??null,
        data.options?.gpuBudgetMiB??null,data.options?.moe?.gpuMiB??null,data.options?.moe?.ramMiB??null,data.options?.moe?.routing??"prefix",data.options?.moe?.predictor??null,data.options?.moe?.residualCorrection??false,data.options?.moe?.asyncRefine??false,data.options?.moe?.verify??null,data.options?.moe?.margin??null,data.options?.moe?.prefetch??false,data.options?.autotune??true,data.options?.profileStages??false]);
      if(!ready){
        key=identity;
        // The system prefix is a session property, never part of shared weights.
        await execute({...data,options:{...data.options,systemPrompt:undefined}});
        if(!ready)return;
      }else if(identity!==key)throw Error("This model is already active with different GPU or KV settings.");
      const s=state();
      session.limit=Number(data.options?.maxTokens??128);
      if(!Number.isSafeInteger(session.limit)||session.limit<=0)throw Error("Invalid chat token limit");
      session.snapshot=s.weights.graph.stream?.compact?.createSnapshot();
      session.systemPrompt=data.options?.systemPrompt;
      if(session.systemPrompt && s.weights.streamDecode){
        switchTo(session);
        session.prefix=await session.prepare(s,data.options);
        s.prefix=session.prefix;
        s.weights.stableTokens=session.prefix.tokens;
      }
      session.initialized=true;
      session.port.postMessage({...ready,requestId:data.requestId,instance,prefix:session.prefix,
        cache:session.loaded?"shared-load":"shared-reuse",warmupMs:session.loaded?ready.warmupMs:0});
      return;
    }
    if(!session.initialized)throw Error("Load the Nano model first.");
    if(data.type==="RESET_CHAT"){
      if(owner===session)switchTo(null);
      release(session);
      session.history=session.ids=null;
      return;
    }
    if(!["RUN","NANO_GENERATE","NANO_TOKENIZE","NANO_DETOKENIZE"].includes(data.type))
      throw Error("Unsupported shared Nano request");
    if(data.type==="RUN"||data.type==="NANO_GENERATE")switchTo(session);
    await execute(data);
  }

  return {
    invalidate(event) {
      // A lost device invalidates every session's page table and snapshots.
      ready = key = owner = pool = null;
      parked.clear();
      for (const session of sessions) {
        session.closed=true;
        session.epoch++;
        session.port.postMessage(event);
        session.port.close();
      }
      sessions.clear();
    },
    send(message){
      if(message.type==="NANO_GRAPH_READY"){
        ready=message;
        active.loaded=true;
      }else active?.port.postMessage(message);
    },
    connect(port,prepare){
      const session={port,prepare,epoch:0};
      sessions.add(session);
      port.onmessage=({data})=>{
        if(session.closed)return;
        if(data.type==="CANCEL"||data.type==="CLOSE"){
          session.epoch++;
          if(active===session)cancel();
          if(data.type==="CANCEL")return;
          session.closed=true;
        }
        const epoch=session.epoch;
        if(data.type==="RUN")port.postMessage({type:"QUEUED",requestId:data.requestId});
        tail=tail.then(async()=>{
          if(session.epoch!==epoch)return;
          active=session;
          try{await process(session,data);}
          catch(error){port.postMessage({type:"ERROR",requestId:data.requestId,message:error.message});}
          finally{active=null;}
        });
      };
    }
  };
}
