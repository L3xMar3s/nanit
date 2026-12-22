import {formatNanoChat} from "./nano-chat-template.js";

const digest = async data => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",
  typeof data==="string" ? new TextEncoder().encode(data) : data)),b=>b.toString(16).padStart(2,"0")).join("");

// Only developer-provided, stable system text enters this cache. Pages are
// serialized in layer/K/V/head/token order, independent of arena alignment.
export async function preparePrefix(state, options, signal) {
  const {weights:w,model,tokenizer}=state;
  const {plan:p,device:d}=w;
  const cache=w.graph.kvCache;
  const stream=w.graph.stream;
  const template=model.metadata["tokenizer.chat_template"];
  const suffix=formatNanoChat([],template);
  const text=formatNanoChat([{role:"system",content:options.systemPrompt}],template).slice(0,-suffix.length);
  const ids=tokenizer.encode(text);
  if(ids.length>=p.context || (p.window && ids.length>p.sinks))
    throw Error("System prefix exceeds context or reserved attention sinks");
  const started=performance.now();
  const stats={tokens:ids.length,restored:0,bytes:0};
  const pageSize=p.kv*128*p.words*4;
  const pageTotal=pageSize*p.layers*2;
  const active=Math.ceil(ids.length/128);
  const portable=p.kv<p.heads && p.format==="q8" && !p.window;
  const persistent=(options.persist===true || !!options.shard || options.buildShard) && !!model.manifest.payload_sha256;
  if(options.buildShard && (!portable || !persistent))throw Error("KV export requires a hashed GQA model with Q8 KV");
  const bytes=pageTotal*active;
  const rates=options.rates;
  const canDownload=portable && rates?.bytesPerSecond>0 && rates?.prefillTps>0 &&
    bytes/rates.bytesPerSecond+(rates.latencyMs??0)/1000 < ids.length/rates.prefillTps;
  stats.shardEligible=!!canDownload;
  let storage,stage,chain;
  const keys=[];
  if(persistent){
    try {
      chain=await digest(JSON.stringify(["nano-kv-v1",model.manifest.payload_sha256,
        model.manifest.graph,p.theta,p.epsilon,p.activationType,p.dequant,p.format,
        p.layers,p.kv,p.heads,p.headSize,p.ropeLayout,p.normalizeQK,p.attention,p.gemmTile,p.flashRows,p.batch,p.window,p.sinks]));
      for(let i=0;i<ids.length;i+=128){
        chain=await digest(JSON.stringify([chain,ids.slice(i,i+128)]));
        keys.push(new URL("/.nano-kv/"+chain,self.location.origin).href);
      }
      stats.hash=chain;
      storage=await caches.open("nano-stable-kv-v1");
    }catch(error){stats.warning=error.message;}
  }
  cache.mapThrough(ids.length);
  function transfer(page,fn){
    let index=0;
    for(const layer of cache.layers.values()){
      for(const buffer of [layer.keys,layer.values]){
        fn(buffer,cache.offsets[page]*4,index*pageSize);
        index++;
      }
    }
  }
  let restoredPages=0;
  if(storage){
    try {
      for(const key of keys){
        signal.throwIfAborted();
        const response=await storage.match(key);
        if(!response)break;
        const data=await response.arrayBuffer();
        if(data.byteLength!==pageTotal || await digest(data)!==response.headers.get("x-nano-digest"))break;
        transfer(restoredPages,(buf,off,src)=>d.queue.writeBuffer(buf,off,data,src,pageSize));
        restoredPages++;
        stats.bytes+=pageTotal;
      }
    }catch(error){stats.warning=error.message;}
  }
  if(options.shard && canDownload && restoredPages===0 && chain===options.shard.hash){
    try{
      const response=await fetch(options.shard.url,{signal,credentials:"same-origin"});
      if(!response.ok)throw Error("Could not fetch system prefix shard");
      const data=await response.arrayBuffer();
      if(data.byteLength!==bytes || await digest(data)!==options.shard.sha256)
        throw Error("Incompatible prefix shard");
      for(let page=0;page<active;page++){
        transfer(page,(buf,off,src)=>d.queue.writeBuffer(buf,off,data,page*pageTotal+src,pageSize));
      }
      stats.shardBytes=bytes;
      stats.bytes=bytes;
    }catch(error){stats.warning=error.message;}
  }
  stats.restored=stats.shardBytes ? ids.length : Math.min(ids.length,restoredPages*128);
  for(const entry of cache.layers.values())entry.totalTokens=stats.restored;
  const pending=[];
  for(let i=stats.restored;i<ids.length;i+=stream.batch){
    if(pending.length>=2)await pending.shift();
    pending.push(stream.prefill(ids.slice(i,i+stream.batch),i,signal));
  }
  await d.queue.onSubmittedWorkDone();
  await Promise.all(pending);
  signal.throwIfAborted();
  w.nanoEvaluatedTokens=ids;
  stats.readyMs=performance.now()-started;
  if(storage && restoredPages<active){
    try{
      if(pageTotal>d.limits.maxBufferSize)throw Error("KV page exceeds staging limit");
      stage=d.createBuffer({size:pageTotal,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      for(let page=restoredPages;page<active;page++){
        signal.throwIfAborted();
        const encoder=d.createCommandEncoder();
        transfer(page,(buf,off,dst)=>encoder.copyBufferToBuffer(buf,off,stage,dst,pageSize));
        d.queue.submit([encoder.finish()]);
        await stage.mapAsync(GPUMapMode.READ);
        const data=stage.getMappedRange().slice(0);
        stage.unmap();
        await storage.put(keys[page],new Response(data,{headers:{"x-nano-digest":await digest(data)}}));
      }
    }catch(error){stats.warning=error.message;}
    finally{stage?.destroy();}
  }
  if(options.buildShard){
    if(!storage || stats.warning)throw Error(stats.warning || "Cache storage unavailable");
    const pages=[];
    for(const key of keys){
      const response=await storage.match(key);
      if(!response)throw Error("Prefix page evicted during build");
      pages.push(await response.blob());
    }
    const blob=new Blob(pages,{type:"application/octet-stream"});
    stats.shard={hash:chain,sha256:await digest(await blob.arrayBuffer()),blob};
  }
  stats.totalMs=performance.now()-started;
  return stats;
}
