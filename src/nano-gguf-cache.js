import {digest} from "./nano-storage.js";

// Only reuse exact byte ranges after a fresh server response with a strong
// validator. Never persist URLs (they can contain access tokens).
export async function cacheGGUF(model,options={}){
  const source=model.source;
  const stats=model.storage={version:"",persistent:false,offline:false,reusedBytes:0,downloadedBytes:0};
  const budget=options.cacheBudgetMiB??4096;
  if(!Number.isSafeInteger(budget)||budget<1)throw Error("Invalid cacheBudgetMiB");
  const bypass=reason=>{stats.reason=reason;};
  if(options.modelCache===false)return bypass("disabled");
  if(source.noStore)return bypass("no-store");
  if(!/^"[^"]*"$/.test(source.etag??""))return bypass("no strong ETag");
  let cache,base;
  try{
    const id=await digest(source.url.toString());
    stats.version=await digest(JSON.stringify([id,source.etag,source.size]));
    cache=await caches.open("friday-gguf-v1-"+id);
    base=location.origin+"/.gguf-cache/";
  }catch(e){return bypass(e.name);}
  // Remove obsolete ranges when the budget shrinks or the file shrinks.
  // Cache entries are only an optimization. A miss always reads the source.
  stats.persistent=true;
  const read=source.read.bind(source);
  const ceiling=model.payloadOffset+budget*1024**2;
  try{
    for(const request of await cache.keys()){
      const end=Number(request.url.split("-").at(-1));
      if(end>ceiling||end>source.size)await cache.delete(request);
    }
  }catch(e){stats.persistent=false;return bypass(e.name);}
  source.read=async(start,end,signal)=>{
    signal?.throwIfAborted();
    const key=base+start+"-"+end;
    const eligible=end<=ceiling;
    if(eligible&&stats.persistent){
      try{
        const hit=await cache.match(key);
        if(hit?.headers.get("X-Version")===stats.version){
          const bytes=new Uint8Array(await hit.arrayBuffer());
          if(bytes.length===end-start){
            stats.reusedBytes+=bytes.length;
            return bytes;
          }
        }
      }catch(e){stats.persistent=false;bypass(e.name);}
    }
    const bytes=await read(start,end,signal);
    stats.downloadedBytes+=bytes.length;
    if(source.noStore){stats.persistent=false;bypass("no-store");}
    if(eligible&&stats.persistent){
      try{
        await cache.put(key,new Response(bytes,{headers:{"X-Version":stats.version}}));
      }catch(e){stats.persistent=false;bypass(e.name);}
    }
    return bytes;
  };
  if(ceiling<source.size)bypass("partial cache: disk budget");
}
