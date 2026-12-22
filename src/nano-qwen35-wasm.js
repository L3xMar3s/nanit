import {digest} from "./nano-storage.js";
import {repeatedParagraph} from "./nano-paragraph-guard.js";
// The preserved Nano payload is already laid out in GGML blocks. Rebuild only
// the small directory required by llama.cpp. Blob slices keep weights file-backed.
export function ggufView(model){
  if(model.directGGUF)return model.source.file??rangeView(model,new Uint8Array(0));
  const m=model.manifest,meta=model.metadata;
  if(meta?.["general.architecture"]!=="qwen35"||m.quantization!=="NANO_GGML_PRESERVED"||
     m.source_gguf_version!==3)
    throw Error("WASM requires a preserved Qwen3.5 Nano v3 model");
  const alignment=meta["general.alignment"]??32;
  if(!Number.isInteger(alignment)||alignment<1||alignment>4096||(alignment&(alignment-1)))
    throw Error("Invalid GGUF alignment");
  const enc=new TextEncoder();
  let bytes=new Uint8Array(1<<20),view=new DataView(bytes.buffer),pos=0;
  function reserve(n){
    if(pos+n<=bytes.length)return;
    const next=new Uint8Array(Math.max(bytes.length*2,pos+n));
    next.set(bytes);bytes=next;view=new DataView(bytes.buffer);
  }
  function u32(n){reserve(4);view.setUint32(pos,n,true);pos+=4;}
  function u64(n){
    if(!Number.isSafeInteger(n)||n<0)throw Error("Invalid GGUF length");
    u32(n);u32(Math.floor(n/4294967296));
  }
  function str(s){
    if(typeof s!=="string")throw Error("Invalid metadata string");
    reserve(8+3*s.length);
    const {written}=enc.encodeInto(s,bytes.subarray(pos+8));
    u64(written);pos+=written;
  }
  const tensors=[...m.tensors].sort((a,b)=>a.id-b.id);
  u32(0x46554747);u32(3);u64(tensors.length);u64(Object.keys(meta).length);
  for(const [key,value] of Object.entries(meta)){
    str(key);
    if(typeof value==="string"){u32(8);str(value);}
    else if(Array.isArray(value)){
      const strings=typeof value[0]==="string";
      u32(9);u32(strings?8:5);u64(value.length);
      for(const item of value){
        if(strings)str(item);
        else if(Number.isInteger(item))u32(item);
        else throw Error("Unsupported metadata array "+key);
      }
    }else if(typeof value==="boolean"){u32(7);reserve(1);bytes[pos++]=Number(value);}
    else if(Number.isFinite(value)&&(!Number.isInteger(value)||key.endsWith("freq_base")||key.endsWith("epsilon"))){
      u32(6);reserve(4);view.setFloat32(pos,value,true);pos+=4;
    }else if(Number.isInteger(value)&&value>=0&&value<=0xffffffff){u32(4);u32(value);}
    else throw Error("Unsupported metadata "+key);
  }
  for(const t of tensors){
    if(t.encoding!=="GGML_"+t.source_ggml_type+"_PRESERVED"||t.payload_offset%alignment||
       ![0,2,3,8,13,14].includes(t.source_ggml_type)||!Array.isArray(t.dimensions)||
       t.dimensions.length<1||t.dimensions.length>4)throw Error("Invalid tensor "+t.name);
    str(t.name);u32(t.dimensions.length);
    for(const n of t.dimensions)u64(n);
    u32(t.source_ggml_type);u64(t.payload_offset);
  }
  reserve(alignment);
  const header=bytes.subarray(0,Math.ceil(pos/alignment)*alignment);
  if(!model.source.file)return rangeView(model,header);
  return new Blob([header,model.source.file.slice(model.payloadOffset)]);
}

// wllama 4 async file I/O uses size and slice(...).arrayBuffer(). Retain
// at most one verified Nano shard between reads, even on a low-disk host.
function rangeView(model,header){
  const direct=model.directGGUF;
  const size=direct?model.source.size:header.length+model.payloadBytes;
  if(size>=2**32)throw Error("Remote WASM view requires a model under 4 GiB");
  let previous,buffer;
  async function read(start,end){
    if(direct)return (await model.source.read(start,end)).buffer;
    const result=new Uint8Array(end-start);
    if(start<header.length)result.set(header.subarray(start,end));
    for(const shard of model.manifest.shards){
      const base=header.length+shard.offset_bytes;
      const left=Math.max(start,base),right=Math.min(end,base+shard.size_bytes);
      if(right<=left)continue;
      if(previous!==shard){
        const offset=model.payloadOffset+shard.offset_bytes;
        const data=await model.source.read(offset,offset+shard.size_bytes);
        if(await digest(data)!==shard.sha256.toLowerCase())throw Error("Bad Nano shard checksum");
        previous=shard;buffer=data;
      }
      result.set(buffer.subarray(left-base,right-base),left-start);
    }
    return result.buffer;
  }
  return {size,slice(start=0,end=size){
    end=Math.min(end,size);
    if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start<0||end<start)
      throw Error("Invalid WASM range");
    return {size:end-start,arrayBuffer:()=>read(start,end)};
  }};
}

// One inference slot per serialized Nano worker. The caller can host the
// optional wllama ESM and wasm files together on the application origin.
export function checkCpuModel(model){
  const tensors=model.manifest?.tensors;
  if(!tensors?.length)throw Error("Missing CPU model dimensions");
  let count=0;
  for(const t of tensors){
    if(!Array.isArray(t.dimensions)||!t.dimensions.length||
       t.dimensions.some(d=>!Number.isSafeInteger(d)||d<1))throw Error("Invalid CPU model dimensions");
    const n=t.dimensions.reduce((product,d)=>product*d,1);
    if(!Number.isSafeInteger(n)||n<=0)throw Error("Invalid CPU model dimensions");
    count+=n;
    if(count>2_000_000_000)throw Error("CPU mode supports up to 2B parameters. Select 0.8B or 2B, or use WebGPU for larger models.");
  }
}

export async function loadCpu(model,options,signal,assets){
  checkCpuModel(model);
  const file=ggufView(model);
  const small=navigator.deviceMemory!=null && navigator.deviceMemory<=4;
  const context=options.context??Math.min(small?1024:2048,model.metadata[model.metadata["general.architecture"]+".context_length"]);
  const cores=navigator.hardwareConcurrency||1;
  const threads=options.cpuThreads??Math.min(small?4:8,Math.max(1,cores-1));
  if(!Number.isSafeInteger(threads)||threads<1||threads>cores)throw Error("Invalid cpuThreads");
  if(!Number.isSafeInteger(context)||context<1||context>model.metadata[model.metadata["general.architecture"]+".context_length"])
    throw Error("Invalid WASM context");
  if(options.wasmBase){
    const base=new URL(options.wasmBase,location.origin);
    if(base.origin!==location.origin||!base.pathname.endsWith("/"))throw Error("wasmBase must be a same-origin directory");
    assets={module:new URL("index.js",base).href,wasm:new URL("wasm/wllama.wasm",base).href};
  }
  signal.throwIfAborted();
  const {Wllama}=await import(assets.module);
  const engine=new Wllama({default:assets.wasm},{allowOffline:true});
  const n=crossOriginIsolated?threads:1;
  let closed=false;
  async function dispose(){
    if(!closed){closed=true;await engine.exit();}
  }
  try{
    await engine.loadModel([file],{n_ctx:context,n_threads:n,n_parallel:1,
      n_gpu_layers:0,offload_kqv:false,token_embd_on_gpu:false});
    signal.throwIfAborted();
  }catch(error){await dispose().catch(()=>{});throw error;}
  let reuse=false;
  async function generate(prompt,maxTokens,abort,emit,session){
    const start=performance.now();
    const length=(await engine.tokenize(prompt)).length;
    if(!length||length>=context||!Number.isSafeInteger(maxTokens)||maxTokens<1)
      throw Error("Invalid WASM input length or generation limit");
    abort.throwIfAborted();
    let text="",first=null,reason,timings;
    const cache=reuse;
    reuse=false;
    const {temperature=0,seed=42,topK=40,topP=1}=session?.sampling??{};
    const localAbort=new AbortController();
    const cancel=()=>localAbort.abort();
    abort.throwIfAborted();
    abort.addEventListener("abort",cancel,{once:true});
    let paragraphRepeat=false;
    try { await engine.createCompletion({prompt,temperature,seed,...(temperature?{top_k:topK,top_p:topP,min_p:0}:{}),stream:true,abortSignal:localAbort.signal,
      max_tokens:Math.min(maxTokens,context-length),cache_prompt:cache,
      onData:chunk=>{
        const choice=chunk.choices[0];
        if(choice?.text){
          first??=performance.now();
          if(paragraphRepeat)return;
          text+=choice.text;
          emit({text:choice.text});
          if(repeatedParagraph(text)){paragraphRepeat=true;localAbort.abort();return;}
        }
        reason=choice?.finish_reason??reason;
        timings=chunk.timings??timings;
      }}); } catch(error) { if(!paragraphRepeat||abort.aborted)throw error; }
    finally { abort.removeEventListener("abort",cancel); }
    abort.throwIfAborted();
    const end=performance.now();
    reuse=!paragraphRepeat&&options.cpuCache!==false;
    // OpenAI streaming provides text, not the original sampled IDs.
    const tokenIds=await engine.tokenize(text,{parseSpecial:false});
    const decodeMs=first===null?0:end-first;
    const stopReason=paragraphRepeat?"repeated_paragraph":reason==="stop"?"eos":length+tokenIds.length>=context?"context":"length";
    return {text,tokenIds,tokenIdSource:"retokenized",tokenCount:tokenIds.length,promptTokenCount:length,
      reusedTokens:timings?.cache_n??0,stopReason,lastStopTokenId:null,
      firstTokenMs:first===null?null:first-start,totalMs:end-start,decodeMs,
      tokensPerSecond:decodeMs?1000*Math.max(0,tokenIds.length-1)/decodeMs:0};
  }
  return {meta:model.metadata,dispose,generate,
    tokenizer:{encode:text=>engine.tokenize(text),decode:ids=>engine.detokenize(ids)},
    reset:()=>{reuse=false;},
    diagnostics:{format:model.manifest.quantization,payloadBytes:model.payloadBytes,
      threads:engine.isMultithread()?n:1,context,cachePrompt:options.cpuCache!==false}};
}
