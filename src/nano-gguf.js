import {isMoE} from "./nano-moe.js";
import {ggmlLayouts as layouts,tensorShape,describeDecoder} from "./nano-model-layout.js";
import {parseGGUF} from "./nano-mixed-reader.js";
import {NanoV3ModelFile,BlobRangeSource,HttpRangeSource} from "./nano-v3-reader.js";

// Index a single GGUF v3 in memory. All payload offsets still refer to the
// input file. hybridBlocks and the WebGPU executor are shared with Nano.
export async function openGGUF({file,url,options},signal,notify){
  if(!file&&options?.modelCache==="offline")throw Error("Offline GGUF requires a local file");
  const source=file?new BlobRangeSource(file):new HttpRangeSource(url,signal);
  if(!file)source.validateVersion=true;
  let length=16<<20,header;
  while(!header){
    signal.throwIfAborted();
    const bytes=await source.read(0,Math.min(length,source.size??length),signal);
    try{header=parseGGUF(bytes.buffer);}
    catch(e){
      if(!(e instanceof RangeError)||length>=source.size||length>=64<<20)throw e;
      length*=2;
    }
  }
  const {meta,start}=header;
  if((meta["split.count"]??1)!==1)throw Error("Split GGUF files are not supported");
  const decoder=!isMoE(meta)&&meta["general.architecture"]!=="qwen35"
    ?describeDecoder(meta,new Map(header.tensors.map(t=>[t.name,t]))):null;
  const alignment=meta["general.alignment"]??32;
  if(!Number.isSafeInteger(alignment)||alignment<=0||alignment>4096||(alignment&(alignment-1))||
     !Number.isSafeInteger(start)||start<1||start>=source.size)throw Error("Invalid GGUF alignment");
  const tensors=header.tensors.map(({name,dims,kind,offset},id)=>{
    if(!layouts.has(kind))throw Error("Unsupported GGML type "+kind+" for "+name);
    dims=tensorShape(dims,name);
    const [block,size]=layouts.get(kind);
    const elements=dims.reduce((x,y)=>x*y,1),bytes=elements/block*size;
    if(dims.some(n=>n<1)||dims[0]%block||offset%alignment||!Number.isSafeInteger(elements)||
       !Number.isSafeInteger(bytes)||bytes>source.size-start-offset)
      throw Error("Invalid GGUF tensor "+name);
    return {name,id,dimensions:dims,elements,source_ggml_type:kind,encoding:"GGML_"+kind+"_PRESERVED",
      payload_offset:offset,payload_bytes:bytes};
  }).sort((a,b)=>a.payload_offset-b.payload_offset);
  let end=0;
  for(const t of tensors){
    if(t.payload_offset<end)throw Error("Overlapping GGUF tensors");
    end=t.payload_offset+t.payload_bytes;
  }
  const manifest={model_metadata:meta,quantization:"NANO_GGML_PRESERVED",source_gguf_version:3,
    tensors,shards:[]};
  // The range cache wraps this reader. Only a cache miss reaches it.
  if (notify && !file) {
    notify({type:"PROGRESS",phase:"weights",cache:options?.modelCache,backend:options?.backend,cpu:options?.backend==="wasm"});
    const read=source.read.bind(source);
    let announced=false;
    source.read=(...args)=>{
      if(!announced)notify({type:"PROGRESS",phase:"download",cpu:options?.backend==="wasm"});
      announced=true;
      return read(...args);
    };
  }
  const model=new NanoV3ModelFile(source,manifest,start,source.size-start);
  model.directGGUF=true;
  model.decoder=decoder;
  if(!file&&options?.backend!=="wasm")
    await (await import("./nano-gguf-cache.js")).cacheGGUF(model,options);
  return model;
}
