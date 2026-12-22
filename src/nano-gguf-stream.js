// Walk the GGUF directory in disk order, independently of graph order.
// Coalesce neighbours without splitting an existing GPU binding.
export async function streamWeights(file,tensors,limit,signal,progress,upload,uploadRows,queue){
  const groups=[],weights=new Map();
  function add(t,offset,length,start,count){
    const end=offset+length;
    let group=groups.at(-1);
    if(!group||offset-group.end>4096||end-group.offset>64*1024**2){
      group={offset,parts:[],uploadBytes:0};
      groups.push(group);
    }
    group.end=end;
    // K blocks may expand on upload. Use the same upper bound as the binding planner.
    group.uploadBytes+=t.codec>=13?count*t.dims[0]*1.25:length;
    group.parts.push({t,offset,length,start,count});
  }
  for(const entry of file.manifest.tensors){
    const t=tensors.get(entry.name);
    if(t.expert)continue;
    const base=file.payloadOffset+entry.payload_offset;
    if(!t.codec){
      add(t,base,entry.payload_bytes);
      continue;
    }
    const [cols,rows]=t.dims;
    const step=Math.floor(limit/(t.codec>=13?cols*1.25:t.stride));
    if(step<1)throw Error("GGUF row exceeds GPU binding limit");
    weights.set(t,[]);
    for(let start=0;start<rows;start+=step){
      const count=Math.min(step,rows-start);
      add(t,base+start*t.stride,count*t.stride,start,count);
    }
  }
  let pendingBytes=0,next=0,done=0;
  const stats={reads:groups.length,bytes:0,waitMs:0,prepareMs:0,flushes:0,uploadWaitMs:0,peakPendingBytes:0};
  function prefetch(){
    while(next<groups.length&&next-done<3){
      const g=groups[next],size=g.end-g.offset;
      if(pendingBytes&&pendingBytes+size>256*1024**2)break;
      pendingBytes+=size;
      g.pending=file.source.read(g.offset,g.end,signal).catch(error=>({error}));
      next++;
    }
  }
  // Mapped-at-creation uploads can retain staging memory until the queue
  // advances. Bound the outstanding copies during large model loads only.
  const budget=queue && file.payloadBytes>512*1024**2 ? Math.min(limit,256*1024**2) : Infinity;
  let pendingUpload=0;
  async function drain(){
    const start=performance.now();
    queue.submit([]);
    await queue.onSubmittedWorkDone();
    signal.throwIfAborted();
    stats.uploadWaitMs+=performance.now()-start;
    stats.flushes++;
    pendingUpload=0;
  }
  for(const g of groups){
    signal.throwIfAborted();
    prefetch();
    // The next read is already in flight while the GPU retires the previous copies.
    if(pendingUpload && pendingUpload+g.uploadBytes>budget)await drain();
    const before=performance.now();
    const bytes=await g.pending;
    if(bytes.error)throw bytes.error;
    signal.throwIfAborted();
    stats.waitMs+=performance.now()-before;
    const ready=performance.now();
    g.pending=null;
    pendingBytes-=bytes.length;
    done++;
    prefetch();
    for(const {t,offset,length,start,count} of g.parts){
      const at=bytes.byteOffset+offset-g.offset;
      if(t.codec){
        const data=new Uint32Array(bytes.buffer,at,length/4);
        weights.get(t).push({start,count,w:uploadRows(t,data)});
      }else{
        weights.set(t,upload(new Uint8Array(bytes.buffer,at,length)));
      }
    }
    stats.prepareMs+=performance.now()-ready;
    stats.bytes+=bytes.length;
    pendingUpload+=g.uploadBytes;
    stats.peakPendingBytes=Math.max(stats.peakPendingBytes,pendingUpload);
    progress({type:"PROGRESS",phase:"model",
      reusedBytes:file.storage?.reusedBytes,downloadedBytes:file.storage?.downloadedBytes,
      uploadedBytes:stats.bytes,completedBytes:g.end-file.payloadOffset,
      totalBytes:file.payloadBytes,message:"GGUF "+done+"/"+groups.length});
  }
  if(pendingUpload&&Number.isFinite(budget))await drain();
  return {weights,stats};
}
