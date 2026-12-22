// Read the original GGUF vocabulary and metadata embedded in FRMIX.
// Keep file offsets in JS numbers (the models regularly exceed 4 GiB).
const decoder = new TextDecoder();
const bytes = [96,160,288,416,544,672,800,1056,2048,136,576];
const align = (n,a) => Math.ceil(n/a)*a;

export function parseGGUF(buffer) {
  const view=new DataView(buffer);
  let p=0;
  function read(method,n) {
    const value=Number(view[method](p,true)); p+=n;
    if(!Number.isFinite(value)||Math.abs(value)>Number.MAX_SAFE_INTEGER) throw Error("Invalid GGUF field");
    return value;
  }
  const u32=()=>read("getUint32",4), u64=()=>read("getBigUint64",8);
  const str=()=>{const n=u64();const value=decoder.decode(new Uint8Array(buffer,p,n));p+=n;return value;};
  function value(k) {
    if(k===8)return str();
    if(k===9){
      const type=u32(),len=u64();
      if(len>buffer.byteLength || type===9)throw Error("Invalid GGUF array");
      return Array.from({length:len},()=>value(type));
    }
    const spec=["Uint8","Int8","Uint16","Int16","Uint32","Int32","Float32","Uint8","","","BigUint64","BigInt64","Float64"][k];
    if(!spec)throw Error("Invalid GGUF type");
    return read("get"+spec,parseInt(spec.match(/\d+/)[0],10)/8);
  }
  if(u32()!==0x46554747||u32()!==3)throw Error("Expected GGUF v3");
  const count=u64(), fields=u64(),meta=Object.create(null), tensors=[];
  for(let i=0;i<fields;i++){const key=str();meta[key]=value(u32());}
  for(let i=0;i<count;i++){
    const name=str(),rank=u32();
    if(rank<1||rank>4)throw Error("Invalid GGUF rank");
    const dims=Array.from({length:rank},u64);
    tensors.push({name,dims,kind:u32(),offset:u64()});
  }
  return {meta,tensors,start:align(p,meta["general.alignment"]??32)};
}

// FRMIX04 stores codec nibbles in logical order followed by one payload
// per precision. Expand only the directory while loading a GPU chunk.
export function index128(data,at,n,length,directory,first){
  const words=[3,5,9,13,17,21,25,33,64];
  const next=new Uint32Array(words.length);
  for(let j=0;j<n;j++){
    const id=(data[at+(j>>3)]>>>((j&7)*4))&15;
    if(id>=words.length)throw Error("Invalid 128-weight codec");
    directory[first+j]=id;
    next[id]++;
  }
  let ptr=at+Math.ceil(n/8);
  for(let id=0;id<words.length;id++){
    const count=next[id];next[id]=ptr;ptr+=count*words[id];
  }
  if(ptr!==at+length/4||ptr>data.length||ptr>0x10000000)throw Error("Bad 128-weight tile bounds");
  for(let j=0;j<n;j++){
    const id=directory[first+j];
    directory[first+j]=next[id]*16+id;
    next[id]+=words[id];
  }
}

export async function openMixed(source,signal) {
  const file=typeof source!=="string";
  let size=file?source.size:0, cache, base=0;
  async function range(offset,n,prefetch=2<<20) {
    signal?.throwIfAborted();
    if(!Number.isSafeInteger(offset)||offset<0||!Number.isSafeInteger(n)||n<=0||n>1073741824)throw Error("Invalid model range");
    if(cache && offset>=base && offset+n<=base+cache.byteLength)
      return cache.slice(offset-base,offset-base+n);
    const length=Math.max(n,prefetch);
    if(file)cache=await source.slice(offset,offset+length).arrayBuffer();
    else {
      const r=await fetch(source,{signal,headers:{Range:`bytes=${offset}-${offset+length-1}`}});
      if(r.status!==206)throw Error("Qwen3.5 requires HTTP byte ranges (206)");
      const total=Number(r.headers.get("Content-Range")?.split("/")[1]);
      if(total)size=total;
      cache=await r.arrayBuffer();
    }
    base=offset;
    if(cache.byteLength<n)throw Error("Truncated model");
    return cache.byteLength===n?cache:cache.slice(0,n);
  }
  const head=await range(0,16);
  const magic=decoder.decode(new Uint8Array(head,0,8));
  if(magic==="FRNANO3\0"){
    const {NanoV3ModelFile}=await import("./nano-v3-reader.js");
    const {hybridBlocks}=await import("./nano-qwen35-blocks.js");
    return hybridBlocks(await (file?NanoV3ModelFile.fromFile(source):NanoV3ModelFile.fromUrl(source,signal)),signal);
  }
  let manifest, offsets;
  const small=magic==="FRMIX04\0";
  const scalarFF=magic==="FRVQ003\0";
  const distilled=scalarFF||magic==="FRVQ002\0";
  const vq=distilled||magic==="FRVQ001\0";
  if(small||vq||/^FRMIX0[123]\0$/.test(magic)){
    const end=Number(new DataView(head).getBigUint64(8,true));
    if(!size||end<16||end>=size||size-end>64<<20)throw Error("Missing file length or invalid FRMIX footer");
    manifest=JSON.parse(decoder.decode(await range(end,size-end)));
    if(manifest.group!==(small?128:1024)||manifest.block!==128||(vq ? !Array.isArray(manifest.book)||manifest.book.length!==256||
       manifest.book.some(v=>!Number.isInteger(v)||v<0||v>0xffffffff) :
       manifest.bits.join()!=="0.5,1,2,3,4,5,6,8,16"))throw Error("Unsupported mixed layout");
    if(distilled&&(!Array.isArray(manifest.book7)||manifest.book7.length!==128||
      manifest.book7.some(v=>!Number.isInteger(v)||v<0||v>0xffffffff)))throw Error("Bad 7-bit dictionary");
    offsets=[16];
    for(const [length,n] of manifest.tiles){
      if(!Number.isInteger(n)||n<0||n>(small?32768:4096)||!Number.isInteger(length)||length<=0)throw Error("Invalid tile");
      if(vq&&n&&length!==528*n&&!(distilled&&length===464*n)&&!(scalarFF&&length===400*n))throw Error("Bad vector group size");
      offsets.push(offsets.at(-1)+length);
    }
    let cursor=offsets.at(-1);
    for(const item of Object.values(manifest.lora?.entries??{})){
      if(item.offset!==cursor)throw Error("Misaligned adapter");
      cursor+=item.bytes;
    }
    if(cursor!==end)throw Error("Invalid payload bounds");
  } else if(!magic.startsWith("GGUF"))throw Error("Expected FRMIX or Q4_0 GGUF");
  const header=parseGGUF(await range(manifest?16:0,manifest?manifest.tiles[0][0]:Math.min(size||16<<20,16<<20)));
  const {meta}=header;
  if(meta["general.architecture"]!=="qwen35")throw Error("Expected a dense Qwen3.5 text checkpoint");
  const tensors=new Map((manifest?.tensors??header.tensors).map(t=>[t.name,t]));
  if(distilled){
    const removed=manifest.distill?.removed;
    const ff=meta["qwen35.feed_forward_length"]-removed;
    if(!Number.isSafeInteger(removed)||removed<0||ff<=0||ff%1024)throw Error("Invalid pruned width");
    for(const t of tensors.values()){
      if(scalarFF&&/^blk\.\d+\.ffn_(gate|up|down)\.weight$/.test(t.name)){
        if(t.vqBits!==6||!t.groups||t.h32===undefined)throw Error("Expected H32 scalar Q3 FFN");
        continue;
      }
      if(t.vqBits!==undefined&&t.vqBits!==8&&!(t.vqBits===7&&t.name.endsWith(".ffn_up.weight")))
        throw Error("Unsupported distilled precision");
    }
    meta["qwen35.feed_forward_length"]=ff;
  }
  const literal=async t=>{
    const n=t.dims.reduce((a,b)=>a*b,1);
    const buf=await range(manifest?offsets[t.first]:header.start+t.offset,n*(t.kind===0?4:2));
    if(t.kind===0)return new Float32Array(buf);
    if(t.kind!==30)throw Error("Expected F32 or BF16: "+t.name);
    const out=new Float32Array(n), dst=new Uint32Array(out.buffer), src=new Uint16Array(buf);
    for(let i=0;i<n;i++)dst[i]=src[i]<<16;
    return out;
  };
  async function* chunks(t,limit) {
    const [width,height]=t.dims;
    const groupSize=small?128:1024;
    if(width%groupSize!==0)throw Error("Incomplete groups: "+t.name);
    const stripes=width/groupSize,total=stripes*height;
    let group=0,idx=t.first;
    if(vq){
      // Whole rows, with no group directory, scatter or partial-dot scratch.
      const stride=t.vqBits===6?400:t.vqBits===7?464:528;
      let groups=0;
      while(groups<total){
        const n=manifest.tiles[idx++]?.[1];
        if(!n||manifest.tiles[idx-1][0]!==n*stride||groups+n>total)throw Error("Missing VQ groups");
        groups+=n;
      }
      const step=Math.floor(limit/(stride*stripes))*stripes;
      if(!step)throw Error("VQ row exceeds storage binding limit");
      for(;group<total;group+=step){
        const count=Math.min(step,total-group);
        const data=new Uint32Array(await range(offsets[t.first]+group*stride,count*stride));
        yield {data,group,stripes,rows:count/stripes};
      }
      return;
    }
    while(group<total){
      let count=0,length=0,first=idx;
      if(manifest){
        if(!t.groups)throw Error("Expected mixed matrix "+t.name);
        while(group+count<total){
          const [len,n]=manifest.tiles[idx]??[];
          if(!n||(small&&(n%stripes||len%4))||group+count+n>total||len>limit)throw Error("Bad matrix tile");
          if(length+len>limit)break;
          count+=n;length+=len;idx++;
        }
      } else {
        if(t.kind!==2)throw Error("Only pure GGUF Q4_0 matrices are supported");
        count=Math.min(total-group,Math.floor(limit/576));length=count*576;
      }
      const raw=await range(manifest?offsets[first]:header.start+t.offset+group*576,length);
      const data=new Uint32Array(raw), directory=new Uint32Array(count);
      if(manifest){
        let at=0,k=0;
        for(let tile=first;tile<idx;tile++){
          const [len,n]=manifest.tiles[tile];
          if(small){
            index128(data,at,n,len,directory,k);
            k+=n;at+=len/4;
            continue;
          }
          let ptr=at+n;
          for(let j=0;j<n;j++){
            const entry=data[at+j],codec=entry&15;
            if(codec>9||at+n+(entry>>>4)!==ptr)throw Error("Invalid mixed group");
            directory[k++]=ptr*16+codec;
            ptr+=bytes[codec]/4;
          }
          if(ptr!==at+len/4)throw Error("Invalid matrix length");
          at=ptr;
        }
      }else for(let j=0;j<count;j++)directory[j]=j*144*16+10;
      yield {data,directory,group,stripes};
      group+=count;
    }
  }
  async function* q4Rows(t,limit){
    const [cols,rows]=t.dims;
    if(manifest||t.kind!==2||cols%64)throw Error("Expected aligned Q4_0 rows");
    const stride=cols/32*18, step=Math.floor(limit/stride);
    if(!step)throw Error("Q4 row exceeds binding limit");
    for(let start=0;start<rows;start+=step){
      const count=Math.min(step,rows-start);
      yield {start,count,data:new Uint32Array(await range(header.start+t.offset+start*stride,count*stride))};
    }
  }
  return {meta,tensors,literal,chunks,q4Rows,groupSize:small?128:1024,book7:distilled?new Uint32Array(manifest.book7):null,book:vq?new Uint32Array(manifest.book):null,format:manifest?magic.slice(0,7):"Q4_0",size,
    async rotation(t){
      if(!vq||t.h32===undefined)return null;
      const n=t.dims[0];
      if(n%32||manifest.tiles[t.h32]?.[0]!==4*n||manifest.tiles[t.h32][1])throw Error("Invalid VQ rotation");
      const d=new Float32Array(await range(offsets[t.h32],4*n));
      for(let j=0;j<n;j++){
        if(!d[j]||!Number.isFinite(d[j]))throw Error("Invalid VQ scaling");
        d[j]=1/(Math.sqrt(32)*d[j]);
      }
      return d;
    },
    async adapter(t){
      const item=manifest?.lora?.entries[t.name];
      if(!item)return;
      const [width,height]=t.dims;
      if(item.rank<1||item.rank>64||item.bytes!==2*item.rank*(width+height))throw Error("Bad LoRA shape");
      const data=await range(item.offset,item.bytes,0);
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data)),b=>b.toString(16).padStart(2,"0")).join("");
      if(hash!==item.sha256)throw Error("LoRA checksum mismatch");
      return {data:new Uint32Array(data),rank:item.rank};
    }};
}
