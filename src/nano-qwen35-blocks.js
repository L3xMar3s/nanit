import {ggmlLayouts,tensorShape} from "./nano-model-layout.js";
import {kernel} from "./nano-mixed-kernels.js";

// Expose the standard v3 directory to the hybrid executor. Read whole rows,
// including chunks of the tied vocabulary, without expanding weights on CPU.
export function hybridBlocks(file,signal,moe=false){
  if(!moe&&!file.decoder&&file.metadata?.["general.architecture"]!=="qwen35")throw Error("Expected Qwen3.5 metadata");
  const tensors=new Map();
  const exact=file.manifest.quantization==="NANO_GGML_PRESERVED";
  for(const t of file.manifest.tensors){
    const dims=tensorShape(t.dimensions,t.name);
    if(dims.reduce((a,b)=>a*b,1)!==t.elements)throw Error("Invalid dimensions: "+t.name);
    const expert=moe&&t.name.endsWith("_exps.weight");
    if(expert&&exact&&[0,1,30].includes(t.source_ggml_type)){
      const codec=t.source_ggml_type,stride=dims[0]*(codec===0?4:2);
      if(dims.length!==3||stride%4||dims[1]*dims[2]*stride!==t.payload_bytes)
        throw Error("Invalid floating point expert "+t.name);
      tensors.set(t.name,{name:t.name,dims,kind:2,codec,stride,offset:t.payload_offset,expert:true});
      continue;
    }
    if(exact&&ggmlLayouts.has(t.source_ggml_type)&&![0,30].includes(t.source_ggml_type)){
      const codec=t.source_ggml_type;
      const [values,size]=ggmlLayouts.get(codec),stride=dims[0]/values*size;
      if(t.encoding!=="GGML_"+codec+"_PRESERVED"||dims.length!==(expert?3:2)||dims[0]%values||
         stride%4||dims[1]*stride*(expert?dims[2]:1)!==t.payload_bytes)throw Error("Invalid GGML rows: "+t.name);
      tensors.set(t.name,{name:t.name,dims,kind:2,codec,stride,offset:t.payload_offset});
      continue;
    }
    const kind={NANO_A4B128:2,GGML_0_PRESERVED:0,GGML_30_PRESERVED:30}[t.encoding];
    if(!Number.isInteger(kind))throw Error("Unsupported tensor encoding: "+t.encoding+" "+t.name);
    tensors.set(t.name,{name:t.name,dims,kind});
  }
  return {gguf:file.directGGUF?file:null,meta:file.metadata,tensors,format:exact?"NANO_GGML_PRESERVED":"NANO_A4B128",size:file.payloadBytes,
    async literal(t){
      if(t.kind===0)return (await file.readF32Vector(t.name,signal)).values;
      const {encoded}=await file.readBF16Matrix(t.name,signal);
      const src=new Uint16Array(encoded.buffer,encoded.byteOffset,encoded.byteLength/2);
      const out=new Uint32Array(src.length);
      for(let j=0;j<src.length;j++)out[j]=src[j]<<16;
      return new Float32Array(out.buffer);
    },
    async *q4Rows(t,limit){
      const [cols,rows]=t.dims;
      if(t.codec){
        const step=Math.floor(limit/(t.codec>=13?cols*1.25:t.stride));
        if(step<1)throw Error("GGML row exceeds binding limit");
        for(let start=0;start<rows;start+=step){
          signal?.throwIfAborted();
          const count=Math.min(step,rows-start);
          const base=file.payloadOffset+t.offset+start*t.stride;
          const bytes=await file.source.read(base,base+count*t.stride,signal);
          if(bytes.byteLength!==count*t.stride)throw Error("Truncated "+t.name);
          const aligned=bytes.byteOffset%4?bytes.slice():bytes;
          yield {start,count,data:new Uint32Array(aligned.buffer,aligned.byteOffset,aligned.byteLength/4)};
        }
        return;
      }
      const step=Math.floor(limit/(cols/128*68));
      if(!step||!rows||cols%128)throw Error("Invalid A4B128 row: "+t.name);
      for(let start=0;start<rows;start+=step){
        signal?.throwIfAborted();
        const count=Math.min(step,rows-start);
        const {encoded}=await file.readA4B128Rows(t.name,start,count,signal);
        // Move the headers to a separate tail in-place, once at load.
        // The disk format remains 17 words/block, the GPU reads aligned codes.
        const data=new Uint32Array(encoded.buffer,encoded.byteOffset,encoded.byteLength/4);
        const headers=new Uint32Array(data.length/17);
        for(let b=0;b<headers.length;b++){
          headers[b]=data[b*17];
          for(let k=0;k<16;k++)data[b*16+k]=data[b*17+1+k];
        }
        data.set(headers,headers.length*16);
        yield {start,count,data};
      }
    }};
}

// Four rows share each pair of input vectors and one workgroup reduction.
// The last group duplicates a valid row for padding, then masks its store.
export function a4Rows(embed=false){
  if(embed)return kernel("W:u P:u S:u Y:w",`
    let id=S[2u+S[1]];
    if(id<P[0]||id-P[0]>=P[1]||i>=P[2]){return;}
    let b=(id-P[0])*P[2]+i;
    let header=W[P[1]*(P[2]/8u)+b/128u];
    let q=(W[b/8u]>>((i%8u)*4u))&15u;
    Y[i]=(f32(q)-f32((header>>16u)&255u))*unpack2x16float(header).x;`);
  return kernel("W:u P:u X:v4 Y:w",`
    let row=h*4u;
    if(row>=P[1]){return;}
    let n=P[2]/8u;
    var sums=vec4f(0.);
    for(var j=l;j<n;j+=128u){
      let x=X[j*2u];let y=X[j*2u+1u];
      ${Array.from({length:4},(_,r)=>`{
        let at=min(row+${r}u,P[1]-1u)*n+j;
        let header=W[P[1]*n+at/16u];
        let scale=unpack2x16float(header).x;
        let zero=vec4f(f32((header>>16u)&255u));
        let bits=vec4u(W[at]);
        let lo=vec4f((bits>>vec4u(0,4,8,12))&vec4u(15))-zero;
        let hi=vec4f((bits>>vec4u(16,20,24,28))&vec4u(15))-zero;
        sums[${r}]+=scale*(dot(lo,x)+dot(hi,y));
      }`).join("\n")}
    }
    parts[l]=sums;workgroupBarrier();
    for(var stride=64u;stride>0u;stride>>=1u){
      if(l<stride){parts[l]+=parts[l+stride];}
      workgroupBarrier();
    }
    if(l<4u&&row+l<P[1]){Y[P[0]+row+l]=parts[0][l];}`,
    "var<workgroup> parts:array<vec4f,128>;");
}

