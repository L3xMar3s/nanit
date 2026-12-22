import {kernel} from "./nano-mixed-kernels.js";
import {prefillShaders} from "./nano-qwen35-prefill.js";

// Transpose groups of four GGML Q8_0 blocks. One coalesced u32 per lane
// holds codes for columns l, l+32, l+64 and l+96. Scales stay bit-exact.
export function packQ8(data){
  if(data.byteLength%136)throw Error("Incomplete Q8 tile");
  const src=new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
  const out=new Uint32Array(data.byteLength/4);
  const scales=src.length/136*32;
  for(let b=0,p=0,s=scales;b<src.length;b+=136){
    out[s++]=src[b]|src[b+1]<<8|src[b+34]<<16|src[b+35]<<24;
    out[s++]=src[b+68]|src[b+69]<<8|src[b+102]<<16|src[b+103]<<24;
    for(let i=b+2;i<b+34;i++)out[p++]=src[i]|src[i+34]<<8|src[i+68]<<16|src[i+102]<<24;
  }
  return out;
}

function projection(half,pair){
  const decode=(w,v)=>`{
    let signedQ=unpack4xI8(${w}[tile*32u+lane]);
    let scale=vec4f(unpack2x16float(${w}[s]),unpack2x16float(${w}[s+1u]));
    let weights=${half?"vec4f(vec4h(signedQ)*vec4h(scale))":"vec4f(signedQ)*scale"};
    ${v}+=weights*xv;
  }`;
  // Preserve the reduction order of sum128 for each projection.
  return (half?"enable f16;\n":"")+kernel("W:u P:u X:f Y:w"+(pair?" U:u Z:w":""),`
    let lane=l%32u;let row=h*4u+l/32u;
    var a=vec4f(0.);${pair?"var b=vec4f(0.);":""}
    if(row<P[1]){
      let cols=P[2];
      for(var k=0u;k<cols;k+=128u){
        let tile=(row*cols+k)/128u;
        let s=P[1]*(cols/4u)+tile*2u;
        let j=k+lane;
        let xv=vec4f(X[j],X[j+32u],X[j+64u],X[j+96u]);
        ${decode("W","a")}
        ${pair?decode("U","b"):""}
      }
    }
    scratch[l]=(a.x+a.z)+(a.y+a.w);
    ${pair?"other[l]=(b.x+b.z)+(b.y+b.w);":""}
    workgroupBarrier();
    for(var d=16u;d>0u;d>>=1u){
      if(lane<d){
        scratch[l]+=scratch[l+d];
        ${pair?"other[l]+=other[l+d];":""}
      }
      workgroupBarrier();
    }
    if(lane==0u&&row<P[1]){
      Y[P[0]+row]=scratch[l];
      ${pair?"Z[P[0]+row]=other[l];":""}
    }`,pair?"var<workgroup> other:array<f32,128>;":"");
}

export async function tuneQ8(device,kernels,tuning,tensors,batch,width,signal){
  const matrices=[...tensors.values()].filter(t=>t.codec===8&&!t.expert&&
    t!==tensors.get("token_embd.weight")&&t.dims.length===2&&t.dims[0]%128===0);
  if(!matrices.length||!kernels.ggml8||batch<2)return null;
  const cols=matrices.find(t=>t.dims[0]===width)?.dims[0]??matrices[0].dims[0];
  const pairs=new Set();
  for(const t of matrices){
    const suffix=["attn_k","ffn_gate_shexp","ssm_alpha"].find(s=>t.name.endsWith("."+s+".weight"));
    if(!suffix||t.dims[0]!==cols)continue;
    const mate={attn_k:"attn_v",ffn_gate_shexp:"ffn_up_shexp",ssm_alpha:"ssm_beta"}[suffix];
    const u=tensors.get(t.name.replace("."+suffix+".","."+mate+"."));
    if(matrices.includes(u)&&u.dims[0]===cols&&u.dims[1]===t.dims[1]){
      pairs.add(t);pairs.add(u);
    }
  }
  const rows=Math.min(pairs.size?Math.max(...Array.from(pairs,t=>t.dims[1])):2048,Math.floor((8<<20)/(cols*34/32)));
  if(rows<4)return null;
  const U=GPUBufferUsage,owned=[],stats={selected:false,cols,rows,tests:[]};
  tuning.q8Layout=stats;
  const start=performance.now();
  function alloc(size,usage=U.STORAGE|U.COPY_DST){
    const buf=device.createBuffer({size,usage});owned.push(buf);return buf;
  }
  function input(data){
    const buf=alloc(data.byteLength);
    device.queue.writeBuffer(buf,0,data);
    return buf;
  }
  async function compile(label,code){
    const module=device.createShaderModule({label,code});
    return device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
  }
  function bind(pipeline,args,n){
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries:args.map((buffer,binding)=>({binding,resource:{buffer}}))});
    return pass=>{
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(n);
    };
  }
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let winner=null;
  try{
    const weights=[],packed=[];
    for(let j=0;j<2;j++){
      const data=new Uint16Array(rows*cols/32*17);
      for(let i=0;i<data.length;i++)data[i]=i%17===0?0x1831+(i%1337):(i*719+33+j*3599)&65535;
      weights.push(input(data));packed.push(input(packQ8(data)));
    }
    const p=input(Uint32Array.of(0,rows,cols,rows));
    const x=input(Float32Array.from({length:cols},(_,i)=>Math.sin(i*1.53)*0.7));
    const outputs=weights.map(()=>alloc(rows*4,U.STORAGE|U.COPY_SRC|U.COPY_DST));
    const poison=new Uint32Array(rows).fill(0xffffffff);
    const read=alloc(rows*8,U.COPY_DST|U.MAP_READ);
    const separate=(pipe,w,n)=>w.map((buf,i)=>bind(pipe,[buf,p,x,outputs[i]],n));
    const variants=[{name:"original",ops:separate(kernels.ggml8,weights,
      tuning.ggml8?.selected?Math.ceil(rows/4):rows)}];
    for(const half of [false,true]){
      if(half&&!device.features.has("shader-f16"))continue;
      for(const pair of [false,true]){
        const name=(half?"fp16":"packed")+(pair?"Pair":"");
        device.pushErrorScope("validation");
        try{
          const code=projection(half,pair),pipeline=await compile(name,code);
          const n=Math.ceil(rows/4);
          const ops=pair?[bind(pipeline,[packed[0],p,x,outputs[0],packed[1],outputs[1]],n)]:
            separate(pipeline,packed,n);
          variants.push({name,half,pair,code,pipeline,ops});
        }catch(e){stats.tests.push({name,reason:e.message});}
        finally{await device.popErrorScope();}
      }
    }
    function submit(v,loops,copy){
      const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
      for(let i=0;i<loops;i++)for(const op of v.ops)op(pass);
      pass.end();
      if(copy)outputs.forEach((b,i)=>enc.copyBufferToBuffer(b,0,read,i*b.size,b.size));
      device.queue.submit([enc.finish()]);
    }
    let reference;
    for(const v of variants){
      signal.throwIfAborted();
      for(const out of outputs)device.queue.writeBuffer(out,0,poison);
      submit(v,1,true);
      await read.mapAsync(GPUMapMode.READ);
      const bits=new Uint32Array(read.getMappedRange()).slice();
      read.unmap();
      reference??=bits;
      v.sample={name:v.name,parity:bits.every((value,i)=>value===reference[i]&&value!==0xffffffff)};
      stats.tests.push(v.sample);
      v.times=[];
    }
    const valid=variants.filter(v=>v.sample.parity);
    const loops=Math.min(96,Math.max(8,Math.floor((320<<20)/weights[0].size)));
    for(let round=0;round<3;round++){
      for(const v of round%2?[...valid].reverse():valid){
        signal.throwIfAborted();
        const t=performance.now();
        submit(v,loops,false);
        await device.queue.onSubmittedWorkDone();
        v.times.push((performance.now()-t)/loops);
      }
    }
    for(const v of valid)v.sample.ms=v.times.sort((a,b)=>a-b)[1];
    const baseline=variants[0].sample.ms;
    const single=valid.filter(v=>v.pipeline&&!v.pair).sort((a,b)=>a.sample.ms-b.sample.ms)[0];
    if(single){
      const pair=pairs.size&&valid.find(v=>v.pair&&v.half===single.half&&v.sample.ms<0.95*Math.min(single.sample.ms,baseline));
      const all=single.sample.ms<0.95*baseline;
      if(!all&&!pair)return null;
      // Batched prefill reads the same layout. Keep the two projections separate there.
      const source=prefillShaders({ggml8Packed:single.code},batch,width).batch_ggml8Packed;
      const batchPipe=await compile("batch_ggml8Packed",source);
      winner={single:single.pipeline,batch:batchPipe,pair:pair?.pipeline,eligible:all?new Set(matrices):pairs};
      Object.assign(stats,{selected:true,mode:single.name,fused:!!pair});
    }
  }catch(e){
    signal.throwIfAborted();
    stats.reason=e.message;
  }finally{
    for(const b of owned)b.destroy();
    const validation=await device.popErrorScope(),oom=await device.popErrorScope();
    if(validation||oom){stats.reason=(validation||oom).message;stats.selected=false;winner=null;}
    stats.calibrationMs=performance.now()-start;
  }
  if(!winner)return null;
  kernels.ggml8Packed=winner.single;
  kernels.batch_ggml8Packed=winner.batch;
  if(winner.pair)kernels.ggml8Pair=winner.pair;
  return {eligible:winner.eligible,pair:!!winner.pair};
}
