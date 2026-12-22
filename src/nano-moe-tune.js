import {kernel} from "./nano-mixed-kernels.js";

// Four independent rows per workgroup. Each lane maintains the original
// partials l, l+32, l+64 and l+96. Fold them in exactly the sum128 tree.
const fold=`
  scratch[l]=(v.x+v.z)+(v.y+v.w);
  workgroupBarrier();
  for(var d=16u;d>0u;d>>=1u){
    if(lane<d){scratch[l]+=scratch[l+d];}
    workgroupBarrier();
  }`;

const q8=()=>kernel("W:u P:u X:f Y:w",`
  let lane=l%32u;let row=h*4u+l/32u;
  var v=vec4f(0.);
  if(row<P[1]){
    for(var k=0u;k<P[2];k+=128u){
      let b=(row*P[2]+k)/32u*34u;
      let s=vec4f(halfAt(b),halfAt(b+34u),halfAt(b+68u),halfAt(b+102u));
      let a=b+2u+lane;
      let q=vec4f(signedAt(a),signedAt(a+34u),signedAt(a+68u),signedAt(a+102u));
      let j=k+lane;
      v+=q*s*vec4f(X[j],X[j+32u],X[j+64u],X[j+96u]);
    }
  }
  ${fold}
  if(lane==0u&&row<P[1]){Y[P[0]+row]=scratch[l];}`,`
  fn halfAt(b:u32)->f32{return unpack2x16float(W[b/4u])[(b/2u)%2u];}
  fn signedAt(b:u32)->f32{return f32(i32(((W[b/4u]>>((b%4u)*8u))&255u)^128u)-128);}`);

function q4(cols,rows,down){
  return kernel("W:u X:f Id:u Y:w",`
    let lane=l%32u;let row=h*4u+l/32u;
    let slot=row/${rows}u;
    let base=(Id[slot]*${rows}u+row%${rows}u)*${cols/256*36}u;
    var v=vec4f(0.);
    for(var block=0u;block<${cols/256}u;block++){
      let b=base+block*36u;
      let d=unpack2x16float(W[b]);
      let s=bytes(W[b+1u]);let m=bytes(W[b+2u]);let sm=bytes(W[b+3u]);
      let j=${down?"slot*"+cols+"u+":""}block*256u+lane;
      let p=b+4u+lane/4u;let shift=(lane%4u)*8u;
      let q0=unpackPair(p,shift);
      let q1=unpackPair(p+16u,shift);
      let w0=d.x*vec4f(s&vec4u(63))*q0-d.y*vec4f(m&vec4u(63));
      let scale=(sm&vec4u(15))|((s>>vec4u(6))<<vec4u(4));
      let bias=(sm>>vec4u(4))|((m>>vec4u(6))<<vec4u(4));
      let w1=d.x*vec4f(scale)*q1-d.y*vec4f(bias);
      v+=w0*vec4f(X[j],X[j+32u],X[j+64u],X[j+96u]);
      v+=w1*vec4f(X[j+128u],X[j+160u],X[j+192u],X[j+224u]);
    }
    ${fold}
    if(lane==0u){Y[row]=scratch[l];}`,`
    fn bytes(w:u32)->vec4u{return (vec4u(w)>>vec4u(0,8,16,24))&vec4u(255);}
    fn unpackPair(p:u32,shift:u32)->vec4f{
      let a=W[p]>>shift;let b=W[p+8u]>>shift;
      return vec4f(vec4u(a,a>>4u,b,b>>4u)&vec4u(15));
    }`);
}

// Rank in parallel. Each resident ID has a unique rank, even with ties.
function route(active){
  return kernel("R:f Map:u Id:uw Prob:w",`
    let n=arrayLength(&Map);
    for(var j=l;j<n;j+=128u){
      let id=Map[j];let x=R[id];var rank=0u;
      for(var a=0u;a<n;a++){
        let other=Map[a];let y=R[other];
        rank+=select(0u,1u,y>x||(y==x&&other<id));
      }
      if(rank<${active}u){selected[rank]=j;}
    }
    workgroupBarrier();
    if(l==0u){
      let peak=R[Map[selected[0]]];var z=0.;
      for(var r=0u;r<${active}u;r++){
        let idx=selected[r];Id[r]=idx;
        let v=exp(R[Map[idx]]-peak);Prob[r]=v;z+=v;
      }
      for(var r=0u;r<${active}u;r++){Prob[r]/=z;}
    }`,`var<workgroup> selected:array<u32,${active}>;`);
}

export async function tuneMoE(device,moe,tensors,kernels,signal){
  const {width,ff,active,total,formats}=moe;
  const samples={};
  if(device.limits.maxComputeWorkgroupStorageSize<512+active*4)return samples;
  const choices=[];
  const matrices=[...tensors.values()].filter(t=>t.codec===8&&!t.expert);
  if(kernels.ggml8&&matrices.every(t=>t.dims[0]%128===0)){
    const cols=matrices.reduce((a,t)=>t.dims[0]===width?width:a,matrices[0].dims[0]);
    choices.push(["ggml8",q8(),cols,Math.min(width,4096),1]);
  }
  for(const [j,key] of ["expertGate","expertUp","expertDown"].entries()){
    const down=j===2,cols=down?ff:width,rows=down?width:ff;
    if(formats[j]===12&&cols%256===0&&rows%4===0)
      choices.push([key,q4(cols,rows,down),cols,rows,active]);
  }
  choices.push(["route",route(active),total,1,1]);
  for(const [key,code,cols,rows,mult] of choices){
    signal.throwIfAborted();
    const owned=[],original=kernels[key];
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    try{
      const module=device.createShaderModule({label:"candidate-"+key,code});
      const candidate=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
      const routing=key==="route",dense=key==="ggml8";
      const size=routing?0:cols*rows*mult*(dense?34/32:144/256);
      if(size>Math.min(device.limits.maxStorageBufferBindingSize,32<<20))continue;
      const U=GPUBufferUsage;
      function alloc(n,usage=U.STORAGE|U.COPY_DST){
        const b=device.createBuffer({size:n,usage});owned.push(b);return b;
      }
      function input(array){
        const buf=alloc(array.byteLength);device.queue.writeBuffer(buf,0,array);return buf;
      }
      const values=n=>Float32Array.from({length:n},(_,i)=>(i%53-26)/32);
      const n=rows*mult,outputSize=routing?active*8:n*4;
      const read=alloc(outputSize*2,U.COPY_DST|U.MAP_READ);
      const out=()=>alloc(routing?active*4:outputSize,U.STORAGE|U.COPY_SRC|U.COPY_DST);
      const outputs=routing?[out(),out()]:[out()];
      const ids=n=>Uint32Array.from({length:n},(_,i)=>n-1-i);
      let args;
      if(routing){
        args=[input(values(total)),input(ids(Math.min(total,Math.max(32,active)))),...outputs];
      }else{
        const raw=new Uint16Array(size/2);
        // Finite half scales and nonconstant codes, including signed Q8.
        for(let i=0;i<raw.length;i++)raw[i]=(i*719+33)&65535;
        for(let i=0;i<raw.length;i+=dense?17:72){
          raw[i]=0x2813+(i%97);
          if(!dense)raw[i+1]=0x2437+(i%61);
        }
        const weights=input(raw),x=input(values(cols*(key==="expertDown"?active:1)));
        args=dense?[weights,input(Uint32Array.of(0,n,cols,n)),x,...outputs]:
          [weights,x,input(ids(active)),...outputs];
      }
      const tests=[kernels[key],candidate].map((pipeline,i)=>({pipeline,
        grid:i&&!routing?Math.ceil(n/4):n,
        group:device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
          entries:args.map((buffer,binding)=>({binding,resource:{buffer}}))})}));
      const submit=(which,loops,copy)=>{
        const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
        const t=tests[which];pass.setPipeline(t.pipeline);pass.setBindGroup(0,t.group);
        for(let j=0;j<loops;j++)pass.dispatchWorkgroups(Math.min(32768,t.grid),Math.ceil(t.grid/32768));
        pass.end();
        if(copy)outputs.forEach((v,i)=>enc.copyBufferToBuffer(v,0,read,which*outputSize+i*v.size,v.size));
        device.queue.submit([enc.finish()]);
      };
      submit(0,1,true);
      // Poison reused outputs so an unwritten lane cannot pass the comparison.
      for(const dst of outputs)device.queue.writeBuffer(dst,0,new Uint32Array(dst.size/4).fill(0xffffffff));
      submit(1,1,true);
      await read.mapAsync(GPUMapMode.READ);
      const bits=new Uint32Array(read.getMappedRange());
      const parity=bits.subarray(0,bits.length/2).every((x,i)=>x===bits[i+bits.length/2]);
      read.unmap();
      const sample=samples[key]={parity,selected:false};
      if(!parity)continue;
      // Amortize browser IPC and clock quantization over several dispatches.
      const times=[[],[]],loops=routing?128:Math.min(96,Math.max(4,Math.floor((384<<20)/size)));
      for(let j=0;j<6;j++){
        const which=[0,1,1,0,0,1][j],start=performance.now();
        submit(which,loops,false);
        await device.queue.onSubmittedWorkDone();
        times[which].push((performance.now()-start)/loops);
      }
      [sample.baseMs,sample.candidateMs]=times.map(a=>a.sort((x,y)=>x-y)[1]);
      if(sample.candidateMs<0.95*sample.baseMs){
        kernels[key]=candidate;
        sample.selected=true;
      }
    }catch(error){
      signal.throwIfAborted();
      samples[key]={selected:false,reason:String(error.message)};
    }finally{
      for(const b of owned)b.destroy();
      const validation=await device.popErrorScope(),oom=await device.popErrorScope();
      if(validation||oom){
        kernels[key]=original;
        samples[key]={selected:false,reason:(validation||oom).message};
      }
    }
  }
  return samples;
}
