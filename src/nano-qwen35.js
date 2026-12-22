import {samplingShaders} from "./nano-sampling.js";
import {rankExperts,isMoE,expertPlan,sizePool,ExpertCache,VerificationPrefetch} from "./nano-moe.js";
import {moeKernels} from "./nano-moe-kernels.js";
import {planHybrid} from "./nano-model-layout.js";
import {prefillShaders,prefillRows} from "./nano-qwen35-prefill.js";
import {packIntoQ4,preservedRows,alignQ4,alignK,alignedRows} from "./nano-preserved.js";
import {q4Rows,depthKernels,guarded} from "./nano-depth.js";
import {vqRow,q3Row,vqEmbedding,rotate32} from "./nano-vq-kernels.js";
import {openMixed} from "./nano-mixed-reader.js";
import {NanoTokenizer} from "./nano-tokenizer.js";
import {kernel,codecNames,matvec,gather,row128,dense,lowRank,combine} from "./nano-mixed-kernels.js";
import {hybridKernels} from "./nano-qwen35-kernels.js";
import {a4Rows,hybridBlocks} from "./nano-qwen35-blocks.js";
import {NanoV3ModelFile} from "./nano-v3-reader.js";
import {repeatedParagraph} from "./nano-paragraph-guard.js";

function config(meta,context,plan,moe){
  const read=k=>meta[meta["general.architecture"]+"."+k];
  const c={width:read("embedding_length"),ff:plan?Math.max(...plan.widths):read("feed_forward_length"),layers:read("block_count"),
    dk:read("attention.key_length"),kv:read("attention.head_count_kv"),heads:read("attention.head_count"),
    eps:read("attention.layer_norm_rms_epsilon"),rotary:read("rope.dimension_count"),theta:read("rope.freq_base"),
    groups:read("ssm.group_count"),values:read("ssm.time_step_rank"),dim:read("ssm.state_size"),conv:read("ssm.conv_kernel"),
    context:context??Math.min(4096,read("context_length"))};
  if(plan?.decoder){
    const {dk,kv,theta,rotary}=plan.decoder;
    Object.assign(c,{dk,kv,theta,rotary});
  }
  if(moe?.plain||plan?.decoder){
    // No recurrent layers. Only the attention kernels use this configuration.
    Object.assign(c,{groups:1,values:1,dim:128,conv:1,rotary:c.rotary??c.dk});
  }
  if(Object.values(c).some(x=>!Number.isFinite(x)||x<=0)||c.dim!==128||c.heads%c.kv||
     c.values%c.groups||c.rotary%2||c.rotary>c.dk||!Number.isInteger(c.context)||c.context>read("context_length"))
    throw Error("Unsupported decoder dimensions or context");
  return {...c,plan,moe,plain:!!(moe?.plain||plan?.decoder),decoder:plan?.decoder};
}

// Two long adjacent spans or three short ones, at least 12 tokens total.
// Repetition only requests exact replay. Never ban a token or force EOS.
export function repeatedTail(ids){
  for(let period=1;period<=Math.min(32,Math.floor(ids.length/2));period++){
    const length=Math.max(12,(period>=12?2:3)*period);
    if(ids.length<length)continue;
    let j=ids.length-1;
    for(;j>=ids.length-length+period;j--)if(ids[j]!==ids[j-period])break;
    if(j<ids.length-length+period)return period;
  }
  return 0;
}

export async function loadDecoder(source,options={},signal,progress=()=>{}){
  const routed=source instanceof NanoV3ModelFile&&source.directGGUF&&isMoE(source.metadata);
  const model=source instanceof NanoV3ModelFile?hybridBlocks(source,signal,routed):await openMixed(source,signal);
  const moe=routed?expertPlan(model):null;
  if(moe){
    const verify=options.moe?.verify;
    if(verify!=null&&!["always","onRepeat","window","selective","ledWindow"].includes(verify))throw Error("Invalid MoE verification mode");
    if((verify==="onRepeat"||verify==="ledWindow")&&!options.moe.asyncRefine)throw Error(verify+" requires asyncRefine");
    // All-token verification can directly run the exact path once.
    if(verify==="selective"&&options.moe.margin!==undefined&&
       (!Number.isFinite(options.moe.margin)||options.moe.margin<0))throw Error("Invalid verification margin");
    if(verify==="always"||verify==="window"||verify==="selective")options={...options,moe:{...options.moe,routing:"exact",
      predictor:undefined,asyncRefine:false,residualCorrection:false}};
    const routing=options.moe?.routing??"prefix";
    if(!["prefix","dynamic","exact","rollback"].includes(routing))throw Error("Unsupported MoE routing policy");
    if(options.moe?.predictor!=null&&!["dqn","dqn-pretrained","dqn-teacher","geometry"].includes(options.moe.predictor))
      throw Error("Unsupported MoE predictor");
    if(["dqn-teacher","dqn-pretrained"].includes(options.moe?.predictor)&&routing==="exact")
      throw Error("Pretrained policy requires asynchronous burst routing");
    if(options.moe?.predictor==="geometry"&&routing==="exact")throw Error("Geometry needs burst routing");
    if(routing==="rollback"&&(options.moe?.predictor!=null||options.moe?.residualCorrection))
      throw Error("Rollback owns expert slots and cannot use a predictor or residual correction");
    if(options.moe?.asyncRefine&&(routing!=="prefix"||options.moe.predictor!=="geometry"||options.moe.residualCorrection))
      throw Error("Async refinement requires prefix routing and geometry without blocking correction");
    if(options.depthGate)throw Error("MoE does not support depth gates");
    const hasSSM=[...model.tensors.keys()].some(n=>n.endsWith(".ssm_a"));
    moe.plain=!hasSSM;
    const attn=[...model.tensors.values()].filter(t=>t.name.endsWith(".attn_q.weight"));
    if(!attn.length||attn.some(t=>!model.tensors.has(t.name.replace("attn_q.","attn_q_norm."))||
      !model.tensors.has(t.name.replace("attn_q.","attn_k_norm.")))||
      [...model.tensors.keys()].some(n=>/attn_.*\.bias$|attn_qkv\.bias$/.test(n)))
      throw Error("Unsupported MoE attention: expected bias-free GQA with Q/K RMSNorm");
    for(const bank of moe.banks)for(const t of bank.weights)t.expert=true;
    options={...options,batchedPrefill:true,reusePrompt:false,hybridFusion:false,expandK:false};
  }
  const c=config(model.meta,options.context,model.format==="NANO_GGML_PRESERVED"?planHybrid(model,moe):null,moe);
  // Only device failures are eligible for CPU retry. A broken model,
  // cancelled load or unavailable URL must retain its original error.
  const gpuFailure=error=>Object.assign(new Error(error?.message??String(error)),{gpuInit:true});
  let adapter;
  try{adapter=await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});}
  catch(error){throw gpuFailure(error);}
  if(!adapter)throw gpuFailure("WebGPU unavailable");
  if(options.backend==="auto" && adapter.info?.isFallbackAdapter)
    throw gpuFailure("Only a software WebGPU adapter is available");
  const limit=Math.min(adapter.limits.maxStorageBufferBindingSize,adapter.limits.maxBufferSize,256<<20);
  if(adapter.limits.maxComputeInvocationsPerWorkgroup<128||adapter.limits.maxComputeWorkgroupSizeX<128||
     adapter.limits.maxStorageBuffersPerShaderStage<8||limit<8*c.context*c.kv*c.dk)
    throw gpuFailure("Insufficient WebGPU limits for requested context");
  if(options.profileStages&&!adapter.features.has("timestamp-query"))throw Error("GPU timestamps unavailable");
  const features=options.profileStages?["timestamp-query"]:[];
  const request=async requiredFeatures=>{
    try{return await adapter.requestDevice({requiredFeatures,requiredLimits:{maxStorageBufferBindingSize:limit,maxBufferSize:limit}});}
    catch(error){throw gpuFailure(error);}
  };
  const device=moe&&options.autotune!==false&&adapter.features.has("shader-f16")
    ?await request([...features,"shader-f16"]).catch(()=>request(features)):await request(features);
  try{
    device.pushErrorScope("out-of-memory");device.pushErrorScope("validation");
    const graph=await build(model,device,c,limit,options,signal,progress);
    const error=await device.popErrorScope(),oom=await device.popErrorScope();
    if(error||oom)throw gpuFailure(error||oom);
    return graph;
  }catch(e){
    device.destroy();
    if(e?.name==="GPUPipelineError"||e?.name==="OperationError"||/instance dropped|device lost|out of memory/i.test(e?.message))
      throw gpuFailure(e);
    throw e;
  }
}

async function build(model,device,c,limit,options,signal,progress){
  const {width,ff,layers,heads,dk,kv,dim,groups,values,context}=c;
  const {meta,tensors}=model;
  const {moe}=c;
  const tokenizer=new NanoTokenizer(c.decoder||moe&&meta["tokenizer.ggml.pre"]!=="qwen35"?meta:{...meta,"tokenizer.ggml.pre":"qwen2"});
  const queue=device.queue, usage=GPUBufferUsage;
  const depth=options.depthGate;
  const exact=model.format==="NANO_GGML_PRESERVED";
  const native=exact||model.format==="NANO_A4B128";
  // Fewer dispatches were slower on the test adapter. Keep fusion opt-in.
  const fast=native&&!depth&&options.hybridFusion===true;
  const selective=moe&&options.moe?.verify==="selective";
  const anticipate=selective&&options.moe.prefetch===true;
  const ledWindow=moe&&options.moe?.verify==="ledWindow";
  const sliding=selective||(moe&&options.moe?.verify==="window");
  const rollback=moe&&options.moe?.routing==="rollback";
  const refine=moe&&options.moe?.asyncRefine===true;
  const correction=moe&&options.moe?.residualCorrection===true&&options.moe?.routing!=="exact";
  const overlap=exact&&!depth&&!sliding&&!rollback&&!correction&&options.overlap!==false;
  const codes={...hybridKernels(c,fast,exact&&!depth),dense};
  if(c.plain)for(const key of ["convolution","l2","recurrent","gated"])delete codes[key];
  if(moe)Object.assign(codes,moeKernels(moe));
  if(overlap)codes.chain=kernel("S:uw","if(l==0u){let n=S[1];S[0]+=n;S[2]=S[2u+n];S[1]=0u;}");
  const tied=c.plan?.tied??((native||model.format==="Q4_0")&&!tensors.has("output.weight"));
  if(depth){
    if(!tied||layers!==24||width!==1024||ff!==3712||depth.stride!==5||
       depth.weight?.length!==width||depth.mix!==0.35||depth.parent!==options.modelSha256||
       !depth.parent||![...depth.weight,depth.threshold,depth.bias].every(Number.isFinite))
      throw Error("Incompatible depth gate or missing model checksum");
    Object.assign(codes,depthKernels(heads));
  }else delete codes.shadowRope;
  // Keep raw K blocks on memory-constrained devices when requested.
  const aligned=t=>t.codec===2||t.codec===3||
    (options.expandK!==false&&(t.codec===13||t.codec===14));
  if(exact){
    for(const t of tensors.values())if(t.codec&&!t.expert){
      const buildRows=aligned(t)?alignedRows:preservedRows;
      codes["ggml"+t.codec]??=buildRows(t.codec);
      if(t.name==="token_embd.weight")codes.q4Embed=buildRows(t.codec,true);
    }
    if(!codes.q4Embed)throw Error("Missing quantized embedding");
  }else if(native){
    codes.q4Rows=a4Rows();codes.q4Embed=a4Rows(true);
  }else if(tied){
    codes.q4Rows=q4Rows();codes.q4Embed=q4Rows(true);
  }else if(model.book){
    Object.assign(codes,{vqEmbedding,rotate32});
    for(const t of tensors.values())if(t.groups){
      const stripes=t.dims[0]/1024;
      if(!Number.isInteger(stripes)||stripes<1||stripes>64)throw Error("Unsupported VQ row size");
      const bits=t.vqBits??8;
      if(bits===6)codes["q3Row"+stripes]??=q3Row(stripes);
      else codes["vqRow"+bits+"_"+stripes]??=vqRow(stripes,bits);
    }
  }
  else if(model.groupSize===128){
    codes.row128=row128();
    codes.embed128=row128(true);
  }
  else {
    Object.assign(codes,{lowRank,combine:combine(false),combineLora:combine(true),gather:gather()});
    for(const [id,key] of codecNames.entries())codes[key]=matvec(id);
  }
  if(depth){
    for(const key of ["norm","convolution","l2","recurrent","gated","shadowRope","attention","add","silu",...(exact?Object.keys(codes).filter(k=>k.startsWith("ggml")):["q4Rows"]),"depthMix"])
      codes["guard_"+key]=guarded(codes[key]);
  }
  const batchSize=exact&&!depth&&!fast&&options.batchedPrefill!==false
    ?Math.min(32,Math.floor(limit/(4*Math.max(context*heads,ff,width,(2*groups+values)*dim,heads*dk*2)))):1;
  const tiled=new Set();
  if(batchSize>1){
    Object.assign(codes,prefillShaders(codes,batchSize,width));
    if(batchSize%32===0)for(const t of tensors.values()){
      const key="ggml"+t.codec;
      if(aligned(t)&&!tiled.has(key)&&t.dims[1]<=262140){
        codes["batch_"+key]=prefillRows(t.codec);
        tiled.add(key);
      }
    }
  }
  // Specialize only decode after constructing the unchanged prefill graph.
  const denseDecode=exact&&!depth&&!moe&&!fast;
  if(denseDecode)codes.attention=hybridKernels(c,false,true,true).attention;
  const geometry=moe&&options.moe?.predictor==="geometry"?await import("./nano-moe-geometry.js"):null;
  if(geometry)Object.assign(codes,geometry.geometryShaders(moe));
  if(rollback||anticipate){
    // Global top-k, ties by ascending ID. High bit means absent from VRAM.
    codes.checkRoute=kernel("R:f Map:u Out:uw"+(anticipate?" S:u":""),`
      var top:array<u32,${moe.active}>;
      for(var id=0u;id<${moe.total}u;id++){
        if((bitcast<u32>(R[id])&0x7f800000u)==0x7f800000u){Out[${anticipate?"S[1]*"+moe.active+"u":"0u"}]=0xffffffffu;return;}
        var j=min(id,${moe.active}u);
        while(j>0u){
          if(R[top[j-1u]]>=R[id]){break;}
          if(j<${moe.active}u){top[j]=top[j-1u];}
          j--;
        }
        if(j<${moe.active}u){top[j]=id;}
      }
      for(var j=0u;j<${moe.active}u;j++){
        var flag=0x80000000u;
        for(var s=0u;s<arrayLength(&Map);s++){
          if(Map[s]==top[j]){flag=0u;break;}
        }
        Out[${anticipate?"S[1]*"+moe.active+"u+":" "}j]=flag|top[j];
      }`,"",1);
  }
  if(refine){
    // Re-evaluate the historical input using the updated pool. The shared FFN
    // cancels out. Store just the difference of normalized routed mixtures.
    codes.mixDelta=kernel("D:f P:f M:f Delta:w",`
      var y=0.;
      for(var j=0u;j<${moe.active}u;j++){y+=P[j]*D[j*${width}u+i];}
      Delta[i]=y-M[i];`);
    // Limit correction to similar inputs in this burst. A single workgroup
    // computes cosine similarity and measures actual changes after rounding.
    codes.refineMix=kernel("X:w H:f A:f Delta:f S:u Energy:w",`
      var dotHA=0.;var hh=0.;var aa=0.;
      for(var j=l;j<${width}u;j+=128u){
        dotHA+=H[j]*A[j];hh+=H[j]*H[j];aa+=A[j]*A[j];
      }
      let dotSum=sum128(dotHA,l);
      let normH=sum128(hh,l);
      let normA=sum128(aa,l);
      let similarity=clamp(dotSum*inverseSqrt(max(normH*normA,1e-20)),0.,1.);
      let gain=0.25*similarity*exp2(-0.5*f32(S[1]));
      var e=0.;
      for(var j=l;j<${width}u;j+=128u){
        let before=X[j];let after=before+gain*Delta[j];
        X[j]=after;e+=(after-before)*(after-before);
      }
      let total=sum128(e,l);
      if(l==0u){Energy[0]+=total;}`);
  }
  if(correction||refine){
    const {active,total}=moe;
    for(const batch of [false,true]){
      codes[batch?"saveBatchMix":"saveMix"]=kernel("H:f R:f D:f P:f A:w L:w M:w"+(batch?" S:u":""),`
        let t=${batch?"S[1]-1u":"0u"};
        if(i<${total}u){L[i]=R[t*${total}u+i];}
        if(i<${width}u){
          A[i]=H[t*${width}u+i];
          var y=0.;
          for(var j=0u;j<${active}u;j++){
            let k=t*${active}u+j;
            y+=P[k]*D[k*${width}u+i];
          }
          M[i]=y;
        }`);
    }
    // Shared FFN is already in x. Replace only the normalized routed mixture.
    for(const [key,gain] of [["fixMix",1],["lateMix",0.5]]){
      codes[key]=kernel("X:w D:f P:f M:f",`
        var y=0.;
        for(var j=0u;j<${active}u;j++){y+=P[j]*D[j*${width}u+i];}
        X[i]+=${gain.toFixed(1)}*(y-M[i]);`);
    }
  }
  if(selective){
    // reduce() partitions the vocabulary into 128 interleaved workgroups.
    // Revisit only the winning group, combining with the other 127 maxima.
    codes.margin=kernel("X:f Y:f S:u Gap:w",`
      let row=S[1]-1u;
      let winner=S[3u+row];
      let groupId=(winner/128u)%128u;
      var runner=select(Y[l],-3.4e38,l==groupId);
      for(var j=groupId*128u+l;j<arrayLength(&X);j+=16384u){
        if(j!=winner){runner=max(runner,X[j]);}
      }
      scratch[l]=runner;workgroupBarrier();
      for(var d=64u;d>0u;d>>=1u){
        if(l<d){scratch[l]=max(scratch[l],scratch[l+d]);}
        workgroupBarrier();
      }
      if(l==0u){Gap[row]=X[winner]-scratch[0];}`);
  }
  if(sliding){
    codes.resetRow=kernel("S:uw","if(l==0u){S[1]=0u;}");
    codes.selectRow=kernel("X:f Y:w S:u",`if(i<${width}u){Y[i]=X[S[1]*${width}u+i];}`);
  }
  if(!moe)Object.assign(codes,samplingShaders());
  const kernels={};
  await Promise.all(Object.entries(codes).map(async ([label,code])=>{
    const module=device.createShaderModule({label,code});
    const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==="error");
    if(errors.length)throw Error(label+": "+errors.map(e=>e.lineNum+" "+e.message).join("; "));
    kernels[label]=await device.createComputePipelineAsync({label,layout:"auto",compute:{module,entryPoint:"main"}});
  }));
  const tuning=moe&&options.autotune!==false
    ?await (await import("./nano-moe-tune.js")).tuneMoE(device,moe,tensors,kernels,signal):null;
  const q8Tool=tuning?await import("./nano-q8-tune.js"):null;
  const q8=q8Tool?await q8Tool.tuneQ8(device,kernels,tuning,tensors,batchSize,width,signal):null;
  let bytes=0;
  const states=[],body=[],last=[],partialBuffers=new Map();
  function buffer(size,data,extra=0,packQ4=false){
    if(!Number.isSafeInteger(size)||size<=0||size>limit||size%4)throw Error("Unsupported GPU allocation: "+size);
    bytes+=size;
    const b=device.createBuffer({size,usage:usage.STORAGE|usage.COPY_DST|extra,mappedAtCreation:!!data});
    if(data){
      const mapped=b.getMappedRange();
      if(packQ4)packIntoQ4(data,new Uint32Array(mapped));
      else new Uint8Array(mapped).set(new Uint8Array(data.buffer,data.byteOffset,size));
      b.unmap();
    }
    return b;
  }
  const upload=data=>buffer(data.byteLength,data);
  const vec=n=>buffer(n*4);
  function memory(n){const b=vec(n);states.push(b);return b;}
  // KV is append-only. Recurrent and convolution buffers are overwritten
  // on every step, so keep one checkpoint at a complete prompt batch.
  const snapshots=[];
  let prefix=[];
  const undo=[],windowState=[];
  function recurrentMemory(n,layer){
    const reuse=options.reusePrompt&&!depth&&batchSize>1;
    if(!reuse&&!rollback&&!sliding&&!ledWindow)return memory(n);
    const live=buffer(n*4,null,usage.COPY_SRC);
    states.push(live);
    if(reuse)snapshots.push([live,buffer(n*4,null,usage.COPY_SRC)]);
    if(sliding||ledWindow)windowState.push([live,buffer(n*4,null,usage.COPY_SRC)]);
    if(rollback)undo.push({layer,live});
    return live;
  }
  let capture=false;
  const sharedRows=[];
  const batchBody=[],batchLast=[],activations=new Map();
  function dispatch(list,key,buffers,n){
    if(list===body&&batchSize>1){
      const serial=key==="convolution"||key==="recurrent";
      const args=buffers.map(b=>activations.get(b)??b);
      if(serial)args.push(state);
      dispatch(batchBody,"batch_"+key,args,n);
      batchBody.at(-1).serial=serial;
      batchBody.at(-1).tile=tiled.has(key);
    }
    if(tuning?.[key]?.selected&&key!=="route")n=Math.ceil(n/4);
    const pipeline=kernels[key];
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries:buffers.map((b,binding)=>({binding,resource:{buffer:b}}))});
    list.push({key,pipeline,group,n,buffers:capture?buffers:null});
  }
  const state=buffer(4*35,null,usage.COPY_SRC|usage.UNIFORM);
  const predictive=moe&&options.moe?.predictor!=null&&options.moe?.routing!=="exact";
  const routerBytes=predictive?moe.total*4*moe.banks.length:0;
  const telemetry=geometry?2*routerBytes:routerBytes;
  const hintBytes=anticipate?12*moe.active*4:0;
  const hintData=anticipate?new Uint32Array(12*moe.active*moe.banks.length):null;
  const stageBytes=(hintData?.byteLength??0)+(selective?96:sliding?48:32)+telemetry+(refine?4:0);
  const makeStage=()=>device.createBuffer({size:stageBytes,usage:usage.MAP_READ|usage.COPY_DST});
  const stage=makeStage(),stagesOut=overlap?[stage,makeStage()]:[stage];
  const T=vec(64);
  const tensor=name=>{
    const t=tensors.get(name);
    if(!t)throw Error("Missing model tensor "+name);
    return t;
  };
  function uploadRows(t,data){
    if(q8?.eligible.has(t)){
      const start=performance.now(),packed=q8Tool.packQ8(data),stats=tuning.q8Layout;
      stats.packMs=(stats.packMs??0)+performance.now()-start;
      stats.packedBytes=(stats.packedBytes??0)+packed.byteLength;
      return upload(packed);
    }
    if(model.gguf&&t.codec===2)return buffer(data.byteLength,data,0,true);
    const pack=t.codec>=13?alignK:alignQ4;
    return upload(aligned(t)?pack(data,t.codec):data);
  }
  const stream=model.gguf&&!depth&&[...tensors.values()].every(t=>t.expert||t.codec||t.kind===0)&&model.gguf.manifest.tensors.every(t=>(model.gguf.payloadOffset+t.payload_offset)%4===0)
    ?await (await import("./nano-gguf-stream.js")).streamWeights(model.gguf,tensors,limit,signal,progress,upload,uploadRows,queue)
    :null;
  const raw=async(name,size)=>{
    const t=tensor(name);
    if(t.dims.reduce((x,y)=>x*y)!==size)throw Error("Invalid shape "+name);
    return stream?.weights.get(t)??upload(await model.literal(t));
  };
  const checkpointVector=()=>rollback?buffer(width*4,null,usage.COPY_SRC):vec(width);
  const x=checkpointVector(),norm=checkpointVector(),projected=vec(width);
  const ffn=new Map((c.plan?.widths??[ff]).map(n=>[n,[vec(n),vec(n)]]));
  const vocab=tensor("token_embd.weight").dims[1];
  const logits=vec(vocab),maxima=vec(128),ids=vec(128);
  const add=(key,buffers,n)=>dispatch(body,key,buffers,n);
  const book=model.book?upload(model.book):null;
  const book7=model.book7?upload(model.book7):null;
  const rotated=new Map();
  const codecs=new Set();
  let adapterCount=0;
  async function matrix(name,input,output,list=body){
    const t=tensor(name),[cols,rows]=t.dims;
    if(input&&(input.size!==cols*4||output.size!==rows*4))throw Error("Shape mismatch "+name);
    if(!input&&cols!==width)throw Error("Embedding width mismatch");
    if(!t.groups&&t.kind!==2){
      dispatch(list,"dense",[await raw(name,rows*cols),input,output],rows);return;
    }
    if(native||tied){
      const packed=q8?.eligible.has(t); const key=packed?"ggml8Packed":t.codec?"ggml"+t.codec:"q4Rows";
      const rowsPerGroup=packed?4:aligned(t)?8:native&&!exact?4:1;
      const grid=count=>Math.ceil(count/rowsPerGroup);
      codecs.add(t.codec?key:model.format);
      if(input&&name==="token_embd.weight"){
        for(const [w,p,count] of sharedRows)dispatch(list,key,[w,p,input,output],grid(count));
        return;
      }
      for await(const part of stream?.weights.get(t)??model.q4Rows(t,limit)){
        const {start,count}=part;
        const w=part.w??uploadRows(t,part.data);
        const p=upload(Uint32Array.of(start,count,cols,rows));
        if(!input)sharedRows.push([w,p,count]);
        dispatch(list,input?key:"q4Embed",[w,p,input??state,output??x],input?grid(count):Math.ceil(cols/128));
      }
      return;
    }
    if(book){
      const bits=t.vqBits??8;
      codecs.add(bits===6?"Q3-H32":"VQ2x"+bits);
      const d=await model.rotation(t);
      if(d){
        if(!input||cols%128)throw Error("Unsupported rotated VQ shape");
        if(!rotated.has(cols))rotated.set(cols,vec(cols));
        const transformed=rotated.get(cols);
        dispatch(list,"rotate32",[input,upload(d),transformed],cols/128);
        input=transformed;
      }
      for await(const chunk of model.chunks(t,Math.min(limit,128<<20))){
        const {group,stripes,rows:count,data}=chunk;
        const params=upload(Uint32Array.of(group/stripes,count,stripes));
        if(bits===6)dispatch(list,"q3Row"+stripes,[upload(data),params,input,output],count);
        else dispatch(list,input?"vqRow"+bits+"_"+stripes:"vqEmbedding",[upload(data),bits===7?book7:book,params,input??state,output??x],input?count:stripes);
      }
      return;
    }
    if(model.groupSize===128){
      for await(const {data,directory,group,stripes} of model.chunks(t,Math.min(limit,128<<20))){
        const count=directory.length/stripes;
        const index=new Uint32Array(3+directory.length);
        index.set([group/stripes,count,stripes]);index.set(directory,3);
        dispatch(list,input?"row128":"embed128",[upload(data),upload(index),input??state,output??x],input?count:stripes);
      }
      t.groups.forEach((n,id)=>{if(n)codecs.add(codecNames[id]);});
      return;
    }
    const lora=options.lora===false?null:await model.adapter(t);
    const extra=[];
    if(lora){
      const params=upload(Uint32Array.of(rows*lora.rank/2,lora.rank));
      extra.push(upload(lora.data),T,params);adapterCount++;
      dispatch(list,"lowRank",[extra[0],input,T,params],lora.rank);
    }
    const n=rows*cols/1024;
    if(input&&!partialBuffers.has(n))partialBuffers.set(n,vec(n));
    const partial=partialBuffers.get(n);
    for await(const {data,directory,group,stripes} of model.chunks(t,Math.min(limit,128<<20))){
      const weights=upload(data);
      if(!input){
        const index=new Uint32Array(2+directory.length);
        index.set([group,stripes]);index.set(directory,2);
        add("gather",[weights,upload(index),state,x],width/128);
        continue;
      }
      // Sort only the compact group descriptors. Weight payloads never move.
      const counts=new Uint32Array(codecNames.length);
      for(const entry of directory)counts[entry&15]++;
      const bucket=counts.map(v=>v);
      const arrays=Array.from(counts,count=>new Uint32Array(2+count*2));
      for(let j=directory.length-1;j>=0;j--){
        const e=directory[j],id=e&15,k=2*bucket[id]--;
        arrays[id][k]=group+j;arrays[id][k+1]=e>>>4;
      }
      for(const [id,count] of counts.entries())if(count){
        arrays[id].set([count,stripes]);codecs.add(codecNames[id]);
        dispatch(list,codecNames[id],[weights,upload(arrays[id]),input,partial],count);
      }
    }
    if(input)dispatch(list,lora?"combineLora":"combine",[partial,output,...extra],Math.ceil(rows/128));
  }
  const factors=c.decoder?.factors?await raw("rope_freqs.weight",c.rotary/2):null;
  const q=vec(heads*dk*(c.plain?1:2)),k=vec(kv*dk),v=vec(kv*dk),qRot=vec(heads*dk),att=vec(heads*dk);
  const scores=vec(context*heads);
  const channel=(2*groups+values)*dim;
  const mixed=vec(channel),convolved=vec(channel),z=vec(values*dim),a=vec(values),b=vec(values);
  const recurrent=vec(values*dim),gated=vec(values*dim);
  if(batchSize>1){
    for(const buf of [x,norm,projected,...[...ffn.values()].flat(),q,k,v,qRot,att,scores,mixed,convolved,z,a,b,recurrent,gated]){
      activations.set(buf,buffer(batchSize*buf.size));
    }
    dispatch(batchLast,"batch_last",[activations.get(x),x,state],Math.ceil(width/128));
    dispatch(batchLast,"batch_cursor",[state],1);
  }
  const stages=[];
  let cursor=0;
  function mark(name){
    if(options.profileStages)stages.push([name,body.slice(cursor)]);
    cursor=body.length;
  }
  const resetRow=[],selectRow=[];
  if(sliding){
    dispatch(resetRow,"resetRow",[state],1);
    dispatch(selectRow,"selectRow",[activations.get(x),x,state],Math.ceil(width/128));
  }
  const unrestricted=rollback||(moe&&options.moe?.routing==="exact");
  const router=moe&&(unrestricted?buffer(moe.total*4,null,usage.COPY_SRC):vec(moe.total)), sharedGate=moe&&vec(1);
  if(moe){
    if(batchSize<=1)throw Error("Insufficient WebGPU limits for routed prefill");
    activations.set(router,buffer(router.size*batchSize,null,usage.COPY_SRC));
    activations.set(sharedGate,vec(batchSize));
  }
  await matrix("token_embd.weight",null,x);
  let firstRepeat,firstMemory,routeState;
  for(let i=0;i<layers;i++){
    if(depth&&i===8){capture=true;firstRepeat=body.length;firstMemory=states.length;}
    signal?.throwIfAborted();
    const prefix=`blk.${i}.`;
    const weight=(key,n)=>raw(prefix+key+".weight",n);
    const mv=(key,out,inp=norm)=>matrix(prefix+key+".weight",inp,out);
    async function pair(left,y,right,z){
      if(q8?.pair&&stream&&y!==z){
        const ta=tensor(prefix+left+".weight"),tb=tensor(prefix+right+".weight");
        const wa=stream.weights.get(ta),wb=stream.weights.get(tb),rows=ta.dims[1];
        if(q8.eligible.has(ta)&&q8.eligible.has(tb)&&wa?.length===1&&wb?.length===1&&
          ta.dims[0]===width&&tb.dims[0]===width&&rows===tb.dims[1]&&y.size===rows*4&&z.size===rows*4){
          const p=upload(Uint32Array.of(0,rows,width,rows)),grid=Math.ceil(rows/4);
          // Keep the batched graph independent of the decode-only fusion.
          const fused=[];
          dispatch(fused,"ggml8Pair",[wa[0].w,p,norm,y,wb[0].w,z],grid);
          body.push(...fused);
          for(const [w,out] of [[wa[0].w,y],[wb[0].w,z]])
            dispatch(batchBody,"batch_ggml8Packed",[w,p,activations.get(norm),activations.get(out)],grid);
          codecs.add("ggml8Pair");
          return;
        }
      }
      await mv(left,y);await mv(right,z);
    }
    if(!fast||!i)add("norm",[x,await weight("attn_norm",width),norm],1);
    const layer=c.plan?.layers[i];
    if(layer?.recurrent??tensors.has(prefix+"ssm_a")){
      await mv("attn_qkv",mixed);await mv("attn_gate",z);
      await pair("ssm_alpha",a,"ssm_beta",b);
      add("convolution",[mixed,await weight("ssm_conv1d",c.conv*channel),recurrentMemory(channel*c.conv,i),convolved],channel/128);
      add("l2",[convolved],groups*2);
      add("recurrent",[convolved,a,b,await raw(prefix+"ssm_dt.bias",values),
        await raw(prefix+"ssm_a",values),recurrentMemory(values*dim*dim,i),recurrent],values*(exact&&!depth?8:1));
      add("gated",[recurrent,z,await weight("ssm_norm",dim),gated],values);
      await mv("ssm_out",projected,gated);
    }else{
      await mv("attn_q",q);await pair("attn_k",k,"attn_v",v);
      const cache=memory(context*kv*dk*2);
      const rotaryWeights=c.decoder&&!c.decoder.normalized ? (factors?[factors]:[]) :
        [await weight("attn_q_norm",dk),await weight("attn_k_norm",dk)];
      add("rope",[q,k,v,...rotaryWeights,state,qRot,cache],heads+kv);
      add("scores",[qRot,cache,scores,state],0);
      add("attention",c.plain?[scores,cache,state,att]:[scores,cache,q,state,att],heads);
      await mv("attn_output",projected,att);
    }
    const post=await weight(c.decoder?"ffn_norm":"post_attention_norm",width);
    if(fast)add("residualNorm",[x,projected,post,norm],1);
    else{
      add("add",[x,projected],Math.ceil(width/128));
      add("norm",[x,post,norm],1);
    }
    mark("attentionRecurrentNorm");
    const size=layer?.ff??ff;
    const [gate,up]=ffn.get(size);
    const bank=moe?.layers[i];
    if(bank){
      bank.router=predictive?buffer(router.size,null,usage.COPY_SRC):router;
      if(predictive)activations.set(bank.router,activations.get(router));
      if(geometry){
        bank.routerW=await raw(prefix+"ffn_gate_inp.weight",moe.total*width);
        add("dense",[bank.routerW,norm,bank.router],moe.total);
      }else await mv("ffn_gate_inp",bank.router);
      bank.insert=body.length;
      bank.batchInsert=batchBody.length;
      if(bank.shared){
        await pair("ffn_gate_shexp",gate,"ffn_up_shexp",up);
        add("silu",[gate,up],size/128);
        await mv("ffn_down_shexp",projected,gate);
        if(bank.gated){
          add("dense",[await weight("ffn_gate_inp_shexp",width),norm,sharedGate],1);
          add("sharedMix",[x,projected,sharedGate],width/128);
        }else add("add",[x,projected],Math.ceil(width/128));
      }
      continue;
    }
    await mv("ffn_gate",gate);await mv("ffn_up",up);
    add("silu",[gate,up],size/128);
    mark("gateUpSilu");
    await mv("ffn_down",projected,gate);
    if(fast&&i+1<layers)add("residualNorm",[x,projected,await raw(`blk.${i+1}.attn_norm.weight`,width),norm],1);
    else add("add",[x,projected],Math.ceil(width/128));
    mark("downResidual");
    if(depth&&i===11){
      capture=false;
      const commands=body.slice(firstRepeat);
      const shadow=new Map();
      for(const b of states.slice(firstMemory))shadow.set(b,memory(b.size/4));
      routeState=buffer(32,null,usage.COPY_SRC|usage.UNIFORM);
      states.push(routeState);
      shadow.set(state,routeState);
      const saved=vec(width);
      const params=upload(Float32Array.from([...depth.weight,depth.bias,depth.threshold,depth.mix]));
      const args=buffer(12,null,usage.INDIRECT);
      add("depthGate",[x,params,state,routeState,args,saved],1);
      for(const cmd of commands){
        const key=cmd.key==="rope"?"shadowRope":cmd.key;
        const buffers=cmd.buffers.map(b=>shadow.get(b)??b);
        if(key==="scores"){
          add(key,buffers,cmd.n);
          body.at(-1).indirect=args;
        }
        else add("guard_"+key,[...buffers,routeState],cmd.n);
        cmd.buffers=null;
      }
      add("guard_depthMix",[x,saved,params,routeState],width/128);
      mark("adaptiveDepth");
    }
    progress({type:"PROGRESS",phase:"runtime",message:`${meta["general.architecture"]} GPU ${i+1}/${layers}`});
  }
  dispatch(last,"norm",[x,await raw("output_norm.weight",width),norm],1);
  await matrix(tied?"token_embd.weight":"output.weight",norm,logits,last);
  const sampled=last.slice();
  const params=moe?null:buffer(16,null,usage.UNIFORM);
  if(!moe){
    const scores=vec(128*64),tokens=vec(128*64);
    dispatch(sampled,"sampleRanks",[logits,scores,tokens,params],128);
    dispatch(sampled,"sampleToken",[scores,tokens,state,params],1);
  }
  let outputOps=last;
  dispatch(last,"reduce",[logits,maxima,ids],128);
  dispatch(last,"finish",[maxima,ids,state],1);
  const marginOps=[],gaps=selective?buffer(48,null,usage.COPY_SRC):null;
  if(selective)dispatch(marginOps,"margin",[logits,maxima,state,gaps],1);
  // Checkpoints live only until the first invalid route in a speculative window.
  const windowSize=rollback?Math.min(4,moe.banks.length):0;
  // Only recurrent writes *after* the first router can be invalidated.
  // Reuse a single packed undo log for all windows, including sparse MoE layers.
  let undoBytes=0;
  if(rollback)for(const bank of moe.banks){
    const end=moe.banks[Math.min(bank.index+windowSize-1,moe.banks.length-1)].i;
    let offset=0;
    bank.undo=undo.filter(v=>v.layer>bank.i&&v.layer<=end).map(v=>{
      const entry={...v,offset};offset+=v.live.size;return entry;
    });
    undoBytes=Math.max(undoBytes,offset);
  }
  const undoLog=undoBytes?buffer(undoBytes,null,usage.COPY_SRC):null;
  const checkpoints=Array.from({length:Math.max(0,windowSize-1)},()=>
    [x,norm,router].map(v=>buffer(v.size,null,usage.COPY_SRC)));
  const routeFlags=rollback?buffer(moe.active*4,null,usage.COPY_SRC):null;
  const delta=refine?vec(width):null,energy=refine?buffer(4,null,usage.COPY_SRC):null;
  const ring=3;
  const candidates=correction?moe.banks.slice(-4):[];
  let aheadSlots=0;
  let pool,readScores,poolBudget;
  if(moe){
    const ids=vec(moe.active),prob=vec(moe.active);
    const gate=vec(moe.active*moe.ff),up=vec(moe.active*moe.ff),down=vec(moe.active*width);
    for(const buf of [ids,prob,gate,up,down])activations.set(buf,buffer(batchSize*buf.size));
    if(refine)for(const b of moe.banks){
      b.frames=Array.from({length:ring},()=>({h:vec(width),r:vec(moe.total),m:vec(width),
        save:[],replay:[],apply:[],bank:b}));
    }
    for(const b of candidates){
      b.saved=[vec(width),buffer(router.size,null,usage.COPY_SRC),vec(width)];
    }
    readScores=device.createBuffer({size:router.size*Math.max(batchSize,candidates.length,windowSize),usage:usage.MAP_READ|usage.COPY_DST});
    if(geometry){
      const boundary=vec(2),scratch=vec(4*moe.total);
      for(const b of moe.banks){
        const history=vec(width+moe.total);
        b.priority=buffer(router.size,null,usage.COPY_SRC);
        b.saveGeo=[];b.scoreGeo=[];
        dispatch(b.saveGeo,"geoSave",[norm,b.router,history],Math.ceil(Math.max(width,moe.total)/128));
        dispatch(b.scoreGeo,"geoBoundary",[norm,b.router,history,boundary],1);
        dispatch(b.scoreGeo,"geoBounds",[b.routerW,b.router,history,boundary,scratch],moe.total);
        dispatch(b.scoreGeo,"geoPriority",[b.router,scratch,boundary,b.priority],Math.ceil(moe.total/128));
      }
    }
    if(anticipate)for(const b of moe.banks)b.hints=buffer(hintBytes,null,usage.COPY_SRC);
    poolBudget=sizePool(moe,limit,bytes+readScores.size+stageBytes*stagesOut.length,{gpuMiB:options.gpuBudgetMiB,...options.moe});
    if(geometry&&poolBudget.slots<moe.total)
      await geometry.calibrate(device,moe,poolBudget,limit,kernels.geoProbe);
    let hostReserve=0;
    if(anticipate&&poolBudget.slots<moe.total){
      const size=Math.max(...moe.banks.map(b=>b.weights.reduce((n,t)=>n+t.stride*t.dims[1],0)));
      // Bound the in-flight host reads and keep the original VRAM capacity.
      aheadSlots=Math.min(moe.active,4,Math.floor(poolBudget.ramMiB*1024**2/(size*4)));
      hostReserve=2*aheadSlots*size/(1024**2);
    }
    pool=new ExpertCache(model.gguf,moe,hostReserve?
      {...poolBudget,ramMiB:poolBudget.ramMiB-hostReserve}:poolBudget,rollback);
    let offset=0;
    for(const b of moe.banks){
      const ops=[],batched=[];
      const op=(key,buffers,n)=>{
        dispatch(ops,key,buffers,n);
        dispatch(batched,"batch_"+key,buffers.map(v=>activations.get(v)??v),n);
      };
      const capacity=pool.ids[b.index].length;
      b.buffers=b.weights.map(t=>buffer(t.stride*t.dims[1]*capacity));
      b.mapping=vec(capacity);
      if(rollback)dispatch(b.check=[],"checkRoute",[router,b.mapping,routeFlags],1);
      op("route",[b.router,b.mapping,ids,prob],1);
      if(aheadSlots)dispatch(ops[0].hint=[],"checkRoute",[b.router,b.mapping,b.hints,state],1);
      if(geometry)ops[0].geo=b;
      op("expertGate",[b.buffers[0],norm,ids,gate],moe.active*moe.ff);
      op("expertUp",[b.buffers[1],norm,ids,up],moe.active*moe.ff);
      op("silu",[gate,up],moe.active*moe.ff/128);
      op("expertDown",[b.buffers[2],gate,ids,down],moe.active*width);
      op("moeMix",[x,down,prob],width/128);
      if(refine){
        ops.at(-1).frames=b.frames;
        for(const f of b.frames){
          dispatch(f.save,"saveMix",[norm,b.router,down,prob,f.h,f.r,f.m],Math.ceil(Math.max(width,moe.total)/128));
          dispatch(f.replay,"route",[f.r,b.mapping,ids,prob],1);
          dispatch(f.replay,"expertGate",[b.buffers[0],f.h,ids,gate],moe.active*moe.ff);
          dispatch(f.replay,"expertUp",[b.buffers[1],f.h,ids,up],moe.active*moe.ff);
          dispatch(f.replay,"silu",[gate,up],moe.active*moe.ff/128);
          dispatch(f.replay,"expertDown",[b.buffers[2],gate,ids,down],moe.active*width);
          dispatch(f.replay,"mixDelta",[down,prob,f.m,delta],width/128);
          dispatch(f.apply,"refineMix",[x,norm,f.h,delta,state,energy],1);
        }
      }
      if(b.saved){
        const [h,r,m]=b.saved;
        const inputs=[norm,b.router,down,prob];
        const n=Math.ceil(Math.max(width,moe.total)/128);
        dispatch(ops.at(-1).snapshotMix=[],"saveMix",[...inputs,...b.saved],n);
        dispatch(batched.at(-1).snapshotMix=[],"saveBatchMix",
          [...inputs.map(v=>activations.get(v)),...b.saved,state],n);
        b.replay=[];
        dispatch(b.replay,"route",[r,b.mapping,ids,prob],1);
        dispatch(b.replay,"expertGate",[b.buffers[0],h,ids,gate],moe.active*moe.ff);
        dispatch(b.replay,"expertUp",[b.buffers[1],h,ids,up],moe.active*moe.ff);
        dispatch(b.replay,"silu",[gate,up],moe.active*moe.ff/128);
        dispatch(b.replay,"expertDown",[b.buffers[2],gate,ids,down],moe.active*width);
        dispatch(b.replay,b.i===layers-1?"fixMix":"lateMix",[x,down,prob,m],width/128);
      }
      b.boundary=b.batchInsert+offset;
      b.decodeBoundary=b.insert+offset;
      body.splice(b.decodeBoundary,0,...ops);
      batchBody.splice(b.boundary,0,...batched);
      offset+=ops.length;
    }
    if(poolBudget.slots===moe.total)await pool.prepare(null,queue,signal);
  }
  const chain=[];
  if(overlap)dispatch(chain,"chain",[state],1);
  const advance=[];
  dispatch(advance,"advance",[state],1);
  const packet=new Uint32Array(35);
  function encode(pass,commands,pos,batch=0,probe=null,captureMix=false,saveFrame=-1,activeFrame=null){
    for(const cmd of commands){
      if(captureMix&&cmd.snapshotMix)encode(pass,cmd.snapshotMix,pos);
      if(probe==="hint"&&cmd.hint)encode(pass,cmd.hint,pos);
      if(probe&&cmd.geo)encode(pass,cmd.geo[probe],pos);
      pass.setPipeline(cmd.pipeline);pass.setBindGroup(0,cmd.group);
      if(cmd.indirect){pass.dispatchWorkgroupsIndirect(cmd.indirect,0);continue;}
      const n=cmd.n||(pos+1)*heads;
      if(cmd.tile)pass.dispatchWorkgroups(Math.ceil(batch/32),Math.ceil(n/8));
      else if(batch&&!cmd.serial)pass.dispatchWorkgroups(batch,Math.min(32768,n),Math.ceil(n/32768));
      else pass.dispatchWorkgroups(Math.min(32768,n),Math.ceil(n/32768));
      if(activeFrame&&cmd.frames===activeFrame.bank.frames)encode(pass,activeFrame.apply,pos);
      // A ring slot can wrap on the last step. Consume its previous input
      // before replacing it. The capture reads only norm, logits and FFN data.
      if(saveFrame>=0&&cmd.frames)encode(pass,cmd.frames[saveFrame].save,pos);
    }
  }
  async function step(pos,inputs,steps,read,reset,prefill=false,slot=0,restore=false,save=false,cursor=0,snapshot=null,saveGeo=false,repair=null,frame=null,metrics=null,margins=null){
    const stage=stagesOut[slot];
    const batched=prefill&&batchSize>1&&(steps>1||cursor>0);
    if(inputs){
      if(depth)packet[34]=Number(prefill);
      packet[0]=pos;packet[1]=batched?steps:0;packet.set(inputs,2);
      queue.writeBuffer(state,0,packet);
    }
    let enc=device.createCommandEncoder();
    if(reset)for(const b of states)enc.clearBuffer(b);
    if(restore)for(const [live,saved] of snapshots)enc.copyBufferToBuffer(saved,0,live,0,live.size);
    if(frame)enc.clearBuffer(energy);
    let pass=enc.beginComputePass();
    if(frame)encode(pass,frame.replay,pos);
    if(!inputs)encode(pass,chain,pos);
    if(batched){
      encode(pass,cursor?batchBody.slice(cursor):batchBody,pos+steps-1,steps,null,repair);
      if(read){
        encode(pass,batchLast,pos+steps-1);
        if(!repair)encode(pass,outputOps,pos+steps-1);
      }
    }else for(let i=0;i<steps;i++){
      const probe=margins&&aheadSlots?"hint":geometry&&snapshot&&i===steps-1?"scoreGeo":
        (geometry&&snapshot&&i===steps-2||saveGeo&&i===steps-1)?"saveGeo":null;
      encode(pass,cursor?body.slice(cursor):body,pos+i,0,probe,repair&&i===steps-1,
        refine&&snapshot&&i===steps-1?snapshot.frame:-1,frame);
      if(!repair||i!==steps-1)encode(pass,i>=steps-read?outputOps:advance,pos+i);
      if(margins)encode(pass,marginOps,pos+i);
    }
    pass.end();
    if(repair){
      // A routed first batch may already have executed some of the layers.
      const eligible=candidates.filter(b=>(batched?b.boundary:b.decodeBoundary)>=cursor);
      const replay=await repair(enc,eligible);
      enc=device.createCommandEncoder();
      pass=enc.beginComputePass();
      if(replay)encode(pass,replay,pos+steps-1);
      encode(pass,outputOps,pos+steps-1);
      pass.end();
    }
    if(save)for(const [live,saved] of snapshots)enc.copyBufferToBuffer(live,0,saved,0,live.size);
    if(snapshot)for(const b of moe.banks){
      enc.copyBufferToBuffer(b.router,0,stage,32+b.index*router.size,router.size);
      if(geometry)enc.copyBufferToBuffer(b.priority,0,stage,32+routerBytes+b.index*router.size,router.size);
    }
    const metricOffset=snapshot?32+telemetry:read*4;
    const trace=margins&&aheadSlots;
    if(trace)for(const b of moe.banks)
      enc.copyBufferToBuffer(b.hints,0,stage,96+b.index*hintBytes,hintBytes);
    if(margins)enc.copyBufferToBuffer(gaps,0,stage,metricOffset,read*4);
    if(frame)enc.copyBufferToBuffer(energy,0,stage,metricOffset,4);
    if(read)enc.copyBufferToBuffer(state,(3+steps-read)*4,stage,0,4*read);
    queue.submit([enc.finish()]);
    if(!read)return;
    const length=trace?stageBytes:metricOffset+(frame?4:0)+(margins?read*4:0);
    await stage.mapAsync(GPUMapMode.READ,0,length);
    try{
      const data=stage.getMappedRange(0,length);
      if(trace)hintData.set(new Uint32Array(data,96,hintData.length));
      if(margins)margins.set(new Float32Array(data,metricOffset,read));
      if(frame){
        const e=new Float32Array(data,metricOffset,1)[0];
        if(!Number.isFinite(e))throw Error("Non-finite expert correction");
        metrics.energy+=e;
        if(e>0)metrics.nonzero++;
      }
      if(snapshot)snapshot.values=new Float32Array(data,32,telemetry/4).slice();
      return Array.from(new Uint32Array(data,0,read));
    }
    finally{stage.unmap();}
  }
  // The prompt checkpoint is separate. Only recurrent and convolution
  // state is destructive. Causal KV slots beyond the frontier are overwritten.
  function windowCheckpoint(restore){
    if(!windowState.length)return;
    const enc=device.createCommandEncoder();
    for(const [live,saved] of windowState)
      enc.copyBufferToBuffer(restore?saved:live,0,restore?live:saved,0,live.size);
    queue.submit([enc.finish()]);
  }
  async function verifiedRows(pos,inputs,cursor){
    const n=inputs.length,enc=device.createCommandEncoder(),pass=enc.beginComputePass();
    // routePrompt already evaluated the body up to the last routed FFN.
    encode(pass,batchBody.slice(cursor),pos+n-1,n);
    encode(pass,resetRow,pos);
    for(let i=0;i<n;i++){
      encode(pass,selectRow,pos+i);
      encode(pass,outputOps,pos+i);
    }
    pass.end();
    enc.copyBufferToBuffer(state,12,stage,0,n*4);
    queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ,0,n*4);
    try{return Array.from(new Uint32Array(stage.getMappedRange(0,n*4)));}
    finally{stage.unmap();}
  }
  function replayPinnedPrefix(pos,inputs){
    // All experts for these inputs are still pinned by the verification batch.
    packet[0]=pos;packet[1]=inputs.length;packet.set(inputs,2);
    queue.writeBuffer(state,0,packet);
    const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
    encode(pass,batchBody,pos+inputs.length-1,inputs.length);
    pass.end();queue.submit([enc.finish()]);
  }
  // With limited residency, every query must fit its complete top-k before dispatch.
  const strict=unrestricted&&poolBudget.slots<moe.total;
  const refresh=predictive&&poolBudget.slots<moe.total
    ?(await import("./nano-moe-refresh.js")).BurstRefresh:null;
  const checkpointWeights=refresh&&options.moe?.predictor==="dqn-pretrained"
    ?(await import("./nano-moe-checkpoint.js")).default:null;
  const teacher=refresh&&options.moe?.predictor==="dqn-teacher"
    ?new (await import("./nano-moe-teacher.js")).TeacherPolicy(moe,(await import("./nano-moe-teacher-weights.js")).default):null;
  const policy=(geometry&&refresh?new geometry.GeometryPolicy(moe):null)??teacher??((strict||refresh)&&options.moe?.predictor!=null
    ?new (await import("./nano-moe-policy.js")).ExpertPolicy(moe,checkpointWeights):null);
  if(strict&&options.profileStages)throw Error("Fixed-pool GPU replay cannot profile exact routing");
  let previousPrompt=null,restorePool=null;
  async function routePrompt(sample,abort,pos=0,restore=false,final=false,decode=false,checking=false,prefetch=null){
    const strict=checking||(unrestricted&&poolBudget.slots<moe.total);
    const dynamic=strict||options.moe?.routing==="dynamic";
    const stats={mode:"layer-prefill",slots:poolBudget.slots,changed:0,reused:0,
      readBytes:0,ramHitBytes:0,uploadBytes:0,prepareMs:0,routerReads:0};
    if(!dynamic&&previousPrompt?.length===sample.length&&sample.every((v,i)=>previousPrompt[i]===v)){
      if(restorePool){
        previousPrompt=null;
        const t=performance.now();
        const restored=await pool.prepare(restorePool,queue,abort);
        previousPrompt=sample;
        restorePool=null;
        return {...stats,...restored,mode:"same-prefix",prepareMs:performance.now()-t};
      }
      return {...stats,mode:"same-prefix",reused:poolBudget.slots*moe.banks.length,ramBytes:pool.bytes};
    }
    previousPrompt=null;restorePool=null;
    packet[0]=pos;packet[1]=decode?0:sample.length;packet.set(sample,2);
    queue.writeBuffer(state,0,packet);
    let cursor=0;
    for(const b of moe.banks){
      abort?.throwIfAborted();
      const enc=device.createCommandEncoder();
      if(!cursor&&!pos)for(const v of states)enc.clearBuffer(v);
      if(!cursor&&restore)for(const [live,saved] of snapshots)enc.copyBufferToBuffer(saved,0,live,0,live.size);
      const pass=enc.beginComputePass();
      const boundary=decode?b.decodeBoundary:b.boundary;
      encode(pass,(decode?body:batchBody).slice(cursor,boundary),pos+sample.length-1,decode?0:sample.length);
      pass.end();
      const length=sample.length*router.size;
      enc.copyBufferToBuffer(decode?b.router:activations.get(router),0,readScores,0,length);
      queue.submit([enc.finish()]);
      await readScores.mapAsync(GPUMapMode.READ,0,length);
      stats.routerReads++;
      const required=strict?new Set():null;
      let scores;
      try{
        const logits=new Float32Array(readScores.getMappedRange(0,length));
        scores=rankExperts(logits,moe,required);
        if(teacher){
          const n=Math.min(4,sample.length);
          const tail=rankExperts(logits.subarray(-n*moe.total),moe);
          for(let i=0;i<tail.length;i++)tail[i]/=n;
          teacher.adjust(b,scores,tail,sample.length);
        }
        if(strict){
          if(required.size>poolBudget.slots)throw Error("Router selection exceeds capacity");
          if(policy&&!checking)policy.rank(b,pool.ids[b.index],required,logits.subarray(-moe.total),scores,decode);
          else{
            for(const id of pool.ids[b.index])if(id>=0)scores[id]=1;
            for(const id of required)scores[id]=2;
          }
        }else if(dynamic){
          // Reserve the router's top-k for the query that predicts the first token.
          if(final){
            const tail=rankExperts(logits.subarray(-moe.total),moe);
            for(let i=0;i<moe.total;i++)if(tail[i]>0)scores[i]+=(teacher?2:1)*sample.length+1;
          }
          // Fill unused slots with existing weights, especially for short tails.
          for(const id of pool.ids[b.index])if(id>=0&&!scores[id])scores[id]=Number.MIN_VALUE;
        }
      }
      finally{readScores.unmap();}
      const start=performance.now();
      const layer=await pool.prepare(scores,queue,abort,b,prefetch);
      stats.prepareMs+=performance.now()-start;
      for(const k of ["changed","reused","readBytes","ramHitBytes","uploadBytes"])stats[k]+=layer[k];
      if(strict)for(const id of required){
        if(!pool.ids[b.index].includes(id))throw Error("Missing required expert "+id+" at layer "+b.i);
      }
      cursor=boundary;
    }
    // Complete just this batch without recomputing the preceding layers.
    if(!dynamic)previousPrompt=sample;
    return {...stats,ramBytes:pool.bytes,cursor};
  }
  // Exact decode with bounded speculation. Router j is trustworthy only when
  // every earlier FFN used its full top-k. Later reads are prefetch hints.
  async function rollbackStep(input,pos,abort,audit,history){
    const stats={changed:0,reused:0,readBytes:0,ramHitBytes:0,uploadBytes:0,prepareMs:0,routerReads:0};
    const vectors=[x,norm,router];
    packet[0]=pos;packet[1]=0;packet[2]=input[0];
    queue.writeBuffer(state,0,packet);
    let cursor=0,next=0;
    const scores=new Float64Array(moe.total*moe.banks.length);
    while(next<moe.banks.length){
      abort?.throwIfAborted();
      const banks=moe.banks.slice(next,next+audit.span);
      const end=banks.at(-1).i;
      audit.windows++;
      const enc=device.createCommandEncoder();
      for(const {layer,live,offset} of banks[0].undo)if(layer<=end)
        enc.copyBufferToBuffer(live,0,undoLog,offset,live.size);
      for(const [j,b] of banks.entries()){
        const pass=enc.beginComputePass();
        encode(pass,body.slice(cursor,b.decodeBoundary),pos);
        encode(pass,b.check,pos);
        pass.end();
        cursor=b.decodeBoundary;
        if(j+1<banks.length)vectors.forEach((v,k)=>
          enc.copyBufferToBuffer(v,0,checkpoints[j][k],0,v.size));
        enc.copyBufferToBuffer(routeFlags,0,readScores,j*routeFlags.size,routeFlags.size);
      }
      const start=performance.now();
      queue.submit([enc.finish()]);
      const length=banks.length*routeFlags.size;
      await readScores.mapAsync(GPUMapMode.READ,0,length);
      audit.graphAndMapMs+=performance.now()-start;
      stats.routerReads++;
      const requests=[];
      scores.fill(0);
      let count=0,blocked=false;
      audit.routeBytes+=length;
      try{
        abort?.throwIfAborted();
        const data=readScores.getMappedRange(0,length);
        for(const [j,b] of banks.entries()){
          const ids=new Uint32Array(data,j*routeFlags.size,moe.active);
          const recency=history[b.index],base=b.index*moe.total;
          const speculative=blocked;
          if(!speculative)count++;
          let missing=0;
          for(const flag of ids){
            const id=flag&0x7fffffff;
            if(id>=moe.total)throw Error("Invalid GPU router result");
            if(!speculative)recency[id]=pos+1;
            if(flag>>>31)missing++;
          }
          if(!missing)continue;
          blocked=true;
          // Later guesses only warm slots. Recompute their routers on replay.
          if(speculative)audit.prefetched+=missing;
          else audit.missing+=missing;
          for(const id of pool.ids[b.index])if(id>=0)scores[base+id]=1+recency[id];
          for(const flag of ids)scores[base+(flag&0x7fffffff)]=pos+3;
          requests.push(b);
        }
      }finally{readScores.unmap();}
      // A poor first guess serializes the replay anyway. Stop speculative
      // transfers on repeated early misses. Reopen after two clean windows.
      if(count<banks.length){
        audit.span=Math.max(1,Math.ceil(audit.span/2));
        audit.hits=0;
      }else if(!blocked){
        if(++audit.hits>=2){audit.span=Math.min(windowSize,audit.span+1);audit.hits=0;}
      }else audit.hits=0;
      if(count<banks.length){
        const b=banks[count-1],cp=checkpoints[count-1];
        const enc=device.createCommandEncoder();
        vectors.forEach((v,k)=>enc.copyBufferToBuffer(cp[k],0,v,0,v.size));
        // Current layer attention was valid. Later recurrent state must be
        // rewound; causal KV writes replace the same position during replay.
        for(const {layer,live,offset} of banks[0].undo)if(layer>b.i&&layer<=end)
          enc.copyBufferToBuffer(undoLog,offset,live,0,live.size);
        queue.submit([enc.finish()]);
        cursor=b.decodeBoundary;
        audit.restores++;
        audit.discardedLayers+=banks.length-count;
      }
      if(requests.length){
        const t=performance.now();
        const base=requests[0].index*moe.total;
        const part=requests.length===1
          ?await pool.prepare(scores.subarray(base,base+moe.total),queue,abort,requests[0])
          :await pool.prepare(scores,queue,abort,requests);
        audit.groups++;audit.writes+=part.writes??part.changed*3;
        audit.ramHitBytes+=part.ramHitBytes;
        const elapsed=performance.now()-t;
        stats.prepareMs+=elapsed;
        audit.loadMs+=elapsed;
        audit.uploadBytes+=part.uploadBytes;
        audit.readBytes+=part.readBytes;
        for(const b of requests){
          let pinned=0;
          for(const id of pool.ids[b.index])if(scores[b.index*moe.total+id]===pos+3)pinned++;
          if(pinned!==moe.active)throw Error("Incomplete rollback group");
        }
        for(const k of ["changed","reused","readBytes","ramHitBytes","uploadBytes"])stats[k]+=part[k];
      }
      // The pinned FFN at cursor executes first in the next window or step().
      // No speculative logits, token IDs or recurrent snapshots are committed.
      next+=count;
      audit.validated+=count;
    }
    return {...stats,ramBytes:pool.bytes,cursor};
  }
  const stops=new Set([meta["tokenizer.ggml.eos_token_id"],tokenizer.ids.get("<|im_end|>"),tokenizer.ids.get("<|endoftext|>")]);
  if(c.decoder?.chat==="llama3"){
    for(const key of ["<|end_of_text|>","<|eot_id|>","<|eom_id|>"])if(tokenizer.ids.has(key))stops.add(tokenizer.ids.get(key));
  }
  const burst=strict?1:options.burst??4;
  if(![1,4,8].includes(burst))throw Error("Invalid burst");
  async function generate(prompt,maxTokens,abort,emit=()=>{},session=null){
    if(!refine||options.moe.verify!=="onRepeat"||poolBudget.slots===moe.total)
      return generatePass(prompt,maxTokens,abort,emit,session);
    // Keep an untrusted draft private. If it cycles, start at prompt position
    // zero so neither speculative KV nor a recurrent checkpoint can leak.
    const start=performance.now(),events=[];
    const draft=await generatePass(prompt,maxTokens,abort,e=>events.push(e),session,false,true);
    abort?.throwIfAborted();
    if(!draft.loopPeriod){
      for(const event of events)emit(event);
      draft.firstTokenMs=events.length?performance.now()-start:null;
      draft.expertCache.verification={restarted:false,draftTokens:draft.tokenCount};
      return draft;
    }
    prefix=[];previousPrompt=null;restorePool=null;
    const verified=await generatePass(prompt,maxTokens,abort,emit,session,true);
    const elapsed=performance.now()-start;
    if(verified.firstTokenMs!==null)verified.firstTokenMs+=elapsed-verified.totalMs;
    verified.totalMs=elapsed;
    verified.expertCache.verification={restarted:true,period:draft.loopPeriod,
      draftTokens:draft.tokenCount,draftMs:draft.totalMs,firstReplayToken:draft.expertCache.refinement?.firstReplayToken};
    // An exact checkpoint must never become the next approximate prompt.
    prefix=[];
    return verified;
  }
  async function generatePass(prompt,maxTokens,abort,emit,session,checking=false,guard=false){
    const strict=checking||(unrestricted&&poolBudget.slots<moe.total);
    const dynamic=strict||options.moe?.routing==="dynamic";
    const chunk=strict?Math.min(batchSize,Math.floor(poolBudget.slots/moe.active)):batchSize;
    if(c.decoder?.chat==="llama3"){
    for(const key of ["<|end_of_text|>","<|eot_id|>","<|eom_id|>"])if(tokenizer.ids.has(key))stops.add(tokenizer.ids.get(key));
  }
  const burst=strict?1:session?.burstSize??options.burst??4;
    if(![1,4,8].includes(burst))throw Error("Invalid burst size");
    const sampling=session?.sampling;
    outputOps=last;
    if(sampling?.temperature>0&&sampling.topK>1){
      if(!params)throw Error("Sampling requires a dense model");
      const data=new Uint32Array([0,sampling.topK,0,sampling.seed]);
      const floats=new Float32Array(data.buffer);
      floats[0]=sampling.temperature;floats[2]=sampling.topP;
      queue.writeBuffer(params,0,data);
      outputOps=sampled;
    }
    const tokens=tokenizer.encode(prompt),start=performance.now();
    if(!tokens.length||tokens.length>context||!Number.isSafeInteger(maxTokens)||maxTokens<1)throw Error("Invalid prompt length or token limit");
    teacher?.reset();
    const expertCache=pool?(poolBudget.slots===moe.total?{mode:"full",slots:moe.total}:
      dynamic?{mode:strict?(selective?"selective":rollback?"rollback":"exact"):"dynamic",...(strict?{decodeSteps:0,chunk}:{}),slots:poolBudget.slots,batches:0,changed:0,reused:0,readBytes:0,ramHitBytes:0,
        uploadBytes:0,prepareMs:0,routerReads:0}:await routePrompt(tokens.slice(0,batchSize),abort)):undefined;
    const history=rollback&&strict?moe.banks.map(()=>new Uint32Array(moe.total)):null;
    if(history)expertCache.rollback={windows:0,restores:0,discardedLayers:0,validated:0,missing:0,
      routeBytes:0,groups:0,writes:0,ramHitBytes:0,prefetched:0,span:windowSize,hits:0,loadMs:0,graphAndMapMs:0,uploadBytes:0,readBytes:0,undoBytes};
    function record(part){
      expertCache.ramBytes=part.ramBytes;
      for(const k of ["changed","reused","readBytes","ramHitBytes","uploadBytes","routerReads","prepareMs"])
        expertCache[k]+=part[k];
    }
    if(policy){
      if(!teacher)policy.reset();
      expertCache.predictor=policy.stats;
    }
    let stream=null;
    function rememberPool(){
      if(previousPrompt&&!restorePool){
        restorePool=new Uint8Array(moe.total*moe.banks.length);
        for(const b of moe.banks)for(const id of pool.ids[b.index])restorePool[b.index*moe.total+id]=1;
      }
    }
    const stats=correction&&poolBudget.slots<moe.total?
      (expertCache.correction={checks:0,applied:0,experts:0,prepareMs:0,readbackMs:0,layers:{}}):null;
    async function repair(enc,banks){
      const start=performance.now();
      banks.forEach((b,j)=>enc.copyBufferToBuffer(b.saved[1],0,readScores,j*router.size,router.size));
      queue.submit([enc.finish()]);
      const length=banks.length*router.size;
      await readScores.mapAsync(GPUMapMode.READ,0,length);
      stats.readbackMs+=performance.now()-start;
      stats.checks++;expertCache.routerReads++;
      let choice=null,best=0;
      try{
        const data=readScores.getMappedRange(0,length);
        for(const [j,b] of banks.entries()){
          // An in-flight refresh owns its victim slot until commit.
          if(stream?.pending.has(b))continue;
          const required=new Set(),resident=pool.ids[b.index];
          const scores=rankExperts(new Float32Array(data,j*router.size,moe.total),moe,required);
          let mass=0;
          for(const id of required)if(!resident.includes(id))mass+=scores[id];
          if(mass>best){best=mass;choice={b,required};}
        }
      }finally{readScores.unmap();}
      abort?.throwIfAborted();
      if(!choice)return null;
      const {b,required}=choice;
      const scores=new Float64Array(moe.total);
      for(const id of pool.ids[b.index])if(id>=0)scores[id]=1;
      for(const id of required)scores[id]=2;
      rememberPool();
      const t=performance.now();
      const part=await pool.prepare(scores,queue,abort,b);
      const prepareMs=performance.now()-t;
      record({...part,ramBytes:pool.bytes,routerReads:0,prepareMs});
      stats.prepareMs+=prepareMs;
      stats.applied++;stats.experts+=part.changed;
      stats.layers[b.i]=(stats.layers[b.i]??0)+1;
      return b.replay;
    }
    const routedCursor=expertCache?.cursor??0;
    if(routedCursor)delete expertCache.cursor;
    const out=[];
    // A cached boundary before the assistant suffix survives reformatting
    // of the previous reply. Never reuse speculative decode or an unequal prefix.
    const checkpoint=session&&session.manageHistory!==false&&snapshots.length?Math.max(0,Math.floor((tokens.length-10)/chunk)*chunk):0;
    const reusedTokens=prefix.length<=checkpoint&&prefix.every((id,i)=>tokens[i]===id)?prefix.length:0;
    prefix=[];
    let first=null,pos=reusedTokens,text="",stop=null,loopPeriod=0,paragraphRepeat=false;
    session?.progress?.(pos,tokens.length);
    const accept=batch=>{
      for(const id of batch){
        if(stops.has(id)){stop=id;break;}
        out.push(id);first??=performance.now();
        if(guard&&(loopPeriod=repeatedTail(out)))break;
        let full;
        try{full=tokenizer.decode(out);}catch{continue;}
        emit({text:full.slice(text.length),tokenId:id,count:out.length});text=full;
        if(repeatedParagraph(full)){paragraphRepeat=true;stop=-1;break;}
      }
    };
    while(pos<tokens.length){
      abort?.throwIfAborted();
      const n=Math.min(strict?chunk:batchSize>1?batchSize:8,tokens.length-pos);
      const inputs=tokens.slice(pos,pos+n),final=pos+n===tokens.length;
      let cursor=pos===0?routedCursor:0,restore=pos>0&&pos===reusedTokens;
      if(strict||expertCache?.mode==="dynamic"){
        const part=await routePrompt(inputs,abort,pos,restore,final,false,checking);
        cursor=part.cursor;
        restore=false;
        expertCache.batches++;
        record(part);
      }
      const batch=await step(pos,inputs,n,Number(final),pos===0&&!cursor,true,0,
        restore,pos+n===checkpoint,cursor,null,false,stats&&final&&!dynamic?repair:null);
      pos+=n;
      if(batch)accept(batch);
      else if(pos%(strict?chunk*4:batchSize>1?batchSize*4:32)===0){
        await queue.onSubmittedWorkDone();
        session?.progress?.(pos,tokens.length);
      }
    }
    stream=!checking&&refresh&&stop===null&&out.length<maxTokens?new refresh(pool,policy,abort):null;
    const metrics=refine&&stream?(expertCache.refinement={
      replays:0,stale:0,nonzero:0,energy:0,ageTokens:0}):null;
    const frameTags=metrics?new Array(ring).fill(-1):null;
    // Probe after two decode steps and split the first four into two
    // short bursts. This lets a completed fetch affect token 6 onwards.
    const early=(guard||ledWindow)&&metrics;
    let nextSample=early?2:8,decoded=0,sampleIndex=0;
    const burstLimit=()=>early&&decoded<4?Math.min(burst,2):burst;
    function decode(input,n,slot=0){
      decoded+=n;
      let chosen=null;
      if(stream?.ready.length){
        // Recreate the original prefix pool before reusing its prefill on a later turn.
        rememberPool();
        // Bound the extra GPU work to one replay. A late read cannot use a
        // recycled frame, and the original token stream is never revised.
        // Disk completion order varies. Rank only fully staged jobs and
        // never delay a burst to wait for a higher priority expert.
        if(metrics)stream.ready.sort((a,b)=>a.sample-b.sample||
          Number(a.outside)-Number(b.outside)||b.priority-a.priority||a.b.index-b.b.index);
        stream.commit(queue,decoded,metrics?job=>{
          if(job.outside)return;
          const index=frameTags.indexOf(job.sample);
          if(index<0){metrics.stale++;return;}
          if(!chosen||job.priority>chosen.priority)
            chosen={frame:job.b.frames[index],priority:job.priority,sample:job.sample};
        }:undefined);
        if(chosen){
          metrics.firstReplayToken??=decoded-n+2;
          metrics.replays++;
          metrics.ageTokens+=decoded-n+1-chosen.sample;
        }
      }
      const saveGeo=geometry&&stream&&decoded===nextSample-1;
      const snapshot=stream&&decoded>=nextSample?{end:decoded,ids:pool.ids.map(x=>x.slice())}:null;
      if(metrics&&snapshot){
        snapshot.frame=(sampleIndex++)%ring;
        frameTags[snapshot.frame]=snapshot.end;
      }
      if(snapshot)nextSample=nextSample===2?8:nextSample+8;
      const task=step(pos,input,n,n,false,false,slot,false,false,0,snapshot,saveGeo,stats&&decoded%8===0?repair:null,chosen?.frame,metrics);
      if(snapshot)task.snapshot=snapshot;
      return task;
    }
    try{
    if(ledWindow&&stream){
      // Keep the draft private. Only recurrent state needs a backup, since
      // causal KV is overwritten from the same position on a retry.
      const audit=expertCache.ledWindow={startup:16,lookahead:16,windows:0,cycles:0,replays:0,
        replayedTokens:0,changedTokens:0,checkpointBytes:windowState.reduce((n,[v])=>n+v.size,0)};
      async function draftSpan(end){
        const ids=[];
        let slot=0;
        function enqueue(input){
          const n=Math.min(burstLimit(),end-pos);
          const task=decode(input,n,slot);
          task.catch(()=>{});
          pos+=n;
          if(overlap)slot^=1;
          return task;
        }
        let task=enqueue([out.at(-1)]);
        while(task){
          const current=task;
          task=overlap&&pos<end&&!abort?.aborted?enqueue(null):null;
          try{
            const batch=await current;
            abort?.throwIfAborted();
            const sample=current.snapshot;
            if(sample)stream.observe(sample.values,sample.end,sample.ids);
            for(const id of batch){
              ids.push(id);
              if(stops.has(id)){
                if(task)await task;
                return ids;
              }
            }
            if(!overlap&&pos<end)task=enqueue([ids.at(-1)]);
          }catch(e){if(task)await task.catch(()=>{});throw e;}
        }
        return ids;
      }
      while(stop===null&&out.length<maxTokens&&pos<context){
        abort?.throwIfAborted();
        const base=pos,end=Math.min(context,pos+(audit.windows?audit.lookahead:audit.startup),pos+maxTokens-out.length);
        const applied=stream.stats.applied;
        windowCheckpoint(false);
        let ids=await draftSpan(end);
        const tail=out.slice(-64);
        const cycle=ids.some(id=>{tail.push(id);return repeatedTail(tail)>0;});
        if(cycle)audit.cycles++;
        // One retry at startup or on a loop, only when the pool can change.
        if((!audit.windows||cycle)&&(stream.stats.applied>applied||stream.ready.length)){
          windowCheckpoint(true);
          pos=base;
          frameTags.fill(-1);
          const revised=await draftSpan(end);
          audit.replays++;
          audit.replayedTokens+=revised.length;
          audit.changedTokens+=revised.filter((id,i)=>id!==ids[i]).length;
          ids=revised;
        }
        audit.windows++;
        accept(ids);
      }
    }else if(sliding&&strict){
      const audit=expertCache.window={overlap:4,lookahead:12,windows:0,drafted:0,
        verified:0,matched:0,corrections:0,replayedInputs:0,groups:0,discarded:0,
        checkpointBytes:windowState.reduce((sum,[v])=>sum+v.size,0),eosVerified:stop!==null};
      if(anticipate)audit.prefetch={slots:aheadSlots,requested:0,needed:0,predicted:0,
        ready:0,used:0,errors:0,readBytes:0,uploadBytes:0};
      const margins=selective?new Float32Array(audit.lookahead):null;
      if(selective)Object.assign(audit,{threshold:options.moe.margin??2,skipped:0,
        triggers:{margin:0,repeat:0,eos:0,limit:0},checks:[]});
      while(stop===null&&out.length<maxTokens&&pos<context){
        abort?.throwIfAborted();
        const n=Math.min(audit.lookahead,maxTokens-out.length,context-pos);
        // Keep the entire validated history in place, including the last
        // four tokens. Only the provisional tail may be discarded.
        windowCheckpoint(false);
        const draft=await step(pos,[out.at(-1)],n,n,false,false,0,false,false,0,null,false,null,null,null,margins);
        abort?.throwIfAborted();
        const eos=draft.findIndex(id=>stops.has(id));
        if(eos>=0)draft.length=eos+1;
        audit.windows++;audit.drafted+=draft.length;
        let offset=0,limit=draft.length;
        if(selective){
          const tail=out.slice(-96);
          let reason;
          for(let j=0;j<draft.length;j++){
            tail.push(draft[j]);
            if(stops.has(draft[j]))reason="eos";
            else if(out.length+j+1===maxTokens||pos+j+1===context)reason="limit";
            else if(repeatedTail(tail))reason="repeat";
            else if(!Number.isFinite(margins[j])||margins[j]<=audit.threshold)reason="margin";
            else continue;
            audit.triggers[reason]++;
            audit.checks.push({token:out.length+j+1,reason,gap:margins[j]});
            // Include up to two preceding slots to repair local context
            // in the same router round-trip as the uncertain prediction.
            limit=j+1;
            offset=Math.max(0,limit-Math.min(chunk,3));
            break;
          }
          if(!reason){
            // The live recurrent state already incorporates this entire draft.
            accept(draft);pos+=n;audit.skipped+=n;expertCache.decodeSteps+=n;
            continue;
          }
        }
        const ahead=aheadSlots?new VerificationPrefetch(pool,audit.prefetch,abort,hintData,offset,limit):null;
        try{
          ahead?.advance(0);
          windowCheckpoint(true);
          if(offset){
            // Recover the confident prefix against the original resident pool
            // before any exact routing changes its weights. No head or readback.
            const prefixInputs=[out.at(-1),...draft.slice(0,offset-1)];
            await step(pos,prefixInputs,offset,0,false);
            accept(draft.slice(0,offset));pos+=offset;
            audit.skipped+=offset;audit.replayedInputs+=offset;expertCache.decodeSteps+=offset;
          }
          while(offset<limit){
            abort?.throwIfAborted();
            const size=Math.min(chunk,limit-offset);
            const inputs=[out.at(-1),...draft.slice(offset,offset+size-1)];
            if(offset)windowCheckpoint(false);
            const part=await routePrompt(inputs,abort,pos,false,false,false,true,ahead);
            record(part);
            const ids=await verifiedRows(pos,inputs,part.cursor);
            abort?.throwIfAborted();
            audit.groups++;
            const diff=ids.findIndex((id,j)=>id!==draft[offset+j]);
            const count=diff<0?size:diff+1;
            // The differing prediction itself is valid. Only its successors
            // were conditioned on the wrong input.
            if(count<size){
              windowCheckpoint(true);
              replayPinnedPrefix(pos,inputs.slice(0,count));
              audit.replayedInputs+=count;
            }
            accept(ids.slice(0,count));
            pos+=count;offset+=count;
            expertCache.decodeSteps+=count;
            audit.verified+=count;audit.matched+=diff<0?count:diff;
            if(stop!==null)audit.eosVerified=true;
            if(diff>=0){
              audit.corrections++;
              if(selective)audit.checks.at(-1).correctedToken=out.length+Number(stop!==null);
            }
            if(diff>=0||stop!==null)break;
          }
          audit.discarded+=draft.length-offset;
        }finally{ahead?.close();}
      }
      if(audit.prefetch){
        expertCache.readBytes+=audit.prefetch.readBytes;
        expertCache.uploadBytes+=audit.prefetch.uploadBytes;
      }
    }else if(strict){
      while(stop===null&&out.length<maxTokens&&pos<context){
        abort?.throwIfAborted();
        const input=[out.at(-1)];
        const part=rollback?await rollbackStep(input,pos,abort,expertCache.rollback,history):
          await routePrompt(input,abort,pos,false,false,true,checking);
        record(part);
        expertCache.decodeSteps++;
        accept(await step(pos,input,1,1,false,false,0,false,false,part.cursor));
        pos++;
      }
    }else if(overlap&&stop===null&&out.length<maxTokens&&pos<context){
      // A single burst of lookahead overlaps command construction and readback.
      // Reset clears speculative state at the next request, even on cancellation.
      const end=Math.min(context,pos+maxTokens-out.length);
      let slot=0;
      const enqueue=()=>{
        const n=Math.min(burstLimit(),end-pos);
        const pending=decode(null,n,slot);
        // A later read can reject before the previous map resolves.
        // Observe it now and propagate its error when consumed in order.
        pending.catch(()=>{});
        pos+=n;slot^=1;
        return pending;
      };
      abort?.throwIfAborted();
      let pending=enqueue();
      while(pending){
        const current=pending;
        pending=pos<end&&!abort?.aborted?enqueue():null;
        try{
          const batch=await current;
          abort?.throwIfAborted();
          accept(batch);
          if(current.snapshot&&pending&&!loopPeriod&&stop===null)stream.observe(current.snapshot.values,current.snapshot.end,current.snapshot.ids);
        }catch(e){if(pending)await pending.catch(()=>{});throw e;}
        if(stop!==null||loopPeriod){if(pending)await pending;break;}
      }
    }else{
      while(stop===null&&out.length<maxTokens&&pos<context){
        abort?.throwIfAborted();
        const n=Math.min(burstLimit(),maxTokens-out.length,context-pos);
        const task=decode([out.at(-1)],n);
        accept(await task);pos+=n;
        if(loopPeriod)break;
        if(task.snapshot&&stop===null&&out.length<maxTokens)stream.observe(task.snapshot.values,task.snapshot.end,task.snapshot.ids);
      }
    }
    }finally{
      if(stream){
        stream.close();
        expertCache.refresh=stream.stats;
        expertCache.uploadBytes+=stream.stats.uploadBytes;
        expertCache.readBytes+=stream.stats.readBytes;
      }
    }
    const now=performance.now();
    if(checkpoint&&!abort?.aborted)prefix=tokens.slice(0,checkpoint);
    return {text,...(loopPeriod?{loopPeriod}:{}),...(pool?{expertCache}:{}),promptTokenCount:tokens.length,reusedTokens,burstSize:burst,totalMs:now-start,decodeMs:first===null?0:now-first,tokenIds:out,tokenCount:out.length,firstTokenMs:first===null?null:first-start,
      tokensPerSecond:first===null?0:1000*Math.max(0,out.length-1)/(now-first),
      stopReason:paragraphRepeat?"repeated_paragraph":stop!==null?"eos":out.length>=maxTokens?"length":"context",lastStopTokenId:paragraphRepeat?null:stop};
  }
  // Experimental only. Replay a short greedy chain, alternating whole
  // passes and timestamped sections. Never run this inside generate().
  async function profileDecode(prompt){
    const sample=await generate(prompt,1);
    const pos=sample.promptTokenCount, count=10;
    if(!sample.tokenCount||pos+count>context)throw Error("Invalid profile prompt");
    // Assemble only after expert dispatches have been spliced into the graph.
    const groups=moe?[]:stages.slice();
    if(moe){
      for(const cmd of body){
        const name=cmd.key.startsWith("expert")?cmd.key:
          cmd.key.startsWith("ggml8")?"q8":cmd.key;
        if(groups.at(-1)?.[0]!==name)groups.push([name,[]]);
        groups.at(-1)[1].push(cmd);
      }
    }
    groups.push(["headArgmax",last]);
    const num=groups.length*2;
    if(num>4096)throw Error("Too many GPU profile stages");
    const querySet=device.createQuerySet({type:"timestamp",count:num});
    const result=device.createBuffer({size:num*8,usage:usage.QUERY_RESOLVE|usage.COPY_SRC});
    const mapped=device.createBuffer({size:num*8,usage:usage.MAP_READ|usage.COPY_DST});
    const samples=[];
    packet[0]=pos;packet[1]=0;packet[2]=sample.tokenIds[0];
    queue.writeBuffer(state,0,packet);
    try{
      for(let j=0;j<count;j++){
        const parts=j%2?groups:[["whole",[...body,...last]]];
        const encoder=device.createCommandEncoder();
        parts.forEach(([,commands],i)=>{
          const pass=encoder.beginComputePass({timestampWrites:{querySet,beginningOfPassWriteIndex:i*2,endOfPassWriteIndex:i*2+1}});
          encode(pass,commands,pos+j);
          pass.end();
        });
        const bytes=parts.length*16;
        encoder.resolveQuerySet(querySet,0,parts.length*2,result,0);
        encoder.copyBufferToBuffer(result,0,mapped,0,bytes);
        queue.submit([encoder.finish()]);
        await mapped.mapAsync(GPUMapMode.READ,0,bytes);
        const t=new BigUint64Array(mapped.getMappedRange(0,bytes));
        const times={};
        parts.forEach(([key],i)=>{times[key]=(times[key]??0)+Number(t[2*i+1]-t[2*i])/1e6;});
        mapped.unmap();samples.push(times);
      }
      return samples;
    }finally{querySet.destroy();mapped.destroy();result.destroy();}
  }
  // Optional post-run audit. Never called by the decode or prefill loops.
  async function depthCount(){
    const enc=device.createCommandEncoder();
    enc.copyBufferToBuffer(routeState,12,stage,0,16);
    queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ,0,16);
    try{
      const [total,,,prefill]=new Uint32Array(stage.getMappedRange(0,16));
      return {total,prefill,decode:total-prefill};
    }finally{stage.unmap();}
  }
  return {device,tokenizer,generate,meta,reset:()=>{prefix=[];},depthCount:depth?depthCount:undefined,profileDecode:options.profileStages?profileDecode:undefined,dispose:()=>{pool?.clear();device.destroy();},
    diagnostics:{...(pool?{expertPool:poolBudget,tuning}:{}),stream:stream?.stats,format:model.format,ffWidth:ff,ffWidths:[...ffn.keys()],width,layers,heads,kv,tied,
      headSize:c.dk,rotaryDimensions:c.rotary,ropeLayout:c.decoder?.adjacent?"adjacent":"split",qkNorm:c.decoder?.normalized??true,
      recurrentLayers:c.plan?.layers.filter(l=>l.recurrent).length,payloadBytes:model.size,bytes:bytes+stageBytes*stagesOut.length,codecs:[...codecs],adapterCount,dispatches:body.length+last.length,burst,context,batchSize}};
}
