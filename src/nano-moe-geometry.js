import {kernel} from "./nano-mixed-kernels.js";

const probes=32;
export function geometryShaders({total,active,width}){
  const n=total+"u",d=width+"u",k=active+"u";
  // Compare by global ID on ties, just like the resident router.
  return {
    geoProbe:kernel("W:f Y:w",`
      if(h>=${n}*32u){return;}
      var v=0.;
      let row=h%${n};
      for(var j=l;j<${d};j+=128u){
        var z=(h/${n}+1u)*0x9e3779b9u+j;
        z=(z^(z>>16u))*0x7feb352du;
        z=(z^(z>>15u))*0x846ca68bu;
        v+=select(-1.,1.,(z&0x80000000u)!=0u)*W[row*${d}+j];
      }
      let s=sum128(v,l);
      if(l==0u){Y[h]=s;}`),
    geoSave:kernel("X:f S:f H:w",`
      if(i<${d}){H[i]=X[i];}
      if(i<${n}){H[${d}+i]=S[i];}`),
    geoBoundary:kernel("X:f S:f H:f B:w",`
      var v=0.;
      for(var j=l;j<${d};j+=128u){let a=X[j]-H[j];v+=a*a;}
      // Projected scale estimate, not a guarantee about the next activation.
      let radius=sqrt(sum128(v,l)/f32(${d}));
      if(l==0u){B[0]=radius;}
      for(var j=l;j<${n};j+=128u){
        var rank=0u;
        for(var a=0u;a<${n};a++){
          if(S[a]>S[j]||(S[a]==S[j]&&a<j)){rank++;}
        }
        if(rank+1u==${k}){B[1]=f32(j);}
      }`),
    geoBounds:kernel("W:f S:f H:f B:f T:w",`
      let refId=min(u32(B[1]),${n}-1u);
      var norm=0.;var diff=0.;
      for(var j=l;j<${d};j+=128u){
        let w=W[h*${d}+j];let delta=w-W[refId*${d}+j];
        norm+=w*w;diff+=delta*delta;
      }
      let span=B[0]*sqrt(sum128(norm,l));
      let separation=sqrt(sum128(diff,l));
      if(l==0u){
        let distance=max(0.,S[refId]-S[h])/max(1e-12,separation);
        T[h]=S[h]-span;
        T[${n}+h]=S[h]+span;
        T[2u*${n}+h]=clamp(2.*S[h]-H[${d}+h],S[h]-span,S[h]+span);
        T[3u*${n}+h]=distance/max(B[0],1e-12);
      }`),
    geoPriority:kernel("S:f T:f B:f P:w",`
      if(i>=${n}){return;}
      var ahead=0u;
      for(var j=0u;j<${n};j++){
        if(T[j]>T[${n}+i]){ahead++;}
      }
      // A bound rules out a speculative load only inside the estimated ball.
      let cutoff=S[min(u32(B[1]),${n}-1u)];
      let forecast=T[2u*${n}+i];
      let proximity=1./(1.+T[3u*${n}+i]);
      let score=0.25*(S[i]-cutoff)+0.75*(forecast-cutoff);
      P[i]=select(-1.,sigmoid(score)*proximity,ahead<${k});
    `)
  };
}

// Apportion slots by effective support of the router on identical sign probes.
// Only exchange slots of the same byte size. Never exceed a binding limit.
export function distribute(plan,budget,limit,diversity){
  const slots=plan.banks.map(()=>budget.slots),groups=new Map();
  for(const b of plan.banks){
    const sizes=b.weights.map(t=>t.stride*t.dims[1]);
    const key=sizes.join(",");
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(b.index);
  }
  for(const group of groups.values()){
    const largest=Math.max(...plan.banks[group[0]].weights.map(t=>t.stride*t.dims[1]));
    const cap=Math.min(plan.total,Math.floor(limit/largest));
    const min=Math.max(plan.active,Math.floor(budget.slots*0.65));
    for(const i of group)slots[i]=min;
    for(let left=group.length*(budget.slots-min);left>0;left--){
      let best=-1;
      for(const i of group)if(slots[i]<cap&&(best<0||
        diversity[i]/(slots[i]+1)>diversity[best]/(slots[best]+1)))best=i;
      if(best<0)throw Error("Invalid geometric expert budget");
      slots[best]++;
    }
  }
  return slots;
}

export async function calibrate(device,plan,budget,limit,pipeline){
  const {total,banks,active}=plan,U=GPUBufferUsage;
  const stride=probes*total*4;
  if(stride*banks.length>device.limits.maxBufferSize)throw Error("MoE calibration exceeds device limits");
  const out=device.createBuffer({size:stride,usage:U.STORAGE|U.COPY_SRC});
  const read=device.createBuffer({size:stride*banks.length,usage:U.MAP_READ|U.COPY_DST});
  try{
    const enc=device.createCommandEncoder();
    for(const b of banks){
      const pass=enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:[b.routerW,out].map((buffer,binding)=>({binding,resource:{buffer}}))}));
      const count=probes*total;
      pass.dispatchWorkgroups(Math.min(32768,count),Math.ceil(count/32768));
      pass.end();
      enc.copyBufferToBuffer(out,0,read,b.index*stride,stride);
    }
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const logits=new Float32Array(read.getMappedRange());
    const diversity=banks.map(b=>{
      const freq=new Uint32Array(total),order=Array.from(freq.keys());
      for(let p=0;p<probes;p++){
        const start=(b.index*probes+p)*total;
        order.sort((i,j)=>logits[start+j]-logits[start+i]||i-j);
        for(let j=0;j<active;j++)freq[order[j]]++;
      }
      return (probes*active)**2/freq.reduce((a,v)=>a+v*v,0);
    });
    read.unmap();
    budget.layerSlots=distribute(plan,budget,limit,diversity);
    budget.diversity=diversity;
  }finally{read.destroy();out.destroy();}
}

// Never mask the live router. These values only prioritize future transfers.
export class GeometryPolicy{
  constructor(plan){
    this.geometry=true;
    this.layers=plan.banks.map(()=>({recent:new Float32Array(plan.total)}));
    this.reset();
  }
  reset(){
    this.stats={geometry:true,pretrained:false,updates:0,predictions:0,hits:0,actions:[0,0,0],
      evaluated:0,excluded:0,outsideTop:0,outsideHits:0,outsideChecked:0};
    for(const l of this.layers){l.prev=null;l.recent.fill(0);}
  }
  rank(bank,ids,top,logits,scores,decode,asyncMode,priority){
    const l=this.layers[bank.index];
    if(l.prev&&top.has(l.prev.prefetched))this.stats.hits++;
    l.prev={};
    for(let i=0;i<scores.length;i++){
      const p=priority[i];
      if(!Number.isFinite(p))throw Error("Non-finite geometric priority");
      this.stats.evaluated++;
      if(p<0)this.stats.excluded++;
      l.recent[i]=0.7*l.recent[i]+0.3*scores[i];
      scores[i]=p<0?0:p*(0.6+scores[i]+l.recent[i]);
    }
    return {action:0,best:-1};
  }
}
