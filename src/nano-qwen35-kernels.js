import {kernel} from "./nano-mixed-kernels.js";

export function hybridKernels({eps,dk,kv,heads,rotary,theta,groups,values,dim,conv,context,plain,decoder},fast=false,parallel=false,unrollAttention=false) {
  const offset=groups*dim;
  const scale=1/Math.sqrt(dk);
  // One state row per value component. The recurrent matrix stays on device.
  const norm=kernel("X:f W:f Y:w",`
    let n=arrayLength(&X);var v=0.;
    for(var j=l;j<n;j+=128u){v+=X[j]*X[j];}
    let s=inverseSqrt(sum128(v,l)/f32(n)+${eps});
    for(var j=l;j<n;j+=128u){Y[j]=X[j]*s*W[j];}`);
  const convolution=kernel("X:f W:f H:w Y:w",`
    let n=arrayLength(&Y);if(i>=n){return;}
    var v=X[i]*W[i*${conv}u+${conv-1}u];
    for(var j=0u;j<${conv-1}u;j++){
      v+=H[j*n+i]*W[i*${conv}u+j];
      H[j*n+i]=select(H[(j+1u)*n+i],X[i],j==${conv-2}u);
    }
    Y[i]=v*sigmoid(v);`);
  const l2=kernel("X:w",`
    let k=h*128u+l;
    let v=X[k];let s=inverseSqrt(sum128(v*v,l)+${eps});X[k]=v*s;`);
  // Stage each head's keys and queries once. All value components reuse
  // these vectors while updating disjoint columns of the recurrent state.
  const recurrent=parallel?parallelState(groups,offset):kernel("X:f A:f B:f Bias:f Decay:f H:w Y:w",`
    let q=(h%${groups}u)*128u;let k=q+${offset}u;
    ${fast?"queries[l]=X[q+l];keys[l]=X[k+l];workgroupBarrier();":""}
    let a=A[h]+Bias[h];let decay=exp(Decay[h]*(max(0.,a)+log(1.+exp(-abs(a)))));
    let base=h*16384u+l;
    var prediction=0.;
    for(var j=0u;j<128u;j++){
      prediction+=H[base+128u*j]*${fast?"keys[j]":"X[k+j]"};
    }
    let delta=(X[${2*offset}u+i]-prediction*decay)*sigmoid(B[h]);
    var v=0.;
    for(var j=0u;j<128u;j++){
      let p=base+128u*j;
      let next=H[p]*decay+${fast?"keys[j]":"X[k+j]"}*delta;
      H[p]=next;v+=next*${fast?"queries[j]":"X[q+j]"};
    }
    Y[i]=v*0.08838834764831845;`,
    fast?"var<workgroup> queries:array<f32,128>; var<workgroup> keys:array<f32,128>;":"");
  const gated=kernel("X:f Z:f W:f Y:w",`
    let v=X[i];let s=inverseSqrt(sum128(v*v,l)/128.+${eps});
    Y[i]=v*s*W[l]*Z[i]*sigmoid(Z[i]);`);

  // Compile out unused norm weights and select the GGUF pair layout once.
  const normQK=decoder?.normalized??true;
  const adjacent=decoder?.adjacent;
  const ropeBindings=normQK?"Wq:f Wk:f ":decoder?.factors?"Freq:f ":"";
  const makeRope=shadow=>kernel("Q:f K:f V:f "+ropeBindings+"S:u Out:w Cache:w",`
    let isQ=h<${heads}u;
    let d=${dk}u;let halfR=${rotary/2}u;
    let base=select((h-${heads}u)*d,h*d*${plain?1:2}u,isQ);
${normQK?`    var total=0.;
    for(var j=l;j<d;j+=128u){
      var val=0.;if(isQ){val=Q[base+j];}else{val=K[base+j];}
      total+=val*val;
    }
    let s=inverseSqrt(sum128(total,l)/f32(d)+${eps});
`:"let s=1.0;"}
    let pos=S[0]+S[1];let absolute=${shadow?"S[2]":"pos"};
    for(var j=l;j<d;j+=128u){
      let pair=${adjacent?"j^1u":`(j+halfR)%${rotary}u`};
      var v=0.;var b=0.;
      if(isQ){v=Q[base+j]${normQK?"*Wq[j]":""};b=Q[base+pair]${normQK?"*Wq[pair]":""};}
      else{v=K[base+j]${normQK?"*Wk[j]":""};b=K[base+pair]${normQK?"*Wk[pair]":""};}
      if(j<${rotary}u){
        let freqIndex=${adjacent?"j/2u":"j%halfR"};
        let a=f32(absolute)*pow(f32(${theta}),-f32(freqIndex)/f32(halfR))${decoder?.factors?"/Freq[freqIndex]":""};
        v=v*cos(a)+select(b,-b,${adjacent?"j%2u==0u":"j<halfR"})*sin(a);
      }
      if(isQ){Out[h*d+j]=v*s;}
      else{
        let at=pos*${kv*dk*2}u+base+j;
        Cache[at]=v*s;Cache[at+${kv*dk}u]=V[base+j];
      }
    }`);
  const scores=kernel("Q:f Cache:f T:w S:u",`
    if(h>=(S[0]+S[1]+1u)*${heads}u){return;}
    let head=h%${heads}u;let t=h/${heads}u;
    let k=t*${2*kv*dk}u+(head/${heads/kv}u)*${dk}u;
    var v=0.;for(var j=l;j<${dk}u;j+=128u){v+=Q[head*${dk}u+j]*Cache[k+j];}
    let result=sum128(v,l);if(l==0u){T[h]=result*${scale};}`);
  const local=fast&&context<=2048;
  // Issue independent KV reads together, then accumulate in token order.
  const prob=t=>local?`probs[${t}]`:`T[(${t})*${heads}u+h]`;
  const value=t=>`Cache[(${t})*${2*kv*dk}u+p]`;
  const lanes=Array.from({length:8},(_,i)=>i);
  const blocks=unrollAttention?`
    for(;t+8u<=n;t+=8u){
      ${lanes.map(i=>`let a${i}=${prob("t+"+i+"u")};let b${i}=${value("t+"+i+"u")};`).join("\n")}
      ${lanes.map(i=>`v+=a${i}*b${i};`).join("\n")}
    }`:"";
  const attention=kernel((local?"T:f":"T:w")+(plain?" Cache:f S:u Y:w":" Cache:f Q:f S:u Y:w"),`
    let n=S[0]+S[1]+1u;var mx=-3.4e38;
    for(var j=l;j<n;j+=128u){mx=max(mx,T[j*${heads}u+h]);}
    scratch[l]=mx;workgroupBarrier();
    for(var d=64u;d>0u;d>>=1u){
      if(l<d){scratch[l]=max(scratch[l],scratch[l+d]);}workgroupBarrier();
    }
    mx=scratch[0];workgroupBarrier();
    var denom=0.;
    for(var j=l;j<n;j+=128u){
      let at=j*${heads}u+h;let a=exp(T[at]-mx);${local?"probs[j]":"T[at]"}=a;denom+=a;
    }
    ${local?"":"storageBarrier();"}
    let z=sum128(denom,l);
    for(var j=l;j<${dk}u;j+=128u){
      var v=0.;
      let p=${kv*dk}u+(h/${heads/kv}u)*${dk}u+j;
      var t=0u;
      ${blocks}
      for(;t<n;t++){v+=${prob("t")}*${value("t")};}
      Y[h*${dk}u+j]=v/z${plain?"":"*sigmoid(Q[(h*2u+1u)*"+dk+"u+j])"};
    }`,local?`var<workgroup> probs:array<f32,${context}>;`:"");
  const reduce=final=>kernel(final?"X:f I:u S:uw":"X:f Y:w I:uw",`
    var best=-3.4e38;var id=0xffffffffu;
    for(var j=i;j<arrayLength(&X);j+=${final?128:128*128}u){
      let token=${final?"I[j]":"j"};
      if(X[j]>best||(X[j]==best&&token<id)){best=X[j];id=token;}
    }
    scratch[l]=best;indices[l]=id;workgroupBarrier();
    for(var d=64u;d>0u;d>>=1u){
      if(l<d){
        let b=scratch[l+d];let a=scratch[l];
        if(b>a||(b==a&&indices[l+d]<indices[l])){scratch[l]=b;indices[l]=indices[l+d];}
      }
      workgroupBarrier();
    }
    if(l==0u){${final?"S[3u+S[1]]=indices[0];S[1]+=1u;":"Y[h]=scratch[0];I[h]=indices[0];"}}`,
    "var<workgroup> indices:array<u32,128>;");
  return {norm,convolution,l2,recurrent,gated,rope:makeRope(false),shadowRope:makeRope(true),scores,attention,
    ...(fast?{residualNorm:kernel("X:w R:f W:f Y:w",`
      let n=arrayLength(&X);var v=0.;
      for(var j=l;j<n;j+=128u){let a=X[j]+R[j];X[j]=a;v+=a*a;}
      let s=inverseSqrt(sum128(v,l)/f32(n)+${eps});
      for(var j=l;j<n;j+=128u){Y[j]=X[j]*s*W[j];}`)}:{}),
    add:kernel("X:w Y:f","if(i<arrayLength(&X)){X[i]+=Y[i];}"),
    silu:kernel("X:w Y:f","if(i<arrayLength(&X)){X[i]*=sigmoid(X[i])*Y[i];}"),
    advance:kernel("S:uw","if(l==0u){S[1]+=1u;}"),
    reduce:reduce(false),finish:reduce(true)};
}

// Split the key dimension over eight stripes per value head. The recurrent
// state is private to the graph, so keep each 16-column tile contiguous.
function parallelState(groups,offset){
  const each=fn=>Array.from({length:16},(_,j)=>fn(j)).join("\n");
  return kernel("X:f A:f B:f Bias:f Decay:f H:w Y:w",`
    let head=h/8u;
    let lane=l%16u;
    let key=l/16u;
    let idx=h*16u+lane;
    let q=(head%${groups}u)*128u+key;
    let k=q+${offset}u;
    let p=h*2048u+l;
    var pred=0.;
    ${each(j=>`let old${j}=H[p+${j*128}u];pred+=old${j}*X[k+${j*8}u];`)}
    scratch[l]=pred;workgroupBarrier();
    if(l<16u){
      let a=A[head]+Bias[head];
      let decay=exp(Decay[head]*(max(0.,a)+log(1.+exp(-abs(a)))));
      let sum=${Array.from({length:8},(_,j)=>"scratch[l+"+(j*16)+"u]").join("+")};
      params[l]=vec2f(decay,(X[${2*offset}u+idx]-sum*decay)*sigmoid(B[head]));
    }
    workgroupBarrier();
    let pair=params[lane];
    var v=0.;
    ${each(j=>`{
      let next=old${j}*pair.x+X[k+${j*8}u]*pair.y;
      H[p+${j*128}u]=next;v+=next*X[q+${j*8}u];
    }`)}
    scratch[l]=v;workgroupBarrier();
    if(l<16u){
      Y[idx]=(${Array.from({length:8},(_,j)=>"scratch[l+"+(j*16)+"u]").join("+")})*0.08838834764831845;
    }`, "var<workgroup> params:array<vec2f,16>;");
}
