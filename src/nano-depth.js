import {kernel} from "./nano-mixed-kernels.js";

// Q4_0 rows (including non-1024-aligned FFNs) and tied input/output weights.
export function q4Rows(embed=false){
  return kernel(embed?"W:u P:u S:u Y:w":"W:u P:u X:f Y:w",embed?`
    let id=S[2u+S[1]];
    if(id<P[0]||id-P[0]>=P[1]||i>=P[2]){return;}
    Y[i]=weight((id-P[0])*P[2]+i);`:`
    if(h>=P[1]){return;}
    var dot=0.;
    for(var j=l;j<P[2];j+=128u){dot+=weight(h*P[2]+j)*X[j];}
    let value=sum128(dot,l);
    if(l==0u){Y[P[0]+h]=value;}`,`
    fn weight(j:u32)->f32{
      let off=(j/32u)*18u;
      let d=unpack2x16float(W[off/4u])[(off/2u)%2u];
      let b=off+2u+j%16u;
      let code=(W[b/4u]>>((b%4u)*8u+(j/16u%2u)*4u))&15u;
      return (f32(code)-8.)*d;
    }`);
}

// R = compact slot, zero, global RoPE position, admitted count, last window.
// Only the variable-length attention grid needs an indirect dispatch.
// A uniform branch skips computations before any weight or cache loads.
export function guarded(code){
  const binding=code.match(/@binding\(/g).length;
  const entry="let h=g.x+32768u*g.y;";
  if(!code.includes(entry))throw Error("Unsupported conditional kernel");
  return `@group(0) @binding(${binding}) var<uniform> route:array<vec4u,2>;\n`+
    code.replace(entry,"if(route[1].y==0u){return;}"+entry);
}
export function depthKernels(heads){
  return {
    depthGate:kernel("X:f W:f S:u R:uw Args:uw Saved:w",`
      let pos=S[0]+S[1];let n=arrayLength(&X);
      var dot=0.;var sq=0.;
      for(var j=l;j<n;j+=128u){
        let v=X[j];dot+=v*W[j];sq+=v*v;Saved[j]=v;
      }
      let score=sum128(dot,l)*inverseSqrt(sum128(sq,l)/f32(n)+0.000001)+W[n];
      let window=(pos+1u)/5u;
      if(l==0u){
        let enabled=select(0u,1u,window>R[4] && score>W[n+1u]);
        R[5]=enabled;
        R[6]+=enabled*S[34];
        let slot=R[3];
        if(enabled!=0u){R[0]=slot;R[2]=pos;R[3]=slot+1u;R[4]=window;}
        let count=(slot+1u)*${heads}u;
        Args[0]=enabled*min(count,32768u);
        Args[1]=(count+32767u)/32768u;
        Args[2]=1u;
      }`),
    depthMix:kernel("X:w Saved:f W:f",`
      let n=arrayLength(&X);
      if(i<n){X[i]=Saved[i]+W[n+2u]*(X[i]-Saved[i]);}`)
  };
}
