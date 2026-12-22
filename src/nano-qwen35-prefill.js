import {kernel} from "./nano-mixed-kernels.js";

// Batch the existing WGSL without changing the order of its arithmetic.
// Only activations have a token stride. Weights, history and the KV cache
// are shared, and attention reads only slots up to the query's position.
export function prefillShaders(codes, capacity, width) {
  const layouts={
    q4Embed:["Y"], norm:["X","Y"], add:["X","Y"], silu:["X","Y"],
    convolution:["X","Y"], l2:["X"], recurrent:["X","A","B","Y"],
    route:["R","Id","Prob"],sharedMix:["X","D","G"],moeMix:["X","D","Prob"],
    expertGate:["X","Id","Y"],expertUp:["X","Id","Y"],expertDown:["X","Id","Y"],
    gated:["X","Z","Y"], rope:["Q","K","V","Out"],
    scores:["Q","T"], attention:["T","Q","Y"], dense:["X","Y"],
  };
  const out={};
  for(const [key,source] of Object.entries(codes)){
    const names=key==="attention"&&!source.includes(" Q:")?["T","Y"]:key.startsWith("ggml")?["X","Y"]:layouts[key];
    if(!names)continue;
    const serial=key==="convolution"||key==="recurrent";
    const entry="let h=g.x+32768u*g.y;";
    if(!source.includes(entry))throw Error("Missing WGSL entry for "+key);
    let code=source.replaceAll("S[1]","token");
    for(const name of names){
      const size="(arrayLength(&"+name+")/"+capacity+"u)";
      const access=new RegExp("\\b"+name+"\\[","g");
      if(!code.match(access))throw Error("Missing activation "+name+" in "+key);
      code=code.replaceAll("arrayLength(&"+name+")",size)
        .replace(access,name+"[token*"+size+"+");
    }
    if(serial){
      // A workgroup owns a disjoint slice of history for the whole chunk.
      const bind=code.match(/@binding\(/g).length;
      const start=code.indexOf(entry);
      const end=code.lastIndexOf("}");
      code=`@group(0) @binding(${bind}) var<uniform> batch:vec2u;\n`+
        code.slice(0,start)+"for(var token=0u;token<batch.y;token++){\n"+
        code.slice(start,end)+(key==="recurrent"?"workgroupBarrier();":"")+"}\n}";
    }else{
      // Adjacent workgroups consume the same weight rows for different tokens.
      code=code.replace(entry,"let token=g.x;let h=g.y+32768u*g.z;");
    }
    out["batch_"+key]=code;
  }
  out.batch_last=kernel("X:f Y:w S:uw",`
    let last=S[1]-1u;
    if(i<${width}u){Y[i]=X[last*${width}u+i];}`);
  out.batch_cursor=kernel("S:uw","if(l==0u){S[1]-=1u;}");
  return out;
}

// A workgroup dequantizes 64 output rows once per 32 tokens. Scratch
// is padded to the full tile. Only live rows enter attention and recurrence.
export function prefillRows(codec){
  const wide=codec===13||codec===14;
  const four=fn=>Array.from({length:4},(_,j)=>fn(j)).join("\n");
  const unpack={
    2:`let d=unpack2x16float(W[P[1]*blocks+at/8u])[(at/4u)%2u];`,
    3:`let dm=unpack2x16float(W[P[1]*blocks+at/4u]);`,
    13:`let m=P[1]*blocks*2u+at/4u*2u;
        let d=bitcast<f32>(W[m]);let bias=bitcast<f32>(W[m+1u]);`,
    14:`let d=bitcast<f32>(W[P[1]*blocks*2u+at/2u]);`
  }[codec];
  const apply=q=>({2:q+"-vec4f(8.)",3:q+"*dm.x+vec4f(dm.y)",13:q+"*d-vec4f(bias)",14:q+"-vec4f(32.)"})[codec];
  return kernel("W:u P:u X:v4 Y:w",`
    let blocks=P[2]/8u;
    let start=g.y*64u;
    let first=g.x*32u;
    let r=l%16u;
    let t=l/16u;
    var a=vec4f(0.);var b=vec4f(0.);var c=vec4f(0.);var dsum=vec4f(0.);
    for(var k=0u;k<blocks;k+=4u){
      Xs[l+128u]=X[(first+16u+l/8u)*blocks*2u+k*2u+l%8u];Xs[l]=X[(first+l/8u)*blocks*2u+k*2u+l%8u];
      for(var row=l/4u;row<64u;row+=32u){
        let at=min(start+row,P[1]-1u)*blocks+k+l%4u;
        ${unpack}
        ${wide?`let x=vec4f((vec4u(W[at*2u])>>vec4u(0,8,16,24))&vec4u(255));
          let y=vec4f((vec4u(W[at*2u+1u])>>vec4u(0,8,16,24))&vec4u(255));`:
          `let bytes=vec4u(W[at])>>vec4u(0,8,16,24);
          let x=vec4f(bytes&vec4u(15));let y=vec4f((bytes>>vec4u(4))&vec4u(15));`}
        let p=row*9u+l%4u*${wide?2:1}u;
        Ws[p]=${codec===2||codec===14?"d*":""}(${apply("x")});
        Ws[p+${wide?1:4}u]=${codec===2||codec===14?"d*":""}(${apply("y")});
      }
      workgroupBarrier();
      ${Array.from({length:8},(_,j)=>`{let j=${j}u;
        let u2=Xs[t*8u+128u+j];let v2=Xs[t*8u+192u+j];let u=Xs[t*8u+j];let v=Xs[t*8u+64u+j];
        ${four(i=>`{
          let w=Ws[(r+${i*16}u)*9u+j];
          a[${i}]+=dot(w,u);b[${i}]+=dot(w,v);c[${i}]+=dot(w,u2);dsum[${i}]+=dot(w,v2);
        }`)}
      }`).join("\n")}
      workgroupBarrier();
    }
    ${four(i=>`if(start+r+${i*16}u<P[1]){
      let at=(first+t)*P[3]+P[0]+start+r+${i*16}u;
      Y[at]=a[${i}];Y[at+8u*P[3]]=b[${i}];Y[at+16u*P[3]]=c[${i}];Y[at+24u*P[3]]=dsum[${i}];
    }`)}
  `,"var<workgroup> Xs:array<vec4f,256>;var<workgroup> Ws:array<vec4f,576>;");
}
