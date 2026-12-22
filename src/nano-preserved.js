import {kernel} from "./nano-mixed-kernels.js";

// Byte offsets matter here. Adjacent Q4_0 and Q6_K blocks need not be
// u32 aligned. Keep the original f16 multipliers and signed integer codes.
const helpers=`
  fn byteAt(b:u32)->u32{return (W[b/4u]>>((b%4u)*8u))&255u;}
  fn signedAt(b:u32)->f32{return f32(i32(byteAt(b)^128u)-128);}
  fn halfAt(b:u32)->f32{return unpack2x16float(W[b/4u])[(b/2u)%2u];}
`;

const scalar={
  0:"return bitcast<f32>(W[j]);",
  1:"return halfAt(2u*j);",
  30:"return bitcast<f32>(((W[j/2u]>>(j%2u*16u))&65535u)<<16u);",
  2:`let b=j/32u*18u;
     return (f32((byteAt(b+2u+j%16u)>>(j/16u%2u*4u))&15u)-8.)*halfAt(b);`,
  3:`let b=j/32u*20u;
     return f32((byteAt(b+4u+j%16u)>>(j/16u%2u*4u))&15u)*halfAt(b)+halfAt(b+2u);`,
  8:`let b=j/32u*34u;
     return signedAt(b+2u+j%32u)*halfAt(b);`,
  12:`let b=j/256u*144u;
     let g=j/32u%8u;
     let s=byteAt(b+4u+g%4u);
     let m=byteAt(b+8u+g%4u);
     let sm=byteAt(b+12u+g%4u);
     let scale=select(s&63u,(sm&15u)|((s>>6u)<<4u),g>=4u);
     let bias=select(m&63u,(sm>>4u)|((m>>6u)<<4u),g>=4u);
     let q=(byteAt(b+16u+g/2u*32u+j%32u)>>(g%2u*4u))&15u;
     return halfAt(b)*f32(scale)*f32(q)-halfAt(b+2u)*f32(bias);`,
  13:`let b=j/256u*176u;
     let g=j/32u%8u;
     let s=byteAt(b+4u+g%4u);
     let m=byteAt(b+8u+g%4u);
     let sm=byteAt(b+12u+g%4u);
     let scale=select(s&63u,(sm&15u)|((s>>6u)<<4u),g>=4u);
     let bias=select(m&63u,(sm>>4u)|((m>>6u)<<4u),g>=4u);
     let lo=(byteAt(b+48u+g/2u*32u+j%32u)>>(g%2u*4u))&15u;
     let hi=(byteAt(b+16u+j%32u)>>g)&1u;
     return halfAt(b)*f32(scale)*f32(lo+16u*hi)-halfAt(b+2u)*f32(bias);`,
  14:`let b=j/256u*210u;
     let g=j/32u%4u;
     let lo=(byteAt(b+j/128u%2u*64u+g%2u*32u+j%32u)>>(g/2u*4u))&15u;
     let hi=(byteAt(b+128u+j/128u%2u*32u+j%32u)>>(g*2u))&3u;
     return halfAt(b+208u)*signedAt(b+192u+j/16u%16u)*(f32(lo+16u*hi)-32.);`
};

export function expertDecoder(codec){
  if(!scalar[codec])throw Error("Unsupported expert codec "+codec);
  return helpers+`fn weight(j:u32)->f32{${scalar[codec]}}`;
}

export function preservedRows(codec,embed=false){
  if(!scalar[codec])throw Error("Unsupported source codec "+codec);
  const functions=helpers+`fn weight(j:u32)->f32{${scalar[codec]}}`;
  if(embed)return kernel("W:u P:u S:u Y:w",`
    let id=S[2u+S[1]];
    if(id<P[0]||id-P[0]>=P[1]||i>=P[2]){return;}
    Y[i]=weight((id-P[0])*P[2]+i);`,functions);
  // One group per row. Share the Q4 scale across eight products and the
  // Q6 high bits across the four 32-element planes of each half-block.
  const body=codec===2?`
    for(var k=l;k<P[2]/8u;k+=128u){
      let b=(h*(P[2]/32u)+k/4u)*18u;
      let off=b+2u+k%4u*4u;
      var bits=W[off/4u];
      if(off%4u!=0u){bits=(bits>>16u)|(W[off/4u+1u]<<16u);}
      let bytes=vec4u(bits)>>vec4u(0,8,16,24);
      let j=${wide?"k*2u":"k/4u*8u+k%4u"};
      total+=halfAt(b)*(dot(vec4f(bytes&vec4u(15))-vec4f(8.),X[j])+
        dot(vec4f((bytes>>vec4u(4))&vec4u(15))-vec4f(8.),X[j+4u]));
    }`:codec===14?`
    for(var k=l;k<P[2]/4u;k+=128u){
      let j=k/32u*128u+k%32u;
      let b=(h*(P[2]/256u)+j/256u)*210u;
      let a=b+k/32u%2u*64u+k%32u;
      let u=byteAt(a);let v=byteAt(a+32u);
      let hi=byteAt(b+128u+k%64u);
      let q=vec4u(u&15u,v&15u,u>>4u,v>>4u)|(((vec4u(hi)>>vec4u(0,2,4,6))&vec4u(3))<<vec4u(4));
      let s=b+192u+j/16u%16u;
      let scales=vec4f(signedAt(s),signedAt(s+2u),signedAt(s+4u),signedAt(s+6u));
      total+=halfAt(b+208u)*dot((vec4f(q)-vec4f(32.))*scales,vec4f(X[j],X[j+32u],X[j+64u],X[j+96u]));
    }`:`for(var j=l;j<P[2];j+=128u){total+=weight(h*P[2]+j)*X[j];}`;
  return kernel(codec===2?"W:u P:u X:v4 Y:w":"W:u P:u X:f Y:w",`
    if(h>=P[1]){return;}
    var total=0.;
    ${body}
    let value=sum128(total,l);
    if(l==0u){Y[P[0]+h]=value;}`,functions);
}

// Separate Q4 codes and scales once at load. Retain the GGML order within
// a block, including negative scales. Two blocks always cover whole words.
// Move two Q4_0 blocks (9 words) directly into mapped GPU storage.
// Write the eight payload words contiguously, with FP16 scales at the end.
export function packIntoQ4(src,dst){
  if(src.length%9||dst.length!==src.length)throw Error("Invalid Q4_0 upload");
  let h=src.length/9*8;
  for(let i=0,j=0;i<src.length;i+=9,j+=8){
    const a=src[i],b=src[i+1],c=src[i+2],d=src[i+3],e=src[i+4];
    dst[j]=(a>>>16)|(b<<16);
    dst[j+1]=(b>>>16)|(c<<16);
    dst[j+2]=(c>>>16)|(d<<16);
    dst[j+3]=(d>>>16)|(e<<16);
    dst[j+4]=src[i+5];dst[j+5]=src[i+6];dst[j+6]=src[i+7];dst[j+7]=src[i+8];
    dst[h++]=(a&65535)|(e&0xffff0000);
  }
}

export function alignQ4(data,codec){
  const blocks=data.length*2/(codec===2?9:10);
  if(!Number.isInteger(blocks)||(codec===2&&blocks%2))throw Error("Expected paired Q4 blocks");
  const headers=new Uint32Array(data.length-blocks*4);
  if(codec===2){
    for(let i=0,j=0;i<blocks/2;i++,j+=9){
      headers[i]=(data[j]&65535)|(data[j+4]&0xffff0000);
      for(let k=0;k<4;k++)data[i*8+k]=(data[j+k]>>>16)|(data[j+k+1]<<16);
      for(let k=0;k<4;k++)data[i*8+k+4]=data[j+k+5];
    }
  }else{
    for(let i=0;i<blocks;i++){
      headers[i]=data[i*5];
      for(let k=0;k<4;k++)data[i*4+k]=data[i*5+k+1];
    }
  }
  data.set(headers,blocks*4);
  return data;
}

// Each lane reuses two vec4 inputs across eight output rows. Only the
// matvec uses 64 lanes. Embedding gather keeps the standard 128 lanes.
export function alignedRows(codec,embed=false,finishInRegisters=false){
  const wide=codec===13||codec===14;
  const scale=codec===14?
    "let d=bitcast<f32>(W[P[1]*(P[2]/4u)+at/2u]);":
    "let m=P[1]*(P[2]/4u)+at/4u*2u;let d=bitcast<f32>(W[m]);let bias=bitcast<f32>(W[m+1u]);";
  if(embed&&wide)return kernel("W:u P:u S:u Y:w",`
    let id=S[2u+S[1]];
    if(id<P[0]||id-P[0]>=P[1]||i>=P[2]){return;}
    let at=(id-P[0])*(P[2]/8u)+i/8u;
    ${scale}
    let q=f32((W[at*2u+i%8u/4u]>>(i%4u*8u))&255u);
    Y[i]=${codec===14?"(q-32.)*d":"q*d-bias"};`);
  const params=codec===2?
    "let d=unpack2x16float(W[P[1]*(P[2]/8u)+at/8u])[(at/4u)%2u];":
    "let dm=unpack2x16float(W[P[1]*(P[2]/8u)+at/4u]);";
  if(embed)return kernel("W:u P:u S:u Y:w",`
    let id=S[2u+S[1]];
    if(id<P[0]||id-P[0]>=P[1]||i>=P[2]){return;}
    let at=(id-P[0])*(P[2]/8u)+i/32u*4u+i%16u/4u;
    ${params}
    let q=f32((W[at]>>(i%4u*8u+(i/16u%2u)*4u))&15u);
    Y[i]=${codec===2?"(q-8.)*d":"q*dm.x+dm.y"};`);
  return kernel("W:u P:u X:v4 Y:w",`
    let row=h*8u;
    if(row>=P[1]){return;}
    let n=P[2]/8u;
    var sums=vec4f(0.);var high=vec4f(0.);
    for(var k=l;k<n;k+=64u){
      let j=${wide?"k*2u":"k/4u*8u+k%4u"};
      let a=X[j];let b=X[j+${wide?1:4}u];
      ${Array.from({length:8},(_,r)=>`{
        let at=min(row+${r}u,P[1]-1u)*n+k;
        ${wide?`${scale}
        let x=vec4f((vec4u(W[at*2u])>>vec4u(0,8,16,24))&vec4u(255));
        let y=vec4f((vec4u(W[at*2u+1u])>>vec4u(0,8,16,24))&vec4u(255));
        ${r<4?"sums":"high"}[${r%4}]+=${codec===14?"d*(dot(x-vec4f(32.),a)+dot(y-vec4f(32.),b))":"dot(x*d-vec4f(bias),a)+dot(y*d-vec4f(bias),b)"};`:`${params}
        let bytes=vec4u(W[at])>>vec4u(0,8,16,24);
        let x=vec4f(bytes&vec4u(15));
        let y=vec4f((bytes>>vec4u(4))&vec4u(15));
        ${r<4?"sums":"high"}[${r%4}]+=${codec===2?"d*(dot(x-vec4f(8.),a)+dot(y-vec4f(8.),b))":"dot(x*dm.x+vec4f(dm.y),a)+dot(y*dm.x+vec4f(dm.y),b)"};`}
      }`).join("\n")}
    }
    parts[l]=sums;upper[l]=high;workgroupBarrier();
    for(var stride=32u;stride>${finishInRegisters?3:0}u;stride>>=1u){
      if(l<stride){parts[l]+=parts[l+stride];upper[l]+=upper[l+stride];}
      workgroupBarrier();
    }
    ${finishInRegisters?`
    if(l<8u&&row+l<P[1]){
      let j=l%4u;
      let a=select(parts[0][j],upper[0][j],l>=4u);
      let b=select(parts[1][j],upper[1][j],l>=4u);
      let c=select(parts[2][j],upper[2][j],l>=4u);
      let d=select(parts[3][j],upper[3][j],l>=4u);
      Y[P[0]+row+l]=(a+c)+(b+d);
    }`:`if(l<8u&&row+l<P[1]){Y[P[0]+row+l]=select(parts[0][l%4u],upper[0][l%4u],l>=4u);}`}`,
    "var<workgroup> upper:array<vec4f,64>;var<workgroup> parts:array<vec4f,64>;",64);
}

// Expand the split bit planes once into unsigned bytes, with one FP32
// multiplier per 16 weights (Q6) or multiplier + bias per 32 (Q5).
// Products of half scales and small integers are exact in FP32.
export function alignK(data,codec){
  const q6=codec===14, stride=q6?210:176;
  const blocks=data.byteLength/stride;
  if(!Number.isInteger(blocks))throw Error("Invalid K block length");
  const out=new Uint32Array(blocks*80),f=new Float32Array(out.buffer);
  const bytes=new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
  const half=new Uint16Array(data.buffer,data.byteOffset,data.byteLength/2);
  const fp=i=>(i&32768?-1:1)*((i&1023)+(i&31744?1024:0))*2**(Math.max(1,(i>>10)&31)-25);
  for(let b=0;b<blocks;b++){
    const off=b*stride,meta=blocks*64+b*16;
    if(q6){
      const d=fp(half[off/2+104]);
      for(let j=0;j<16;j++)f[meta+j]=d*((bytes[off+192+j]<<24)>>24);
      for(let z=0;z<2;z++){
        const a=off+z*64;
        for(let j=0;j<8;j++){
          const idx=(a>>1)+j*2, dst=b*64+z*32+j;
          const u=half[idx]|(half[idx+1]<<16);
          const v=half[idx+16]|(half[idx+17]<<16);
          const hi=half[idx+64-z*16]|(half[idx+65-z*16]<<16);
          out[dst]=(u&0x0f0f0f0f)|((hi<<4)&0x30303030);
          out[dst+8]=(v&0x0f0f0f0f)|((hi<<2)&0x30303030);
          out[dst+16]=((u>>>4)&0x0f0f0f0f)|(hi&0x30303030);
          out[dst+24]=((v>>>4)&0x0f0f0f0f)|((hi>>>2)&0x30303030);
        }
      }
    }else{
      const d=fp(half[off/2]),m=fp(half[off/2+1]);
      for(let g=0;g<8;g++){
        const s=bytes[off+4+g%4],t=bytes[off+8+g%4],sm=bytes[off+12+g%4];
        f[meta+g*2]=d*(g<4?s&63:(sm&15)|((s>>6)<<4));
        f[meta+g*2+1]=m*(g<4?t&63:(sm>>4)|((t>>6)<<4));
        for(let j=0;j<8;j++){
          const lo=data[b*44+12+(g>>1)*8+j]>>>((g&1)*4);
          const hi=data[b*44+4+j]>>>g;
          out[b*64+g*8+j]=(lo&0x0f0f0f0f)|((hi<<4)&0x10101010);
        }
      }
    }
  }
  return out;
}
