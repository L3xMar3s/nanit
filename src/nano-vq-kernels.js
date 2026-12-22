import {kernel} from "./nano-mixed-kernels.js";

// H is orthogonal. Rotating x / diagonal preserves the original dot
// product with H(weight * diagonal), before quantization.
export const rotate32=kernel("X:f D:f Y:w",`
  var v=X[i]*D[i];
  for(var d=1u;d<32u;d*=2u){
    scratch[l]=v;
    workgroupBarrier();
    v=scratch[l^d]+select(v,-v,(l&d)!=0u);
    workgroupBarrier();
  }
  Y[i]=v;`);

// Each lane reads four centroid IDs. A 7-bit stripe has 112 words
// of IDs, followed by the same four scale words as an 8-bit stripe.
export function vqRow(stripes,bits=8){
  const words=bits*16,mask=(1<<bits)-1;
  const ids=bits===8?"let ids=W[base+l];":`
    let bit=l*28u;
    let at=base+bit/32u;
    let shift=bit%32u;
    let ids=(W[at]>>shift)|select(W[at+1u]<<((32u-shift)&31u),0u,shift==0u);`;
  return kernel("W:u C:u M:u X:v4 Y:w",`
  if(h>=M[1]){return;}
  table[l]=C[l];${bits===8?"table[l+128u]=C[l+128u];":""}
  workgroupBarrier();
  var total=0.;
  ${Array.from({length:stripes},(_,s)=>`{
    let s=${s}u;
    let base=(h*${stripes}u+s)*${words+4}u;
    ${ids}
    let scale=unpack2x16float(W[base+${words}u+l/32u])[(l/16u)%2u];
    let a=vec4f(unpack2x16float(table[ids&${mask}u]),unpack2x16float(table[(ids>>${bits}u)&${mask}u]));
    let b=vec4f(unpack2x16float(table[(ids>>${2*bits}u)&${mask}u]),unpack2x16float(table[(ids>>${3*bits}u)&${mask}u]));
    let j=s*256u+l*2u;
    total+=scale*(dot(a,X[j])+dot(b,X[j+1u]));
  }`).join("\n")}
  ${rowReduction}`, "var<workgroup> table:array<u32,256>;");
}

const rowReduction=`
  scratch[l]=total;
  workgroupBarrier();
  if(l<16u){
    let a=(scratch[l]+scratch[l+64u])+(scratch[l+32u]+scratch[l+96u]);
    let b=(scratch[l+16u]+scratch[l+80u])+(scratch[l+48u]+scratch[l+112u]);
    scratch[l]=a+b;
  }
  workgroupBarrier();
  if(l==0u){
    let a=(scratch[0]+scratch[8])+(scratch[4]+scratch[12]);
    let b=(scratch[2]+scratch[10])+(scratch[6]+scratch[14]);
    let c=(scratch[1]+scratch[9])+(scratch[5]+scratch[13]);
    let d=(scratch[3]+scratch[11])+(scratch[7]+scratch[15]);
    Y[M[0]+h]=(a+b)+(c+d);
  }`;

// Scalar Q3 packs 8 weights per 24 bits. The final lookahead can only
// touch the first scale word, and its high bits are discarded.
export function q3Row(stripes){
  return kernel("W:u M:u X:v4 Y:w",`
    if(h>=M[1]){return;}
    let offset=(l*3u)/4u;
    let shift=((l*3u)%4u)*8u;
    let shifts=vec4u(0,3,6,9);
    var total=0.;
    ${Array.from({length:stripes},(_,s)=>`{
      let base=(h*${stripes}u+${s}u)*100u;
      let at=base+offset;
      let packed=(W[at]>>shift)|select(W[at+1u]<<((32u-shift)&31u),0u,shift==0u);
      let a=vec4f((vec4u(packed)>>shifts)&vec4u(7u))-vec4f(3.5);
      let b=vec4f((vec4u(packed>>12u)>>shifts)&vec4u(7u))-vec4f(3.5);
      let scale=unpack2x16float(W[base+96u+l/32u])[(l/16u)%2u]*0.59375;
      let j=${s*256}u+l*2u;
      total+=scale*(dot(a,X[j])+dot(b,X[j+1u]));
    }`).join("\n")}
    ${rowReduction}`);
}

export const vqEmbedding=kernel("W:u C:u M:u S:u Y:w",`
  let row=S[2u+S[1]];
  if(row<M[0]||row-M[0]>=M[1]){return;}
  let base=((row-M[0])*M[2]+h)*132u;
  let ids=W[base+l];
  let scale=unpack2x16float(W[base+128u+l/32u])[(l/16u)%2u];
  for(var k=0u;k<4u;k++){
    let pair=unpack2x16float(C[(ids>>(8u*k))&255u])*scale;
    Y[i*8u+2u*k]=pair.x;
    Y[i*8u+2u*k+1u]=pair.y;
  }`);
