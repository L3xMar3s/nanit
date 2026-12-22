// Generate a distinct WGSL pipeline per stored codec, once per device.
// The hot matvec has no dynamic codec switch. Only the single embedding row
// needs a runtime selector. All offsets are in u32 words.
export const codecNames=["paired","binary","q2","q3","q4","q5","q6","q8","fp16","binary12","ggml4"];
function decode(id){
  if(id===8)return "return unpack2x16float(W[o+i/2u])[i%2u];";
  if(id===9)return `
    let t=i/16u;let s=t%32u;let p=t/32u;
    let code=((W[o+p]>>s)&1u)|(((W[o+p+2u]>>s)&1u)<<1u)|(((W[o+p+4u]>>s)&1u)<<2u);
    let r=(i/4u)%4u;let c=i%4u;let cut=code&3u;
    let axis=select(r,c,code>=4u);
    if(axis==cut){return 0.;}
    let bit=t*12u+select((r-u32(r>cut))*4u+c,r*3u+c-u32(c>cut),code>=4u);
    let mag=unpack2x16float(W[o+6u+i/256u])[(i/128u)%2u];
    return select(-mag,mag,((W[o+10u+bit/32u]>>(bit%32u))&1u)!=0u);`;
  if(id===10)return `
    let h=(i/32u)*9u;let j=i%32u;
    let scale=unpack2x16float(W[o+h/2u])[h%2u];
    let b=h*2u+2u+j%16u;
    let v=(W[o+b/4u]>>((b%4u)*8u+(j/16u)*4u))&15u;
    return (f32(v)-8.)*scale;`;
  const bits=id===0 ? 0.5 : id===7 ? 8 : id;
  const code=id===4||id===7
    ?`(W[b+1u+j/${32/bits}u]>>((j%${32/bits}u)*${bits}u))&${2**bits-1}u`
    :Array.from({length:Math.ceil(bits)},(_,k)=>`(((W[b+${1+k*4}u+j/32u]>>(j%32u))&1u)<<${k}u)`).join("|");
  return `let b=o+(i/128u)*${1+bits*4}u;let j=(i%128u)${id===0?"/2u":""};
    let params=unpack2x16float(W[b]);let v=${code};
    return params.x*f32(v)+params.y;`;
}

export const reduction=`
var<workgroup> scratch:array<f32,128>;
fn sum128(v:f32,l:u32)->f32{
  scratch[l]=v;workgroupBarrier();
  for(var d=64u;d>0u;d>>=1u){
    if(l<d){scratch[l]+=scratch[l+d];}workgroupBarrier();
  }
  let result=scratch[0];workgroupBarrier();return result;
}
fn sigmoid(x:f32)->f32{return 1./(1.+exp(-x));}
`;

export function kernel(types,body,extra="",lanes=128){
  const vars=types.split(" ").map((spec,i)=>{
    const [name,kind]=spec.split(":");
    const type=kind==="v4"?"vec4f":kind.includes("u")?"u32":"f32";
    return `@group(0) @binding(${i}) var<storage,${kind.includes("w")?"read_write":"read"}> ${name}:array<${type}>;`;
  });
  return vars.join("\n")+(lanes===128?reduction:"")+extra+`
  @compute @workgroup_size(${lanes})
  fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
    let h=g.x+32768u*g.y;let i=h*${lanes}u+l;
    ${body}
  }`;
}
export function matvec(id){
  return kernel("W:u D:u X:f P:w",`
    if(h>=D[0]){return;}
    let groupId=D[2u+h*2u];let o=D[3u+h*2u];
    let col=(groupId%D[1])*1024u;
    var total=0.;
    for(var k=0u;k<1024u;k+=128u){
      total+=X[col+k+l]*weight(o,k+l);
    }
    // Same pairwise sum order as sum128, with two shared-memory barriers.
    scratch[l]=total;workgroupBarrier();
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
      P[groupId]=(a+b)+(c+d);
    }`,
    `fn weight(o:u32,i:u32)->f32{${decode(id)}}`);
}
// One workgroup handles a whole row. All lanes select the same codec for
// each stripe, so 128-weight precision changes need no extra dispatches.
export function row128(embedding=false){
  const cases=codecNames.slice(0,9).map((_,id)=>`case ${id}u:{${decode(id)}}`).join("\n");
  const read=`fn weight(o:u32,i:u32,id:u32)->f32{switch id {${cases} default:{return 0.;}}}`;
  if(embedding)return kernel("W:u D:u S:u X:w",`
    let row=S[2u+S[1]];
    if(row<D[0]||row-D[0]>=D[1]||h>=D[2]){return;}
    let e=D[3u+(row-D[0])*D[2]+h];
    X[i]=weight(e>>4u,l,e&15u);`,read);
  return kernel("W:u D:u X:f Y:w",`
    if(h>=D[1]){return;}
    var total=0.;
    for(var j=0u;j<D[2];j++){
      let e=D[3u+h*D[2]+j];
      total+=X[j*128u+l]*weight(e>>4u,l,e&15u);
    }
    let result=sum128(total,l);
    if(l==0u){Y[D[0]+h]=result;}`,read);
}

export function gather(){
  const cases=codecNames.map((_,id)=>`case ${id}u:{${decode(id)}}`).join("\n");
  return kernel("W:u D:u S:u X:w",`
    let groupId=S[2u+S[1]]*D[1]+h/8u;
    if(groupId<D[0]||groupId-D[0]>=arrayLength(&D)-2u){return;}
    let e=D[groupId-D[0]+2u];
    X[i]=weight(e>>4u,i%1024u,e&15u);`,
    `fn weight(o:u32,i:u32,id:u32)->f32{switch id {${cases} default:{return 0.;}}}`);
}
export const dense=kernel("W:f X:f Y:w",`
  var v=0.;let n=arrayLength(&X);
  for(var k=l;k<n;k+=128u){v+=W[h*n+k]*X[k];}
  let total=sum128(v,l);if(l==0u){Y[h]=total;}`);

export const lowRank=kernel("W:u X:f T:w M:u",`
  var v=0.;let n=arrayLength(&X);
  for(var k=l;k<n/2u;k+=128u){
    v+=dot(unpack2x16float(W[M[0]+h*(n/2u)+k]),vec2f(X[2u*k],X[2u*k+1u]));
  }
  let total=sum128(v,l);if(l==0u){T[h]=total;}`);

export function combine(lora){
  return kernel("P:f Y:w"+(lora?" W:u T:f M:u":""),`
    if(i>=arrayLength(&Y)){return;}
    let n=arrayLength(&P)/arrayLength(&Y);
    var v=0.;for(var j=0u;j<n;j++){v+=P[i*n+j];}
    ${lora?`for(var j=0u;j<M[1];j++){let k=i*M[1]+j;v+=T[j]*unpack2x16float(W[k/2u])[k%2u];}`:""}
    Y[i]=v;`);
}