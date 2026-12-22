// A4B128. The first 32 bytes also match AttentionParams.
struct Step { heads:u32, kvHeads:u32, dropped:u32, length:u32, capacity:u32, start:u32, token:u32, index:u32, ids:array<vec4<u32>,PROMPT_VECTORS> };
@group(0) @binding(0) var<uniform> step: Step;
const COMPACT_KV=false;
fn globalPosition(slot:u32)->u32 {
  if(COMPACT_KV){return slot+step.dropped;}
  return slot;
}
@group(0) @binding(1) var<storage,read> x: array<Activation>;
@group(0) @binding(2) var<storage,read> a: array<u32>;
@group(0) @binding(3) var<storage,read> b: array<u32>;
@group(0) @binding(4) var<storage,read> c: array<u32>;
@group(0) @binding(5) var<storage,read_write> y: array<Activation>;
@group(0) @binding(6) var<storage,read_write> keys: array<u32>;
@group(0) @binding(7) var<storage,read_write> vals: array<u32>;

fn activate(gate:f32,up:f32,gelu:bool)->f32{
  if(gelu){return 0.5*gate*(1.0+tanh(0.7978845608*(gate+0.044715*gate*gate*gate)))*up;}
  return gate/(1.0+exp(-gate))*up;
}

fn unpack(h:u32, w:u32, lane:u32) -> f32 {
  let value=(f32((w >> ((lane & 7u)*4u)) & 15u) - f32((h>>16u)&255u))*unpack2x16float(h).x;
  if(HALF){return quantizeToF16(value);}
  return value;
}
fn weight4(value:vec4<f32>)->vec4<f32>{
  if(HALF){return quantizeToF16(value);}
  return value;
}
@compute @workgroup_size(128)
fn embedding(@builtin(global_invocation_id) id:vec3<u32>) {
  let token = select(step.ids[id.z/4u][id.z%4u],step.token,id.z==0u);
  let i = (token*BLOCKS + id.x/128u)*17u;
  y[id.z*H+id.x]=Activation(unpack(a[i],a[i+1u+(id.x%128u)/8u],id.x));
}

var<workgroup> sums: array<vec2<f32>,128>;
fn reducePair(v:vec2<f32>, lane:u32) -> vec2<f32> {
  sums[lane]=v;
  for(var s=64u; s>0u; s>>=1u) {
    workgroupBarrier();
    if(lane<s){ sums[lane]+=sums[lane+s]; }
  }
  // Only lane zero consumes the result.
  return sums[lane];
}

fn keyOffset(pos:u32,token:u32,row:u32)->u32 {
  return select(address(pos,row/HEAD)+(row%HEAD)/2u,(token*KV_WIDTH+row)/2u,Q8);
}

// Adjacent RoPE stays fused when a projection pair is independent. A head
// reduction or split-half layout requires all projected pairs to be ready.
fn writePair(kind:u32,token:u32,row:u32,pos:u32,v:vec2<f32>){
  if(kind==2u){vals[keyOffset(pos,token,row)]=pack2x16float(v);return;}
  var pair=v;
  if(!TRANSFORM_QK){
    let angle=f32(globalPosition(pos))*pow(THETA,-f32(row%HEAD)/f32(HEAD));
    pair=vec2(v.x*cos(angle)-v.y*sin(angle),v.x*sin(angle)+v.y*cos(angle));
  }
  if(kind==0u){
    let i=token*Q_WIDTH+row;
    y[i]=Activation(pair.x);
    y[i+1u]=Activation(pair.y);
  }else{keys[keyOffset(pos,token,row)]=pack2x16float(pair);}
}

var<workgroup> headValues:array<f32,HEAD>;
var<workgroup> squares:array<f32,HEAD/2u>;
fn rotateComponent(i:u32,pos:u32)->f32{
  let pair=select(i/2u,i%(HEAD/2u),NEOX);
  let odd=select(i%2u,i/(HEAD/2u),NEOX);
  let first=select(pair*2u,pair,NEOX);
  let second=first+select(1u,HEAD/2u,NEOX);
  let angle=f32(globalPosition(pos))*pow(THETA,-2.0*f32(pair)/f32(HEAD));
  let x0=headValues[first];
  let x1=headValues[second];
  return select(x0*cos(angle)-x1*sin(angle),x0*sin(angle)+x1*cos(angle),odd==1u);
}

@compute @workgroup_size(HEAD/2u)
fn transformHeads(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
  let isKey=g.x<step.kvHeads;
  let head=select(g.x-step.kvHeads,g.x,isKey);
  let i=lane*2u;
  let pos=step.length+g.z-1u;
  let row=head*HEAD+i;
  let index=g.z*Q_WIDTH+row;
  var pair:vec2<f32>;
  if(isKey){pair=unpack2x16float(keys[keyOffset(pos,g.z,row)]);}
  else{pair=vec2<f32>(f32(y[index]),f32(y[index+1u]));}
  if(NORMALIZE_QK){
    squares[lane]=dot(pair,pair);
    for(var stride=REDUCTION/4u;stride>0u;stride>>=1u){
      workgroupBarrier();
      if(lane<stride && lane+stride<HEAD/2u){squares[lane]+=squares[lane+stride];}
    }
    workgroupBarrier();
    let scale=select(vec2(a[i],a[i+1u]),vec2(b[i],b[i+1u]),isKey);
    pair*=inverseSqrt(squares[0]/f32(HEAD)+RMS_EPS)*bitcast<vec2<f32>>(scale);
  }
  headValues[i]=pair.x;
  headValues[i+1u]=pair.y;
  workgroupBarrier();
  let rotated=vec2(rotateComponent(i,pos),rotateComponent(i+1u,pos));
  if(isKey){keys[keyOffset(pos,g.z,row)]=pack2x16float(rotated);}
  else{y[index]=Activation(rotated.x);y[index+1u]=Activation(rotated.y);}
}

// One group per pair of adjacent output rows. V has no rotary transform.
@compute @workgroup_size(128)
fn qkv(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let row=g.x*2u;
  if(g.y!=0u && row>=KV_WIDTH){return;}
  var sum=vec2<f32>(0.0);
  for(var j=0u;j<BLOCKS;j++){
    let i=(row*BLOCKS+j)*17u;
    let k=i+BLOCKS*17u;
    let d=1u+lane/8u;
    var w:vec2<f32>;
    if(g.y==0u){w=vec2(unpack(a[i],a[i+d],lane),unpack(a[k],a[k+d],lane));}
    else if(g.y==1u){w=vec2(unpack(b[i],b[i+d],lane),unpack(b[k],b[k+d],lane));}
    else {w=vec2(unpack(c[i],c[i+d],lane),unpack(c[k],c[k+d],lane));}
    sum+=w*f32(x[g.z*H+j*128u+lane]);
  }
  let v=reducePair(sum,lane);
  if(lane==0u){
    let pos=step.length+g.z-1u;
    writePair(g.y,g.z,row,pos,v);
  }
}
@compute @workgroup_size(128)
fn swiglu(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  var sum=vec2<f32>(0.0);
  for(var j=0u;j<BLOCKS;j++){
    let i=(g.x*BLOCKS+j)*17u;
    let k=i+1u+lane/8u;
    sum+=vec2(unpack(a[i],a[k],lane),unpack(b[i],b[k],lane))*f32(x[g.z*H+j*128u+lane]);
  }
  let v=reducePair(sum,lane);
  if(lane==0u){y[g.z*F+g.x]=Activation(activate(v.x,v.y,GELU));}
}

@group(0) @binding(8) var<storage,read> residual: array<Activation>;
// Each lane unpacks one word. Eight rows share a workgroup. Preserve
// the scalar reduction tree by reducing across words before components.
@compute @workgroup_size(128)
fn residualAdd(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.z*(arrayLength(&y)/BATCH_ROWS)+id.x;
  y[i]=Activation(f32(x[i])+f32(residual[i]));
}

fn multiply(id:vec3<u32>,gelu:bool){
  let i=id.z*(arrayLength(&y)/BATCH_ROWS)+id.x;
  y[i]=Activation(activate(f32(x[i]),f32(residual[i]),gelu));
}
@compute @workgroup_size(128)
fn siluMultiply(@builtin(global_invocation_id) id:vec3<u32>){multiply(id,false);}
@compute @workgroup_size(128)
fn geluMultiply(@builtin(global_invocation_id) id:vec3<u32>){multiply(id,true);}

var<workgroup> lo: array<vec4<f32>,DOT_THREADS>;
var<workgroup> hi: array<vec4<f32>,DOT_THREADS>;
fn dotRow(row:u32, lane:u32, blocks:u32, token:u32) -> f32 {
  let word=lane%16u;
  var l=vec4<f32>(0.0);
  var h=vec4<f32>(0.0);
  for(var j=0u;j<blocks;j++){
    let i=(row*blocks+j)*17u;
    let header=a[i];
    let scale=unpack2x16float(header).x;
    let zero=vec4<f32>(f32((header>>16u)&255u));
    let packed=a[i+1u+word];
    let v=vec4<u32>(packed)>>vec4<u32>(0u,4u,8u,12u);
    let offset=(token*blocks+j)*128u+word*8u;
    l+=weight4((vec4<f32>(v&vec4<u32>(15u))-zero)*scale)*vec4(f32(x[offset]),f32(x[offset+1u]),f32(x[offset+2u]),f32(x[offset+3u]));
    h+=weight4((vec4<f32>((v>>vec4<u32>(16u))&vec4<u32>(15u))-zero)*scale)*vec4(f32(x[offset+4u]),f32(x[offset+5u]),f32(x[offset+6u]),f32(x[offset+7u]));
  }
  lo[lane]=l;
  hi[lane]=h;
  for(var stride=8u;stride>0u;stride>>=1u){
    workgroupBarrier();
    if(word<stride){lo[lane]+=lo[lane+stride];hi[lane]+=hi[lane+stride];}
  }
  let t=lo[lane]+hi[lane];
  return (t.x+t.z)+(t.y+t.w);
}

@compute @workgroup_size(DOT_THREADS)
fn projectAdd(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let row=g.x*(DOT_THREADS/16u)+lane/16u;
  let v=dotRow(row,lane,arrayLength(&x)/BATCH_ROWS/128u,g.z);
  if(lane%16u==0u){let i=g.z*(arrayLength(&y)/BATCH_ROWS)+row; y[i]=Activation(f32(residual[i])+v);}
}

@group(0) @binding(11) var<storage,read_write> logits:array<f32>;
@compute @workgroup_size(DOT_THREADS)
fn lmHead(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let row=g.x*(DOT_THREADS/16u)+lane/16u;
  let v=dotRow(row,lane,BLOCKS,0u);
  if(lane%16u==0u){logits[row]=v;}
}


// 64x64 in half precision, 32x32 for the compact path. Each invocation
// owns up to an 8x4 microtile, with a 32-column reduction panel in shared memory.
const SIDE=GEMM/4u;
const OUTPUT_LANES=8u;
const THREADS=OUTPUT_LANES*SIDE;
const WORDS_PER_LANE=2u;
var<workgroup> panelW: array<vec4<Activation>,GEMM*9u>;
struct Acc { l:vec4<f32>, r:vec4<f32>, l2:vec4<f32>, r2:vec4<f32>, l3:vec4<f32>, r3:vec4<f32>, l4:vec4<f32>, r4:vec4<f32> }

fn stageWord(i:u32, header:u32, word:u32) {
  let bits=vec4<u32>(word)>>vec4<u32>(0u,4u,8u,12u);
  let zero=vec4<f32>(f32((header>>16u)&255u));
  let scale=unpack2x16float(header).x;
  panelW[i*2u+i/4u]=vec4<Activation>(weight4((vec4<f32>(bits&vec4<u32>(15u))-zero)*scale));
  panelW[i*2u+i/4u+1u]=vec4<Activation>(weight4((vec4<f32>((bits>>vec4<u32>(16u))&vec4<u32>(15u))-zero)*scale));
}
// BEGIN wide input
// Load eight consecutive halves per transaction. Four token rows share
// one pad vector, so consecutive groups of four start 17 vectors apart.
const INPUT_COMPONENTS=8u;
@group(0) @binding(12) var<storage,read> x4:array<vec4<u32>>;
var<workgroup> panelX: array<vec4<u32>,GEMM/4u*17u>;

fn stageInput(lane:u32, base:u32, col:u32, width:u32) {
  for(var i=lane;i<GEMM*4u;i+=THREADS){
    let t=base+i/4u;
    var value=vec4<u32>(0u);
    if(t<step.index){value=x4[(t*width+col)/8u+i%4u];}
    panelX[i+i/16u]=value;
  }
}

// Keep the original f16 dot groups and order of f32 additions for parity.
fn updatePair(prior:vec4<f32>,i:u32,x0:vec4<u32>,x1:vec4<u32>,x2:vec4<u32>,x3:vec4<u32>) -> vec4<f32> {
  let a=panelW[i];
  let b=panelW[i+1u];
  var v=prior;
  v+=vec4<f32>(vec4(dot(a,bitcast<vec4<f16>>(x0.xy)),dot(a,bitcast<vec4<f16>>(x1.xy)),
                    dot(a,bitcast<vec4<f16>>(x2.xy)),dot(a,bitcast<vec4<f16>>(x3.xy))));
  v+=vec4<f32>(vec4(dot(b,bitcast<vec4<f16>>(x0.zw)),dot(b,bitcast<vec4<f16>>(x1.zw)),
                    dot(b,bitcast<vec4<f16>>(x2.zw)),dot(b,bitcast<vec4<f16>>(x3.zw))));
  return v;
}

fn accumulate(lane:u32, prior:Acc) -> Acc {
  let row=(lane%OUTPUT_LANES)*18u;
  let t=(lane/OUTPUT_LANES)*17u;
  var acc=prior;
  for(var j=0u;j<4u;j++){
    let x0=panelX[t+j];
    let x1=panelX[t+j+4u];
    let x2=panelX[t+j+8u];
    let x3=panelX[t+j+12u];
    let i=row+2u*j;
    acc.l=updatePair(acc.l,i+0u,x0,x1,x2,x3);
    acc.r=updatePair(acc.r,i+9u,x0,x1,x2,x3);
    acc.l3=updatePair(acc.l3,i+144u,x0,x1,x2,x3);
    acc.r3=updatePair(acc.r3,i+153u,x0,x1,x2,x3);
    acc.l2=updatePair(acc.l2,i+288u,x0,x1,x2,x3);
    acc.r2=updatePair(acc.r2,i+297u,x0,x1,x2,x3);
    acc.l4=updatePair(acc.l4,i+432u,x0,x1,x2,x3);
    acc.r4=updatePair(acc.r4,i+441u,x0,x1,x2,x3);
  }
  return acc;
}
// ELSE compact input
const INPUT_COMPONENTS=4u;
@group(0) @binding(12) var<storage,read> x4:array<vec4<Activation>>;
var<workgroup> panelX: array<vec4<Activation>,GEMM*9u>;
fn stageInput(lane:u32, base:u32, col:u32, width:u32) {
  for(var i=lane;i<GEMM*8u;i+=THREADS){
    let t=base+i/8u;
    var value=vec4<Activation>(0.0);
    if(t<step.index){value=x4[(t*width+col)/4u+i%8u];}
    panelX[i+i/8u]=value;
  }
}
fn accumulate(lane:u32, prior:Acc) -> Acc {
  let row=(lane%OUTPUT_LANES)*18u;
  let t=(lane/OUTPUT_LANES)*36u;
  var acc=prior;
  for(var j=0u;j<8u;j++){
    let l=panelW[row+j];
    let r=panelW[row+j+9u];
    let l2=panelW[row+j+GEMM*9u/2u];
    let r2=panelW[row+j+GEMM*9u/2u+9u];
    let x0=panelX[t+j];
    let x1=panelX[t+j+9u];
    let x2=panelX[t+j+18u];
    let x3=panelX[t+j+27u];
    acc.l+=vec4<f32>(vec4(dot(l,x0),dot(l,x1),dot(l,x2),dot(l,x3)));
    acc.r+=vec4<f32>(vec4(dot(r,x0),dot(r,x1),dot(r,x2),dot(r,x3)));
    acc.l2+=vec4<f32>(vec4(dot(l2,x0),dot(l2,x1),dot(l2,x2),dot(l2,x3)));
    acc.r2+=vec4<f32>(vec4(dot(r2,x0),dot(r2,x1),dot(r2,x2),dot(r2,x3)));
    if(GEMM==64u){
      let l3=panelW[row+j+144u];
      acc.l3+=vec4<f32>(vec4(dot(l3,x0),dot(l3,x1),dot(l3,x2),dot(l3,x3)));
      let r3=panelW[row+j+153u];
      acc.r3+=vec4<f32>(vec4(dot(r3,x0),dot(r3,x1),dot(r3,x2),dot(r3,x3)));
      let l4=panelW[row+j+432u];
      acc.l4+=vec4<f32>(vec4(dot(l4,x0),dot(l4,x1),dot(l4,x2),dot(l4,x3)));
      let r4=panelW[row+j+441u];
      acc.r4+=vec4<f32>(vec4(dot(r4,x0),dot(r4,x1),dot(r4,x2),dot(r4,x3)));
    }
  }
  return acc;
}

// END input
// Two packed words per lane. Fetch panel N+1 before computing N, then
// publish the prefetched data to shared memory after all readers finish.
// Adjacent words share a scale/zero header. No expanded weight buffer.
fn fetchA(h:u32,w:u32)->vec3<u32>{return vec3(a[h],a[w],a[w+1u]);}
fn fetchB(h:u32,w:u32)->vec3<u32>{return vec3(b[h],b[w],b[w+1u]);}
fn fetchQkv(h:u32,w:u32,kind:u32)->vec3<u32>{
  if(kind==0u){return fetchA(h,w);}
  if(kind==1u){return fetchB(h,w);}
  return vec3(c[h],c[w],c[w+1u]);
}
fn fetchGate(h:u32,w:u32,up:bool)->vec3<u32>{
  if(up){return fetchB(h,w);}
  return fetchA(h,w);
}
fn stagePair(lane:u32,pair:vec3<u32>){
  stageWord(lane*WORDS_PER_LANE,pair.x,pair.y);
  stageWord(lane*2u+1u,pair.x,pair.z);
}

@compute @workgroup_size(THREADS)
fn prefillQkv(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  projectPrompt(g.zyx,lane);
}

// The last prompt layer only populates the cache. No subsequent prompt
// layer consumes its queries. Decode still dispatches all three projections.
@compute @workgroup_size(THREADS)
fn prefillKV(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  projectPrompt(g.zyx+vec3<u32>(0u,1u,0u),lane);
}

fn projectPrompt(g:vec3<u32>, lane:u32) {
  if(g.y!=0u && g.x*GEMM>=KV_WIDTH){return;}
  let width=H;
  let base=g.z*GEMM;
  var acc:Acc;
  let rowBase=(g.x*GEMM+lane*WORDS_PER_LANE/4u)*(width/128u)*17u;
  let word=1u+(lane*WORDS_PER_LANE)%4u;
  var pair=fetchQkv(rowBase,rowBase+word,g.y);
  for(var col=0u;col<width;col+=32u){
    workgroupBarrier();
    stageInput(lane,base,col,width);
    stagePair(lane,pair);
    workgroupBarrier();
    let next=col+32u;
    if(next<width){
      let h=rowBase+(next/128u)*17u;
      let w=h+word+(next%128u)/8u;
      pair=fetchQkv(h,w,g.y);
    }
    acc=accumulate(lane,acc);
  }
  let row=g.x*GEMM+2u*(lane%OUTPUT_LANES);
  let start=base+lane/OUTPUT_LANES*4u;
  storeQkv(g,row,start,acc.l,acc.r);
  storeQkv(g,row+GEMM/2u,start,acc.l2,acc.r2);
  if(GEMM==64u){
    storeQkv(g,row+GEMM/4u,start,acc.l3,acc.r3);
    storeQkv(g,row+3u*GEMM/4u,start,acc.l4,acc.r4);
  }
}

fn storeQkv(g:vec3<u32>, row:u32, start:u32, left:vec4<f32>, right:vec4<f32>) {
  for(var i=0u;i<4u;i++){
    let t=start+i;
    if(t>=step.index){break;}
    let l=left[i];
    let r=right[i];
    let pos=step.length+t-1u;
    writePair(g.y,t,row,pos,vec2(l,r));
  }
}

@compute @workgroup_size(THREADS)
fn prefillSwiGLU(@builtin(workgroup_id) grid:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let g=grid.zyx;
  let width=H;
  let base=g.z*GEMM;
  var acc:Acc;
  let rowBase=(g.x*(GEMM/2u)+lane*WORDS_PER_LANE/8u)*(width/128u)*17u;
  let word=1u+(lane*WORDS_PER_LANE)%4u;
  var pair=fetchGate(rowBase,rowBase+word,((lane*WORDS_PER_LANE)&4u)!=0u);
  for(var col=0u;col<width;col+=32u){
    workgroupBarrier();
    stageInput(lane,base,col,width);
    stagePair(lane,pair);
    workgroupBarrier();
    let next=col+32u;
    if(next<width){
      let h=rowBase+(next/128u)*17u;
      let w=h+word+(next%128u)/8u;
      pair=fetchGate(h,w,((lane*WORDS_PER_LANE)&4u)!=0u);
    }
    acc=accumulate(lane,acc);
  }
  let row=g.x*(GEMM/2u)+lane%OUTPUT_LANES;
  let start=base+lane/OUTPUT_LANES*4u;
  storeSwiGLU(g,row,start,acc.l,acc.r);
  storeSwiGLU(g,row+SIDE,start,acc.l2,acc.r2);
  if(GEMM==64u){
    storeSwiGLU(g,row+GEMM/8u,start,acc.l3,acc.r3);
    storeSwiGLU(g,row+3u*GEMM/8u,start,acc.l4,acc.r4);
  }
}

fn storeSwiGLU(g:vec3<u32>, row:u32, start:u32, left:vec4<f32>, right:vec4<f32>) {
  for(var i=0u;i<4u;i++){
    let t=start+i;
    if(t>=step.index){break;}
    let l=left[i];
    let r=right[i];
    y[t*F+row]=Activation(activate(l,r,GELU));
  }
}

@compute @workgroup_size(THREADS)
fn prefillAdd(@builtin(workgroup_id) grid:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let g=grid.zyx;
  // Compute the row count first so large FFN panels cannot overflow u32.
  let width=arrayLength(&x4)/BATCH_ROWS*INPUT_COMPONENTS;
  let base=g.z*GEMM;
  var acc:Acc;
  let rowBase=(g.x*GEMM+lane*WORDS_PER_LANE/4u)*(width/128u)*17u;
  let word=1u+(lane*WORDS_PER_LANE)%4u;
  var pair=fetchA(rowBase,rowBase+word);
  for(var col=0u;col<width;col+=32u){
    workgroupBarrier();
    stageInput(lane,base,col,width);
    stagePair(lane,pair);
    workgroupBarrier();
    let next=col+32u;
    if(next<width){
      let h=rowBase+(next/128u)*17u;
      let w=h+word+(next%128u)/8u;
      pair=fetchA(h,w);
    }
    acc=accumulate(lane,acc);
  }
  let row=g.x*GEMM+2u*(lane%OUTPUT_LANES);
  let start=base+lane/OUTPUT_LANES*4u;
  storeAdd(g,row,start,acc.l,acc.r);
  storeAdd(g,row+GEMM/2u,start,acc.l2,acc.r2);
  if(GEMM==64u){
    storeAdd(g,row+GEMM/4u,start,acc.l3,acc.r3);
    storeAdd(g,row+3u*GEMM/4u,start,acc.l4,acc.r4);
  }
}

fn storeAdd(g:vec3<u32>, row:u32, start:u32, left:vec4<f32>, right:vec4<f32>) {
  for(var i=0u;i<4u;i++){
    let t=start+i;
    if(t>=step.index){break;}
    let l=left[i];
    let r=right[i];
    let dest=t*(arrayLength(&y)/BATCH_ROWS)+row;
    y[dest]=Activation(f32(residual[dest])+l);
    y[dest+1u]=Activation(f32(residual[dest+1u])+r);
  }
}

// Keep each lane's input values local across the RMS reduction. The order
// matches nanoRmsNorm. Larger hidden widths use the original pipeline.
var<workgroup> rmsSums:array<f32,256>;
@group(0) @binding(10) var<uniform> rmsParams:vec4<u32>;
@compute @workgroup_size(256)
fn cachedRms(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) g:vec3<u32>){
  var local:array<f32,(RMS_WIDTH+255u)/256u>;
  let base=g.z*rmsParams.x;
  var sum=0.0;
  for(var i=lane;i<rmsParams.x;i+=256u){
    let value=f32(x[base+i]);
    local[i/256u]=value;
    sum+=value*value;
  }
  rmsSums[lane]=sum;
  for(var s=128u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){rmsSums[lane]+=rmsSums[lane+s];}
  }
  workgroupBarrier();
  let scale=inverseSqrt(rmsSums[0]/f32(rmsParams.x)+bitcast<f32>(rmsParams.y));
  for(var i=lane;i<rmsParams.x;i+=256u){
    y[base+i]=Activation(local[i/256u]*scale*bitcast<f32>(a[i]));
  }
}

// Retire the old suffix before returning its pages to the free list.
// Moving retained K/V blindly would preserve obsolete positions and context.
@compute @workgroup_size(128)
fn retireSuffix(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
  let pos=step.length+g.x*4u+lane/32u;
  let word=lane%32u;
  if(pos>=step.capacity || word>=WORDS){return;}
  for(var i=word;i<WORDS;i+=32u){
    let offset=address(pos,g.y)+i;
    keys[offset]=0u;
    vals[offset]=0u;
  }
}
