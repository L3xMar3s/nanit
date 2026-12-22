const VECTORS=HEAD/4u;
const PITCH=VECTORS+1u;
const FLASH_STRIDE=min(8u,SPLITS);
// Split each causal head into 128-key tiles. Only a weighted vector, maximum
// and denominator per tile leave the workgroup, never a full score matrix.
struct State { heads:u32, kv:u32, width:u32, length:u32, capacity:u32, partitions:u32, token:u32, batch:u32 };
struct Tile { weighted:array<f32,HEAD>, peak:f32, mass:f32 };
@group(0) @binding(0) var<storage,read> q:array<vec4<Activation>>;
@group(0) @binding(1) var<storage,read> k:array<u32>;
@group(0) @binding(2) var<storage,read> v:array<u32>;
@group(0) @binding(3) var<storage,read_write> tiles:array<Tile>;
@group(0) @binding(5) var<storage,read_write> result:array<Activation>;
@group(0) @binding(6) var<uniform> state:State;
fn key4(base:u32,i:u32)->vec4<f32>{
  if(Q8){return unpack4x8snorm(k[base+1u+i])*bitcast<f32>(k[base]);}
  return vec4(unpack2x16float(k[base+2u*i]),unpack2x16float(k[base+2u*i+1u]));
}
fn valueAt(base:u32,dim:u32)->f32{
  if(Q8){return unpack4x8snorm(v[base+1u+dim/4u])[dim%4u]*bitcast<f32>(v[base]);}
  return unpack2x16float(v[base+dim/2u])[dim%2u];
}
var<workgroup> scratch:array<f32,128>;
var<workgroup> prob:array<f32,128>;
var<workgroup> halfSum:array<f32,128>;

@compute @workgroup_size(128)
fn tileAttention(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let n=min(VISIBLE,state.length+g.z);
  let start=g.y*128u;
  if(start>=n){return;}
  let count=min(128u,n-start);
  let head=g.z*state.heads+g.x;
  let outIndex=head*SPLITS+g.y;
  var score=-3.402823e+38;
  if(lane<count){
    let offset=address(absoluteKey(start+lane,state.length+g.z),g.x/(state.heads/state.kv));
    var sum=vec4<f32>(0.0);
    for(var i=0u;i<VECTORS;i++){
      sum+=vec4<f32>(q[head*VECTORS+i])*key4(offset,i);}
    score=((sum.x+sum.z)+(sum.y+sum.w))*ATTN_SCALE;
  }
  scratch[lane]=score;
  for(var s=64u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){scratch[lane]=max(scratch[lane],scratch[lane+s]);}
  }
  workgroupBarrier();
  let peak=scratch[0];
  workgroupBarrier();
  let e=select(0.0,exp(score-peak),lane<count);
  prob[lane]=e;
  scratch[lane]=e;
  for(var s=64u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){scratch[lane]+=scratch[lane+s];}
  }
  // For unpaired shapes each lane owns a column, looping for wider heads.
  if(HEAD!=64u && HEAD!=128u){
    workgroupBarrier();
    for(var col=lane;col<HEAD;col+=128u){
      var total=0.0;
      for(var j=0u;j<count;j++){
        let kvHead=g.x/(state.heads/state.kv);
        total+=prob[j]*valueAt(address(absoluteKey(start+j,state.length+g.z),kvHead),col);
      }
      if(n<=128u){result[head*HEAD+col]=Activation(total/scratch[0]);}
      else{tiles[outIndex].weighted[col]=total;}
    }
    if(n>128u && lane==0u){tiles[outIndex].peak=peak; tiles[outIndex].mass=scratch[0];}
    return;
  }
  let dim=lane%HEAD;
  var acc=0.0;
  for(var j=lane/HEAD;j<count;j+=max(1u,128u/HEAD)){
    acc+=prob[j]*valueAt(address(absoluteKey(start+j,state.length+g.z),g.x/(state.heads/state.kv)),dim);
  }
  halfSum[lane]=acc;
  workgroupBarrier();
  if(n<=128u){
    if(lane<HEAD){result[head*HEAD+lane]=Activation((acc+select(0.0,halfSum[(lane+HEAD)%128u],HEAD<128u))/scratch[0]);}
    return;
  }
  if(lane<HEAD){tiles[outIndex].weighted[lane]=acc+select(0.0,halfSum[(lane+HEAD)%128u],HEAD<128u);}
  if(lane==0u){tiles[outIndex].peak=peak; tiles[outIndex].mass=scratch[0];}
}

// FP16 full-context decode. A split is exactly one head-major KV page.
// Pair keys 64 apart to preserve the reduction tree of tileAttention.
@group(0) @binding(7) var<storage,read> packedKeys:array<vec4<u32>>;
var<workgroup> queryCache:array<vec4<f32>,VECTORS>;
var<workgroup> pairSums:array<vec2<f32>,64>;
fn pageScore(base:u32)->f32{
  var sum=vec4<f32>(0.0);
  for(var i=0u;i<HEAD/8u;i++){
    let w=packedKeys[base+i];
    sum+=queryCache[2u*i]*vec4(unpack2x16float(w.x),unpack2x16float(w.y));
    sum+=queryCache[2u*i+1u]*vec4(unpack2x16float(w.z),unpack2x16float(w.w));
  }
  return ((sum.x+sum.z)+(sum.y+sum.w))*ATTN_SCALE;
}

@compute @workgroup_size(64)
fn decodePage(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
  let start=g.y*128u;
  let count=min(128u,state.length-start);
  let base=address(start,g.x/(state.heads/state.kv));
  if(lane<VECTORS){queryCache[lane]=vec4<f32>(q[g.x*VECTORS+lane]);}
  workgroupBarrier();
  var a=-3.402823e+38;
  var b=-3.402823e+38;
  if(lane<count){a=pageScore(base/4u+lane*(HEAD/8u));}
  if(lane+64u<count){b=pageScore(base/4u+(lane+64u)*(HEAD/8u));}
  scratch[lane]=max(a,b);
  for(var s=32u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){scratch[lane]=max(scratch[lane],scratch[lane+s]);}
  }
  workgroupBarrier();
  let peak=scratch[0];
  let p=select(0.0,exp(a-peak),lane<count);
  let r=select(0.0,exp(b-peak),lane+64u<count);
  prob[lane]=p;
  prob[lane+64u]=r;
  workgroupBarrier();
  scratch[lane]=p+r;
  // Each pair of dimensions shares one load. Two sets of 32 lanes
  // traverse even and odd positions in the original accumulation order.
  var acc=vec2<f32>(0.0);
  for(var j=lane/(HEAD/2u);j<count;j+=max(1u,128u/HEAD)){
    acc+=prob[j]*unpack2x16float(v[base+j*WORDS+lane%WORDS]);
  }
  pairSums[lane]=acc;
  for(var s=32u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){scratch[lane]+=scratch[lane+s];}
  }
  workgroupBarrier();
  if(lane<HEAD/2u){
    let out=acc+select(vec2<f32>(0.0),pairSums[(lane+WORDS)%64u],WORDS<64u);
    let dest=g.x*SPLITS+g.y;
    if(state.length<=128u){
      result[g.x*HEAD+lane*2u]=Activation(out.x/scratch[0]);
      result[g.x*HEAD+lane*2u+1u]=Activation(out.y/scratch[0]);
    }else{
      tiles[dest].weighted[lane*2u]=out.x;
      tiles[dest].weighted[lane*2u+1u]=out.y;
      if(lane==0u){tiles[dest].peak=peak;tiles[dest].mass=scratch[0];}
    }
  }
}

// Preserve the split count (and FP32 reduction order) of each original
// 64-row cohort even when one submission spans several 512-key boundaries.
fn promptSplits(row:u32)->u32 {
  let end=state.length-1u+min(state.batch,(row/64u+1u)*64u);
  return min(state.partitions,(end+511u)/512u);
}

var<workgroup> summaries:array<vec2<f32>,SPLITS>;
@compute @workgroup_size(HEAD)
fn mergeAttention(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  if(state.partitions==0u && min(VISIBLE,state.length+g.z)<=128u){return;}
  let head=g.z*state.heads+g.x;
  let base=head*select(SPLITS,FLASH_STRIDE,state.partitions>0u);
  let count=select((min(VISIBLE,state.length+g.z)+127u)/128u,promptSplits(g.z),state.partitions>0u);
  var peak=-3.402823e+38;
  // Online log-sum-exp beyond 64 partitions. Keep the original operation
  // order for shorter prompts where exact greedy parity is important.
  if(count>64u){
    // Fetch each (maximum, denominator) once across the head.
    for(var i=lane;i<count;i+=HEAD){
      summaries[i]=vec2(tiles[base+i].peak,tiles[base+i].mass);
    }
    workgroupBarrier();
    var denom=0.0;
    var weighted=0.0;
    for(var i=0u;i<count;i++){
      let m=max(peak,summaries[i].x);
      let old=exp(peak-m);
      let add=exp(summaries[i].x-m);
      denom=denom*old+summaries[i].y*add;
      weighted=weighted*old+tiles[base+i].weighted[lane]*add;
      peak=m;
    }
    result[head*HEAD+lane]=Activation(weighted/denom);
    return;
  }
  for(var i=0u;i<count;i++){peak=max(peak,tiles[base+i].peak);}
  var mass=0.0;
  var sum=0.0;
  for(var i=0u;i<count;i++){
    let factor=exp(tiles[base+i].peak-peak);
    mass+=factor*tiles[base+i].mass;
    sum+=factor*tiles[base+i].weighted[lane];
  }
  result[head*HEAD+lane]=Activation(sum/mass);
}

// Reuse the same key and value loads for four causal queries in prefill.
var<workgroup> maxima4: array<vec4<f32>,128>;
var<workgroup> weights4: array<vec4<f32>,128>;
var<workgroup> sums4: array<vec4<f32>,128>;
@compute @workgroup_size(128)
fn tileFour(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let first=g.z*4u;
  let head=first*state.heads+g.x;
  let start=g.y*128u;
  let n=state.length+first;
  if(start>=n+3u){return;}
  let lengths=min(n+vec4<u32>(0u,1u,2u,3u),vec4<u32>(state.length+state.batch-1u));
  let live=vec4<u32>(start+lane)<lengths;
  var score=vec4<f32>(0.0);
  if(live.w && start+lane<state.capacity){
    let offset=address(absoluteKey(start+lane,state.length+g.z),g.x/(state.heads/state.kv));
    var s0=vec4<f32>(0.0);
    var s1=vec4<f32>(0.0);
    var s2=vec4<f32>(0.0);
    var s3=vec4<f32>(0.0);
    for(var i=0u;i<VECTORS;i++){
      
      let key=key4(offset,i);
      let j=head*VECTORS+i;
      s0+=vec4<f32>(q[j])*key;
      s1+=vec4<f32>(q[j+Q_WIDTH/4u])*key;
      s2+=vec4<f32>(q[j+Q_WIDTH/2u])*key;
      s3+=vec4<f32>(q[j+3u*Q_WIDTH/4u])*key;
    }
    score=vec4((s0.x+s0.z)+(s0.y+s0.w),(s1.x+s1.z)+(s1.y+s1.w),
               (s2.x+s2.z)+(s2.y+s2.w),(s3.x+s3.z)+(s3.y+s3.w))*ATTN_SCALE;
  }
  score=select(vec4<f32>(-3.402823e+38),score,live);
  maxima4[lane]=score;
  for(var s=64u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){maxima4[lane]=max(maxima4[lane],maxima4[lane+s]);}
  }
  workgroupBarrier();
  let peak=maxima4[0];
  workgroupBarrier();
  let e=select(vec4<f32>(0.0),exp(score-peak),live);
  weights4[lane]=e;
  maxima4[lane]=e;
  for(var s=64u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s){maxima4[lane]+=maxima4[lane+s];}
  }
  let dim=lane%HEAD;
  var acc=vec4<f32>(0.0);
  let count=min(128u,lengths.w-start);
  for(var j=lane/HEAD;j<count;j+=max(1u,128u/HEAD)){
    let value=valueAt(address(absoluteKey(start+j,state.length+g.z),g.x/(state.heads/state.kv)),dim);
    acc+=weights4[j]*value;
  }
  sums4[lane]=acc;
  workgroupBarrier();
  if(lane<HEAD){
    let combined=acc+select(vec4<f32>(0.0),sums4[(lane+HEAD)%128u],HEAD<128u);
    for(var i=0u;i<4u;i++){
      let h=head+i*state.heads;
      if(first+i>=state.batch || start>=lengths[i]){continue;}
      if(lengths[i]<=128u){
        result[h*HEAD+lane]=Activation(combined[i]/maxima4[0][i]);
      } else {
        let idx=h*SPLITS+g.y;
        tiles[idx].weighted[lane]=combined[i];
        if(lane==0u){tiles[idx].peak=peak[i];tiles[idx].mass=maxima4[0][i];}
      }
    }
  }
}

// Flash prefill. One workgroup handles FLASH_ROWS queries of one head, streaming
// 32 causal keys per iteration. A padded panel alternates between K and V.
// The only global intermediates are bounded split summaries for the merge.
var<workgroup> panel:array<vec4<Panel>,32u*PITCH>;
var<workgroup> queries:array<vec4<Panel>,FLASH_ROWS*PITCH>;
var<workgroup> probability:array<Panel,FLASH_ROWS*33u>;
var<workgroup> partial:array<f32,FLASH_ROWS*8u>;

fn value4(base:u32,i:u32)->vec4<f32>{
  if(Q8){return unpack4x8snorm(v[base+1u+i])*bitcast<f32>(v[base]);}
  return vec4(unpack2x16float(v[base+2u*i]),unpack2x16float(v[base+2u*i+1u]));
}

// Two output rows per invocation in the wide path share the same K/V
// registers. Retain the original FP32 max, mass and output accumulators.
struct OnlineRow { peak:f32, mass:f32, lo:vec4<f32>, hi:vec4<f32>, upperLo:vec4<f32>, upperHi:vec4<f32> }
fn score4(a:vec4<Panel>,b:u32)->vec4<f32>{
  return vec4<f32>(vec4(dot(a,panel[b]),dot(a,panel[b+8u*PITCH]),dot(a,panel[b+16u*PITCH]),dot(a,panel[b+24u*PITCH])));
}
fn maskScores(row:u32,lane:u32,first:u32,base:u32,dots:vec4<f32>)->vec4<f32>{
  let live=base+lane+vec4<u32>(0u,8u,16u,24u)<vec4<u32>(state.length+first+row);
  let z=select(vec4<f32>(-3.402823e+38),dots*ATTN_SCALE,live);
  partial[row*8u+lane]=max(max(z.x,z.y),max(z.z,z.w));
  return z;
}
fn normalizeRow(row:u32,lane:u32,z:vec4<f32>,prior:OnlineRow)->OnlineRow{
  var next=prior.peak;
  for(var i=0u;i<8u;i++){next=max(next,partial[row*8u+i]);}
  let correction=exp(prior.peak-next);
  let weights=select(vec4<f32>(0.0),exp(z-next),z>vec4<f32>(-3.402823e+38));
  for(var i=0u;i<4u;i++){probability[row*33u+lane+i*8u]=Panel(weights[i]);}
  return OnlineRow(next,prior.mass*correction+dot(weights,vec4<f32>(1.0)),prior.lo*correction,prior.hi*correction,prior.upperLo*correction,prior.upperHi*correction);
}
fn storeRow(first:u32,row:u32,lane:u32,g:vec3<u32>,acc:OnlineRow){
  if(first+row>=state.batch){return;}
  let dest=((first+row)*state.heads+g.x)*FLASH_STRIDE+g.y;
  if(lane==0u){
    var total=0.0;
    for(var i=0u;i<8u;i++){total+=partial[row*8u+i];}
    tiles[dest].peak=acc.peak;
    tiles[dest].mass=total;
  }
  for(var i=0u;i<4u;i++){
    tiles[dest].weighted[lane*4u+i]=acc.lo[i];
    tiles[dest].weighted[lane*4u+i+32u]=acc.hi[i];
    if(HEAD>64u){
      tiles[dest].weighted[lane*4u+i+64u]=acc.upperLo[i];
      tiles[dest].weighted[lane*4u+i+96u]=acc.upperHi[i];
    }
  }
}

@compute @workgroup_size(128)
fn flashPrefill(@builtin(workgroup_id) grid:vec3<u32>, @builtin(local_invocation_index) tid:u32){
  let g=grid.zyx;
  let row=tid/8u;
  let lane=tid%8u;
  let first=g.z*FLASH_ROWS;
  let parts=promptSplits(first);
  if(g.y>=parts){return;}
  let last=min(first+FLASH_ROWS,state.batch);
  let end=state.length+last-1u;
  let kvHead=g.x/(state.heads/state.kv);
  let col=tid%VECTORS;
  for(var r=tid/VECTORS;r<FLASH_ROWS;r+=128u/VECTORS){
    let head=min(first+r,last-1u)*state.heads+g.x;
    queries[r*PITCH+col]=vec4<Panel>(q[head*VECTORS+col]);
  }
  var a:OnlineRow;
  a.peak=-3.402823e+38;
  var b=a;
  for(var base=g.y*32u;base<end;base+=32u*parts){
    let origin=address(base,kvHead);
    workgroupBarrier();
    for(var r=tid/VECTORS;r<32u;r+=128u/VECTORS){
      let addr=origin+min(r,end-1u-base)*WORDS;
      panel[r*PITCH+col]=loadPanelKey(addr,col);
    }
    workgroupBarrier();
    var dots=vec4<f32>(0.0);
    var dots2=vec4<f32>(0.0);
    for(var i=0u;i<VECTORS;i++){
      let kcol=lane*PITCH+i;
      dots+=score4(queries[row*PITCH+i],kcol);
      if(FLASH_ROWS==32u){dots2+=score4(queries[(row+16u)*PITCH+i],kcol);}
    }
    let z=maskScores(row,lane,first,base,dots);
    var z2:vec4<f32>;
    if(FLASH_ROWS==32u){z2=maskScores(row+16u,lane,first,base,dots2);}
    workgroupBarrier();
    for(var r=tid/VECTORS;r<32u;r+=128u/VECTORS){
      let addr=origin+min(r,end-1u-base)*WORDS;
      panel[r*PITCH+col]=loadPanelValue(addr,col);
    }
    a=normalizeRow(row,lane,z,a);
    if(FLASH_ROWS==32u){b=normalizeRow(row+16u,lane,z2,b);}
    workgroupBarrier();
    if(FLASH_ROWS==32u){
      // Reduce four weighted values in half precision, then widen to
      // FP32 before adding to the running online numerator.
      for(var i=0u;i<32u;i+=4u){
        var al:vec4<Panel>;
        var ah:vec4<Panel>;
        var bl:vec4<Panel>;
        var bh:vec4<Panel>;
        for(var j=0u;j<4u;j++){
          let lo=panel[(i+j)*PITCH+lane];
          let hi=panel[(i+j)*PITCH+lane+8u];
          let w=probability[row*33u+i+j];
          let w2=probability[(row+16u)*33u+i+j];
          al+=w*lo;
          ah+=w*hi;
          bl+=w2*lo;
          bh+=w2*hi;
        }
        a.lo+=vec4<f32>(al);
        a.hi+=vec4<f32>(ah);
        b.lo+=vec4<f32>(bl);
        b.hi+=vec4<f32>(bh);
      }
    }else{
      for(var i=0u;i<32u;i++){
        let w=f32(probability[row*33u+i]);
        a.lo+=w*vec4<f32>(panel[i*PITCH+lane]);
        a.hi+=w*vec4<f32>(panel[i*PITCH+lane+8u]);
        if(HEAD>64u){
          a.upperLo+=w*vec4<f32>(panel[i*PITCH+lane+16u]);
          a.upperHi+=w*vec4<f32>(panel[i*PITCH+lane+24u]);
        }
      }
    }
  }
  partial[tid]=a.mass;
  if(FLASH_ROWS==32u){partial[tid+128u]=b.mass;}
  workgroupBarrier();
  storeRow(first,row,lane,g,a);
  if(FLASH_ROWS==32u){storeRow(first,row+16u,lane,g,b);}
}
