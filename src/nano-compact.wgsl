// The page table is shared by every layer. Select one chronological list.
// Decode state word 2 is the number of evicted rows, word 3 the next KV length.
struct Header { heads:u32, kv:u32, dropped:u32, length:u32, capacity:u32, parts:u32, token:u32, batch:u32 }
@group(0) @binding(0) var<uniform> h:Header;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
@group(0) @binding(2) var<storage,read_write> indices:array<u32>;
@group(0) @binding(3) var<storage,read_write> bins:array<u32>;
@group(0) @binding(4) var<storage,read_write> keys:array<vec4<u32>>;
@group(0) @binding(5) var<storage,read_write> vals:array<vec4<u32>>;
@group(0) @binding(6) var<storage,read_write> tmpK:array<vec4<u32>>;
@group(0) @binding(7) var<storage,read_write> tmpV:array<vec4<u32>>;
@group(0) @binding(8) var<storage,read_write> cursor:array<u32>;
@group(0) @binding(10) var<storage,read_write> tmpScore:array<f32>;

@group(0) @binding(13) var<storage,read> pins:array<u32>;
@group(0) @binding(14) var<storage,read_write> origins:array<u32>;

// Per-Q-head accumulators avoid atomics. Sum across all GQA groups and layers
// just once at the watermark. Log bins give the tail of the distribution room.
var<workgroup> histogram:array<atomic<u32>,256>;
@compute @workgroup_size(256)
fn selectRows(@builtin(local_invocation_index) lane:u32){
  let n=h.length-1u;
  let end=n-RECENT;
  let previous=select(0u,origins[KEEP],h.dropped!=0u);
  // 256 is outside the histogram. Mandatory rows do not consume H2O votes.
  for(var i=lane;i<n;i+=256u){
    var pos=i+h.dropped;
    if(i<previous){pos=origins[i];}
    bins[i]=256u;
    if(i<end && pins[pos]==0u){
      var mass=0.0;
      if(H2O){
        for(var j=0u;j<h.heads;j++){ mass+=scores[j*CAP+i]; }
      }
      let bucket=u32(clamp(128.0+8.0*log2(max(mass,1e-16)),0.0,255.0));
      bins[i]=bucket;
      atomicAdd(&histogram[bucket],1u);
    }
  }
  storageBarrier();
  workgroupBarrier();
  if(lane==0u){
    var removeCount=n-h.capacity;
    var cut=0u;
    while(cut<255u && atomicLoad(&histogram[cut])<removeCount){
      removeCount-=atomicLoad(&histogram[cut]); cut++;
    }
    var tied=atomicLoad(&histogram[cut])-removeCount;
    var dst=0u;
    // Serial stable scan, dst <= i. All other readers have finished.
    for(var i=0u;i<n;i++){
      let b=bins[i];
      if(b<cut){continue;}
      if(b==cut && tied==0u){continue;}
      if(b==cut){tied--;}
      var pos=i+h.dropped;
      if(i<previous){pos=origins[i];}
      origins[dst]=pos;
      indices[dst]=i;
      dst++;
    }
    origins[KEEP]=dst;
  }
}

// Reuse one layer's staging area. A dispatch boundary separates gather/scatter.
@compute @workgroup_size(128)
fn gather(@builtin(global_invocation_id) id:vec3<u32>){
  let row=id.x/(HEAD/8u);
  if(row>=h.capacity){return;}
  let src=address(indices[row],id.y)/4u+id.x%(HEAD/8u);
  let dst=id.y*KEEP*(HEAD/8u)+id.x;
  tmpK[dst]=keys[src]; tmpV[dst]=vals[src];
}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) id:vec3<u32>){
  let row=id.x/(HEAD/8u);
  if(row>=h.capacity){return;}
  let src=id.y*KEEP*(HEAD/8u)+id.x;
  let dst=address(row,id.y)/4u+id.x%(HEAD/8u);
  keys[dst]=tmpK[src]; vals[dst]=tmpV[src];
}
@compute @workgroup_size(128)
fn gatherMass(@builtin(global_invocation_id) id:vec3<u32>){
  if(id.x<h.capacity){tmpScore[id.y*KEEP+id.x]=scores[id.y*CAP+indices[id.x]]*DECAY;}
}
@compute @workgroup_size(128)
fn scatterMass(@builtin(global_invocation_id) id:vec3<u32>){
  if(id.x>=CAP){return;}
  var value=0.0;
  if(id.x<h.capacity){value=tmpScore[id.y*KEEP+id.x];}
  scores[id.y*CAP+id.x]=value;
}
@compute @workgroup_size(1)
fn commit(){
  cursor[2]+=cursor[3]-1u-cursor[4];
  cursor[3]=cursor[4]+1u;
}

// Recompute QK using the softmax denominators of the actual attention splits.
// No per-query probability matrix. One writer for each (Q head, physical slot).
struct Tile { weighted:array<f32,HEAD>, peak:f32, mass:f32 }
@group(0) @binding(11) var<storage,read> queries:array<vec4<f16>>;
@group(0) @binding(12) var<storage,read> tiles:array<Tile>;
var<workgroup> normal:array<vec2<f32>,16>;
var<workgroup> reduction:array<vec2<f32>,128>;
var<workgroup> queryCache:array<vec4<f32>,HEAD/4u>;

fn combine(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{
  let peak=max(a.x,b.x);
  return vec2(peak,a.y*exp(a.x-peak)+b.y*exp(b.x-peak));
}
@compute @workgroup_size(128)
fn score(@builtin(workgroup_id) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let g=grid.yxz;
  let pre=h.parts>0u;
  let rows=select(1u,min(h.batch,16u),pre);
  let first=select(0u,h.batch-rows,pre);
  let stride=select(SPLITS,min(8u,SPLITS),pre);
  if(!pre){
    // Decode has just one query. Reduce existing page statistics in parallel.
    if(lane<HEAD/4u){queryCache[lane]=vec4<f32>(queries[g.y*(HEAD/4u)+lane]);}
    let count=(h.length+127u)/128u;
    var a=vec2(-3.402823e+38,0.0);
    for(var j=lane;j<count;j+=128u){
      let t=g.y*SPLITS+j;
      a=combine(a,vec2(tiles[t].peak,tiles[t].mass));
    }
    reduction[lane]=a;
    for(var s=64u;s>0u;s>>=1u){
      workgroupBarrier();
      if(lane<s){reduction[lane]=combine(reduction[lane],reduction[lane+s]);}
    }
    if(lane==0u){normal[0]=vec2(reduction[0].x,1.0/reduction[0].y);}
  }else if(lane<rows){
    let t=first+lane;
    let base=(t*h.heads+g.y)*stride;
    let end=h.length-1u+min(h.batch,(t/64u+1u)*64u);
    let count=select((h.length+127u)/128u,min(h.parts,(end+511u)/512u),pre);
    var peak=-3.402823e+38;
    var total=0.0;
    for(var j=0u;j<count;j++){
      let m=tiles[base+j].peak;
      let next=max(m,peak);
      total=total*exp(peak-next)+tiles[base+j].mass*exp(m-next);
      peak=next;
    }
    normal[lane]=vec2(peak,1.0/max(total,1e-20));
  }
  workgroupBarrier();
  let i=g.x*128u+lane;
  if(i>=h.length+first+rows-1u){return;}
  let addr=address(i,g.y/(h.heads/h.kv))/4u;
  if(!pre){
    var sum=vec4<f32>(0.0);
    for(var k=0u;k<HEAD/8u;k++){
      let w=keys[addr+k];
      sum+=queryCache[2u*k]*vec4(unpack2x16float(w.x),unpack2x16float(w.y));
      sum+=queryCache[2u*k+1u]*vec4(unpack2x16float(w.z),unpack2x16float(w.w));
    }
    let z=((sum.x+sum.z)+(sum.y+sum.w))*ATTN_SCALE;
    // Optional time sampling estimates the sum, never subsamples GQA heads.
    scores[g.y*CAP+i]+=exp(z-normal[0].x)*normal[0].y*SCORE_STRIDE;
    return;
  }
  var mass=0.0;
  for(var r=0u;r<rows;r++){
    let t=first+r;
    if(i>=h.length+t){continue;}
    let q=(t*h.heads+g.y)*(HEAD/4u);
    var sum=vec4<f32>(0.0);
    for(var k=0u;k<HEAD/8u;k++){
      let w=keys[addr+k];
      sum+=vec4<f32>(queries[q+2u*k])*vec4(unpack2x16float(w.x),unpack2x16float(w.y));
      sum+=vec4<f32>(queries[q+2u*k+1u])*vec4(unpack2x16float(w.z),unpack2x16float(w.w));
    }
    let z=((sum.x+sum.z)+(sum.y+sum.w))*ATTN_SCALE;
    mass+=exp(clamp(z-normal[r].x,-90.0,0.0))*normal[r].y;
  }
  scores[g.y*CAP+i]+=mass;
}
