// Symmetric per-head Q8. One f32 scale followed by HEAD/4 packed snorm words.
struct Position { heads:u32, kv:u32, width:u32, length:u32 };
@group(0) @binding(0) var<uniform> state:Position;
@group(0) @binding(1) var<storage,read> keyInput:array<vec2<u32>>;
@group(0) @binding(2) var<storage,read> valueInput:array<vec2<u32>>;
@group(0) @binding(3) var<storage,read_write> keys:array<u32>;
@group(0) @binding(4) var<storage,read_write> vals:array<u32>;
var<workgroup> maxima:array<f32,HEAD/4u>;
@compute @workgroup_size(HEAD/4u)
fn compress(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let index=(g.z*state.kv+g.x)*(HEAD/4u)+lane;
  var pair:vec2<u32>;
  if(g.y==0u){pair=keyInput[index];}else{pair=valueInput[index];}
  let x=vec4(unpack2x16float(pair.x),unpack2x16float(pair.y));
  let a=abs(x);
  maxima[lane]=max(max(a.x,a.y),max(a.z,a.w));
  for(var s=REDUCTION/8u;s>0u;s>>=1u){
    workgroupBarrier();
    if(lane<s && lane+s<HEAD/4u){maxima[lane]=max(maxima[lane],maxima[lane+s]);}
  }
  workgroupBarrier();
  let scale=max(maxima[0],1e-20);
  let bits=pack4x8snorm(x/scale);
  let dest=address(state.length-1u+g.z,g.x);
  if(g.y==0u){
    if(lane==0u){keys[dest]=bitcast<u32>(scale);}
    keys[dest+1u+lane]=bits;
  }else{
    if(lane==0u){vals[dest]=bitcast<u32>(scale);}
    vals[dest+1u+lane]=bits;
  }
}
