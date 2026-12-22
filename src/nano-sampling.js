import { kernel } from "./nano-mixed-kernels.js";

export function samplingOptions({temperature=0,topK=40,topP=1,seed}={}) {
  if (!Number.isFinite(temperature)||temperature<0||temperature>2 ||
      !Number.isInteger(topK)||topK<1||topK>64 ||
      !Number.isFinite(topP)||topP<0.001||topP>1 ||
      (seed!==undefined&&(!Number.isInteger(seed)||seed<0||seed>2147483647)))
    throw RangeError("Expected temperature 0–2, topK 1–64, topP 0.001–1 and a nonnegative 31-bit seed");
  return {temperature,topK,topP,seed:seed??(temperature?crypto.getRandomValues(new Uint32Array(1))[0]>>>1:42)};
}

// Each lane owns a disjoint sorted stream. Only the winning lane advances.
// First pass partitions the vocabulary. The second merges the 128 top-K lists.
export function samplingShaders(){
  function select(final){
    return kernel(final?"X:f I:u S:uw":"X:f Y:w I:uw",`
      var score=-3.4e38;
      var id=0xffffffffu;
      var cursor=l*64u;
      var previous=3.4e38;
      var oldId=0u;
      var advanceLane=true;
      for(var rank=0u;rank<params.y;rank++){
        if(advanceLane){
          ${final?`score=X[cursor];id=I[cursor];cursor++;`:`
          score=-3.4e38;id=0xffffffffu;
          for(var j=i;j<arrayLength(&X);j+=16384u){
            let v=X[j];
            if((v<previous || (v==previous && j>oldId)) && v>score){score=v;id=j;}
          }
          previous=score;oldId=id;`}
        }
        scratch[l]=score;indices[l]=id;workgroupBarrier();
        for(var d=64u;d>0u;d>>=1u){
          if(l<d){
            let b=l+d;
            if(scratch[b]>scratch[l] || (scratch[b]==scratch[l] && indices[b]<indices[l])){
              scratch[l]=scratch[b];indices[l]=indices[b];
            }
          }
          workgroupBarrier();
        }
        advanceLane=id==indices[0];
        if(l==0u){${final?`values[rank]=scratch[0];tokens[rank]=indices[0];`:
          `Y[h*64u+rank]=scratch[0];I[h*64u+rank]=indices[0];`}}
        workgroupBarrier();
      }
      ${final?`if(l==0u){
        var total=0.;
        let temp=max(bitcast<f32>(params[0]),1e-8);
        for(var j=0u;j<params[1];j++){
          total+=exp((values[j]-values[0])/temp);
          cumulative[j]=total;
        }
        var end=0u;
        while(end+1u<params[1] && cumulative[end]<total*bitcast<f32>(params[2])){end++;}
        var r=params[3]+(S[0]+S[1])*747796405u+2891336453u;
        r=((r>>((r>>28u)+4u))^r)*277803737u;
        let u=f32(((r>>22u)^r)>>8u)/16777216.;
        var pick=0u;
        while(pick<end && cumulative[pick]<=u*cumulative[end]){pick++;}
        S[3u+S[1]]=tokens[pick];S[1]+=1u;
      }`:""}`,`
      @group(0) @binding(3) var<uniform> params:vec4u;
      var<workgroup> indices:array<u32,128>;
      var<workgroup> values:array<f32,64>;
      var<workgroup> tokens:array<u32,64>;
      var<workgroup> cumulative:array<f32,64>;`.trim());
  }
  return {sampleRanks:select(false),sampleToken:select(true)};
}
