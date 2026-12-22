// The cursor and return stack live across dispatches, including burst boundaries.
@group(0) @binding(2) var<storage, read_write> grammar: array<u32>;
@group(0) @binding(3) var<storage, read> vocabulary: array<u32>;

fn jsonTransition(id:u32) -> vec2<u32> {
  var state=grammar[0];
  var stack=grammar[1];
  if(id==grammar[2]){
    return select(vec2<u32>(0u),vec2(state,stack),grammar[8u+257u*state+256u]!=0u);
  }
  let begin=vocabulary[id];
  let limit=vocabulary[id+1u];
  if(begin==limit){return vec2<u32>(0u);}
  for(var p=begin;p<limit;p++){
    let b=(vocabulary[p>>2u]>>((p&3u)*8u))&255u;
    let edge=grammar[8u+257u*state+b];
    if(edge==0u){return vec2<u32>(0u);}
    state=edge&65535u;
    if((edge&65536u)!=0u){
      if((stack>>31u)!=0u){return vec2<u32>(0u);}
      stack=(stack<<1u)|((edge>>17u)&1u);
    }else if((edge&262144u)!=0u){
      state=select(grammar[3u+(stack&1u)],grammar[5],stack==1u);
      stack>>=1u;
    }
  }
  return vec2(state,stack);
}

fn commitJson(id:u32){
  let cursor=jsonTransition(id);
  grammar[0]=cursor.x;
  grammar[1]=cursor.y;
}
