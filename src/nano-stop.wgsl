// Opt-in extension to advance(). The state tail lives after prompt IDs.
// [8 gaps with repetition flag][history length][predicted loop token][64 IDs]
const TRACE=8u+4u*PROMPT_VECTORS;
const HISTORY=TRACE+10u;
fn candidate(id:u32,value:f32)->f32{
  if(PENALTY>1.0 && id!=EOS_ID && selected[TRACE+9u]==id+1u){
    return select(value*PENALTY,value/PENALTY,value>=0.0);
  }
  return value;
}
fn observe(id:u32,winning:f32){
  let repeated=selected[TRACE+9u]!=0u;
  // The sign bit reports a repeated pattern, including when the gap is zero.
  let gap=max(0.0,winning-logits[EOS_ID]);
  selected[TRACE+selected[7]]=bitcast<u32>(gap)|select(0u,0x80000000u,repeated);
  let n=selected[TRACE+8u];
  selected[HISTORY+n%64u]=id;
  selected[TRACE+8u]=n+1u;
  selected[TRACE+9u]=0u;
  // Detect repeated phrases even across numbered list separators. Match
  // the latest six tokens against non-overlapping spans of the current answer.
  for(var lag=6u;lag<=58u && lag+5u<=n;lag++){
    if(selected[HISTORY+(n-lag)%64u]!=id){continue;}
    var matchedPhrase=true;
    for(var k=1u;k<6u;k++){
      if(selected[HISTORY+(n-k)%64u]!=selected[HISTORY+(n-k-lag)%64u]){
        matchedPhrase=false;
        break;
      }
    }
    if(matchedPhrase){
      let next=selected[HISTORY+(n+1u-lag)%64u];
      if(next!=EOS_ID){selected[TRACE+9u]=next+1u;}
      break;
    }
  }
  // Also catch short consecutive loops. Never penalize EOS.
  for(var period=1u;period<=16u && 2u*period<=n;period++){
    var looped=true;
    for(var j=0u;j<=period;j++){
      if(selected[HISTORY+(n-j)%64u]!=selected[HISTORY+(n-j-period)%64u]){
        looped=false;
        break;
      }
    }
    if(looped){
      let next=selected[HISTORY+(n+1u-period)%64u];
      if(next!=EOS_ID){selected[TRACE+9u]=next+1u;}
      break;
    }
  }
}
