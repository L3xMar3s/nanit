// 128-token pages, head-major within each page. Only the physical
// slot wraps. RoPE always sees the full absolute sequence position.
@group(0) @binding(9) var<storage,read> pageOffsets:array<u32>;
fn address(position:u32, head:u32)->u32 {
  var slot=position;
  if(RING && position>=SINKS){slot=SINKS+(position-SINKS)%PERIOD;}
  return pageOffsets[slot/128u]+(head*128u+slot%128u)*WORDS;
}
fn absoluteKey(i:u32, length:u32)->u32 {
  if(i<SINKS){return i;}
  return i+(length-min(length,VISIBLE));
}
