// GGML storage types used by the preserved WebGPU path, independent of
// the checkpoint name and container. Entries are [weights, bytes] per block.
export const ggmlLayouts=new Map([[0,[1,4]],[1,[1,2]],[2,[32,18]],[3,[32,20]],[8,[32,34]],
  [12,[256,144]],[13,[256,176]],[14,[256,210]],[30,[1,2]]]);

export function tensorShape(dims,name){
  if(!Array.isArray(dims)||!dims.length||dims.length>4||
     dims.some(n=>!Number.isSafeInteger(n)||n<1))throw Error("Invalid tensor shape: "+name);
  let rank=dims.length;
  while(rank>2&&dims[rank-1]===1)rank--;
  return dims.slice(0,rank);
}

// Qwen3.5 text models may tie the output to the vocabulary or carry a
// separate projection. Use the tensor directory as the source of topology.
export function planHybrid(model,moe=null){
  const {meta,tensors}=model;
  const arch=meta["general.architecture"];
  const read=k=>meta[arch+"."+k];
  const shape=name=>{
    const t=tensors.get(name);
    if(!t)throw Error("Missing "+name);
    return t.dims;
  };
  const requireMatrix=(name,w,h)=>{
    const dims=shape(name);
    if(dims.length!==2||dims[0]!==w||dims[1]!==h)
      throw Error(name+" expected "+w+" × "+h+", found "+dims.join(" × "));
  };
  const [width,vocab]=shape("token_embd.weight");
  const tied=!tensors.has("output.weight");
  const count=read("block_count");
  if(!Number.isSafeInteger(count)||count<=0||count>tensors.size||
     width!==read("embedding_length")||vocab!==meta["tokenizer.ggml.tokens"]?.length)
    throw Error("Inconsistent "+arch+" vocabulary or layer metadata");
  if(!tied)requireMatrix("output.weight",width,vocab);
  const layers=[];
  for(let i=0;i<count;i++){
    const name=key=>"blk."+i+"."+key+".weight";
    const recurrent=tensors.has("blk."+i+".ssm_a");
    const bank=moe?.layers[i];
    const ff=bank?(bank.shared||bank.ff):shape(name("ffn_gate"))[1];
    if(!ff||ff%128)throw Error("Unsupported FFN tile width in "+name("ffn_gate"));
    if(!bank){
      requireMatrix(name("ffn_gate"),width,ff);
      requireMatrix(name("ffn_up"),width,ff);
      requireMatrix(name("ffn_down"),ff,width);
    }
    if(recurrent){
      const size=read("ssm.state_size"),values=read("ssm.time_step_rank");
      requireMatrix(name("attn_qkv"),width,(2*read("ssm.group_count")+values)*size);
      requireMatrix(name("attn_gate"),width,values*size);
      requireMatrix(name("ssm_out"),values*size,width);
    }else{
      const dim=read("attention.key_length"),heads=read("attention.head_count");
      const kv=read("attention.head_count_kv");
      requireMatrix(name("attn_q"),width,(moe?.plain?1:2)*heads*dim);
      for(const k of ["attn_k","attn_v"])requireMatrix(name(k),width,kv*dim);
      requireMatrix(name("attn_output"),heads*dim,width);
    }
    layers.push({ff,recurrent});
  }
  return {arch,width,vocab,tied,layers,widths:[...new Set(layers.map(l=>l.ff))]};
}
