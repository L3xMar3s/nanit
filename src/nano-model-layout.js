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
  const decoder = model.gguf?.decoder ?? null;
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
      const dim=decoder?.dk??read("attention.key_length"),heads=read("attention.head_count");
      const kv=decoder?.kv??read("attention.head_count_kv");
      if(decoder){
        for(const key of ["attn_q_norm","attn_k_norm"]){
          const t=tensors.get(name(key));
          if(!!t!==decoder.normalized || (t && (t.dims.length!==1 || t.dims[0]!==dim)))throw Error("Invalid "+name(key));
        }
        for(const key of ["attn_norm","ffn_norm"]){
          const t=tensors.get(name(key));
          if(t?.dims.length!==1||t.dims[0]!==width)throw Error("Invalid "+name(key));
        }
      }
      requireMatrix(name("attn_q"),width,(decoder||moe?.plain?1:2)*heads*dim);
      for(const k of ["attn_k","attn_v"])requireMatrix(name(k),width,kv*dim);
      requireMatrix(name("attn_output"),heads*dim,width);
    }
    layers.push({ff,recurrent});
  }
  return {arch,decoder,width,vocab,tied,layers,widths:[...new Set(layers.map(l=>l.ff))]};
}

// GGUF describes shapes and optional tensors, but not every operation.
// Only enable known operator families. Never infer RoPE layout from a filename.
export function describeDecoder(meta, tensors) {
  const arch = meta["general.architecture"];
  const read = key => meta[arch + "." + key];
  const fail = why => { throw Error("Unsupported GGUF " + arch + ": " + why); };
  const layout = new Map([["llama","adjacent"], ["qwen3","split"]]).get(arch);
  if (!layout) fail("no dense decoder profile for this architecture");
  const width = read("embedding_length"), heads = read("attention.head_count");
  const kv = read("attention.head_count_kv") ?? heads;
  const dk = read("attention.key_length") ?? width / heads;
  const rotary = read("rope.dimension_count") ?? dk;
  const theta = read("rope.freq_base") ?? 10000;
  if (![width, heads, kv, dk, rotary].every(n => Number.isSafeInteger(n) && n > 0) ||
      width % 64 || heads % kv || rotary % 2 || rotary > dk ||
      (read("attention.value_length") ?? dk) !== dk || !Number.isFinite(theta) || theta <= 0)
    fail("invalid attention dimensions or frequencies");
  const adjacent = layout === "adjacent";
  const normalized = tensors.has("blk.0.attn_q_norm.weight");
  const factors = tensors.get("rope_freqs.weight");
  if (factors && (normalized || factors.dims.length !== 1 || factors.dims[0] !== rotary/2 || factors.kind !== 0))
    fail("unsupported rotary frequency tensor");
  if (read("attention.sliding_window") || (!factors && ![undefined,"none"].includes(read("rope.scaling.type"))))
    fail("unsupported window or RoPE scaling");
  for (const name of tensors.keys()) {
    if (!/^(?:(?:token_embd|output|output_norm|rope_freqs)|blk\.\d+\.(?:attn_(?:norm|q|k|v|output|q_norm|k_norm)|ffn_(?:norm|up|gate|down)))\.weight$/.test(name))
      fail("unrecognized tensor " + name);
  }
  const pre = meta["tokenizer.ggml.pre"];
  if (meta["tokenizer.ggml.model"] !== "gpt2" || !["llama-bpe", "qwen2", "gpt-2", "default", "smollm"].includes(pre))
    fail("unsupported tokenizer " + pre);
  const template = meta["tokenizer.chat_template"] ?? "";
  const chat = template.includes("<|start_header_id|>") ? "llama3" :
    template.includes("<|im_start|>") && template.includes("<|im_end|>") ? "chatml" : null;
  if (!chat) fail("expected Llama 3 or ChatML chat template");
  const tokens = meta["tokenizer.ggml.tokens"];
  const required = chat === "llama3" ? ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"] : ["<|im_start|>","<|im_end|>"];
  if (!Array.isArray(tokens) || !required.every(t => tokens.includes(t))) fail("missing chat control tokens");
  const bos = (meta["tokenizer.ggml.add_bos_token"] ?? (chat === "llama3"))
    ? tokens[meta["tokenizer.ggml.bos_token_id"]] : "";
  if (bos == null) fail("missing BOS token");
  return {arch, heads, kv, dk, rotary, theta, adjacent, normalized, factors:!!factors, chat, bos,
    assistantPrefix:template.includes("<think>") ? "<think>\n\n</think>\n\n" : ""};
}
