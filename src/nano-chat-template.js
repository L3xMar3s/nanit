/** Render the same prompt and optionally record protected UTF-8 byte ranges.
 * Keep boundaries independent of BPE merges and retained assistant token IDs.
 */
export function formatNanoChat(messages, template, ranges, decoder) {
  if (!Array.isArray(messages) || messages.some(m=>typeof m.role!=="string" ||
      typeof m.content!=="string" || (m.context!=null && typeof m.context!=="string"))) {
    throw Error("Chat messages require string roles, content and optional context.");
  }
  const last=messages.findLastIndex(m=>m.role==="user");
  const encoder=ranges && new TextEncoder();
  let text="",bytes=0;
  function append(value,pin){
    text+=value;
    if(!ranges || !value)return;
    const end=bytes+encoder.encode(value).length;
    if(pin)ranges.push([bytes,end]);
    bytes=end;
  }
  append(decoder?.bos??"",true);
  if(decoder?.chat==="llama3"){
    const header=role=>"<|start_header_id|>"+role+"<|end_header_id|>\n\n";
    messages.forEach(({role,context,content,pinned},i)=>{
      if(!["system","user","assistant","tool"].includes(role))throw Error("Unsupported chat role");
      const fixed=role==="system" || pinned;
      append(header(role==="tool"?"ipython":role),true);
      if(context)append(context+"\n",fixed);
      append(content.trim(),fixed || i===last);
      append("<|eot_id|>",true);
    });
    append(header("assistant"),true);
    return text;
  }
  if(template && (typeof template!=="string" || !template.includes("<|im_start|>") ||
      !template.includes("<|im_end|>"))) throw Error("Unsupported Nano chat template.");
  messages.forEach(({role,content,context,pinned},i)=>{
    const fixed=role==="system" || pinned;
    append(template?"<|im_start|>"+role+"\n":role+": ",true);
    if(context)append(context+"\n",fixed);
    append(content,fixed || i===last);
    append(template?"<|im_end|>\n":"\n",true);
  });
  append(template?"<|im_start|>assistant\n":messages.length?"assistant:":"\nassistant:",true);
  return text;
}

// The GPT-2 byte alphabet maps each byte to one BMP code point.
export function protectedRows(ids,tokenizer,ranges,sinks,mask) {
  let offset=0,j=0;
  for(let i=0;i<ids.length;i++){
    const end=offset+tokenizer.tokens[ids[i]].length;
    while(j<ranges.length && ranges[j][1]<=offset)j++;
    mask[i]=Number(i<sinks || (j<ranges.length && ranges[j][0]<end));
    offset=end;
  }
}
