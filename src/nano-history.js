import {extractMemory,renderMemory} from "./nano-chat-memory.js";
// Compact the conversational middle before prefill. Rebuilding the shorter
// prefix keeps Qwen's recurrent state, RoPE and KV positions consistent.
export async function compactHistory(messages,render,graph,maxTokens,signal,notify){
  const limit=graph.diagnostics.context;
  const count=async items=>(await graph.tokenizer.encode(render(items))).length;
  const before=await count(messages);
  const first=messages.findIndex(m=>m.role!=="system");
  if(first<0||messages.at(-1)?.role!=="user")return;
  const system=messages.slice(0,first),latest=messages.at(-1);
  const past=messages.slice(first,-1);
  if(!past.length||past.some(m=>m.pinned||!["assistant","user"].includes(m.role)))return;
  const fixed=await count([...system,latest]);
  if(fixed>=limit)throw Error("Your instructions and latest message exceed the model context. Shorten one of them to continue.");
  const room=limit-fixed;
  const budget=Math.min(1024,Math.max(160,room-maxTokens));
  if(before-fixed<=budget&&before<limit)return;
  // Retain whole recent exchanges when they fit. Leave room for a concise recap.
  let removed=past.length;
  while(removed>=2&&past[removed-1].role==="assistant"&&past[removed-2].role==="user"){
    if(await count([...system,...past.slice(removed-2),latest])-fixed>Math.min(448,budget-160))break;
    removed-=2;
  }
  if(!removed)return;
  notify();
  signal.throwIfAborted();
  const memory=extractMemory(past.slice(0,removed));
  const summary={role:"assistant",content:"",memory};
  const compact=[...system,summary,...past.slice(removed),latest];
  // Trim only optional excerpts. Never cut a code or partially commit a record.
  let after;
  for(;;){
    summary.content=renderMemory(memory);
    after=await count(compact);
    if(after-fixed<=budget || !memory.notes.length)break;
    memory.notes.shift();
  }
  if(after>=limit || after>=before){
    if(before<limit)return;
    throw Error("Saved details exceed the context. Shorten the conversation or start a new chat.");
  }
  return {messages:compact,info:{before,after,removed,summary}};
}
