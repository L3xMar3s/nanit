import test from "node:test";
import assert from "node:assert/strict";
import {describeDecoder} from "../src/nano-model-layout.js";
import {formatNanoChat} from "../src/nano-chat-template.js";

const meta = {
  "general.architecture":"llama", "llama.embedding_length":2048,
  "llama.attention.head_count":32, "llama.attention.head_count_kv":8,
  "tokenizer.ggml.model":"gpt2", "tokenizer.ggml.pre":"llama-bpe",
  "tokenizer.chat_template":"<|start_header_id|>", "tokenizer.ggml.bos_token_id":0,
  "tokenizer.ggml.tokens":["<bos>","<|start_header_id|>","<|end_header_id|>","<|eot_id|>"]
};
test("GQA, RoPE factors and Llama 3 chat come from the manifest",()=>{
  const d=describeDecoder(meta,new Map([["rope_freqs.weight",{dims:[32],kind:0}]]));
  assert.deepEqual([d.dk,d.kv,d.adjacent,d.factors,d.normalized],[64,8,true,true,false]);
  const ranges=[];
  const prompt=formatNanoChat([{role:"user",content:"Olá"}],null,ranges,d);
  assert.equal(prompt,"<bos><|start_header_id|>user<|end_header_id|>\n\nOlá<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
  assert.equal(ranges.at(-1)[1],Buffer.byteLength(prompt));
});
test("unsupported operations and invalid GQA are rejected",()=>{
  assert.throws(()=>describeDecoder(meta,new Map([["blk.0.attn_q.bias",{}]])),/unrecognized tensor/);
  assert.throws(()=>describeDecoder({...meta,"llama.attention.head_count_kv":3},new Map()),/dimensions/);
  assert.throws(()=>describeDecoder({...meta,"general.architecture":"other"},new Map()),/profile/);
});
