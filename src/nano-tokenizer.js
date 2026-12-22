/** Byte-level BPE tokenizer for manifests declaring the GPT-2 byte mapping. */
export class NanoTokenizer {
  constructor(metadata) {
    const model = metadata?.["tokenizer.ggml.model"];
    const tokens = metadata?.["tokenizer.ggml.tokens"];
    const merges = metadata?.["tokenizer.ggml.merges"];
    if (model !== "gpt2" || !Array.isArray(tokens) || !Array.isArray(merges)) {
      throw new Error(`Unsupported tokenizer model: ${model || "missing"}; expected GPT-2 byte-level BPE.`);
    }
    this.tokens = tokens;
    this.qwen = metadata["tokenizer.ggml.pre"] === "qwen2";
    this.llama = metadata["tokenizer.ggml.pre"] === "llama-bpe";
    this.ids = new Map(tokens.map((token, id) => [token, id]));
    this.specials = tokens.filter((token, id) => (metadata["tokenizer.ggml.token_type"]?.[id] === 3 || (this.qwen && metadata["tokenizer.ggml.token_type"]?.[id] === 4)) && token.length > 0).sort((a, b) => b.length - a.length);
    this.ranks = new Map(merges.map((merge, rank) => [merge, rank]));
    const bytes = [];
    for (let b = 33; b <= 126; b++) bytes.push(b);
    for (let b = 161; b <= 172; b++) bytes.push(b);
    for (let b = 174; b <= 255; b++) bytes.push(b);
    const characters = [...bytes];
    let extra = 0;
    for (let b = 0; b < 256; b++) if (!bytes.includes(b)) { bytes.push(b); characters.push(256 + extra++); }
    this.byteToChar = new Array(256);
    this.charToByte = new Map();
    for (let i = 0; i < bytes.length; i++) {
      const character = String.fromCodePoint(characters[i]);
      this.byteToChar[bytes[i]] = character;
      this.charToByte.set(character, bytes[i]);
    }
  }

  encode(text) {
    if (typeof text !== "string") throw new TypeError("Tokenizer input must be a string.");
    const result = [];
    let start = 0;
    while (start < text.length) {
      let next = text.length, special;
      for (const token of this.specials) {
        const index = text.indexOf(token, start);
        if (index >= 0 && index < next) { next = index; special = token; }
      }
      for(const id of this.encodeText(text.slice(start,next)))result.push(id);
      if (!special) break;
      result.push(this.ids.get(special));
      start = next + special.length;
    }
    return result;
  }

  encodeText(text) {
    const pieces = text.match(this.llama
      ? /'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu
      : this.qwen
      ? /'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu
      : /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) || [];
    const result = [];
    const encoder=new TextEncoder();
    for (const piece of pieces) {
      const symbols = Array.from(encoder.encode(piece), (byte) => this.byteToChar[byte]);
      if(this.llama){
        const id=this.ids.get(symbols.join(""));
        if(id!==undefined){result.push(id);continue;}
      }
      if(symbols.length>256)mergeLongPiece(symbols,this.ranks);
      else while (symbols.length > 1) {
        let best = Infinity, at = -1;
        for (let i = 0; i + 1 < symbols.length; i++) {
          const rank = this.ranks.get(`${symbols[i]} ${symbols[i + 1]}`);
          if (rank !== undefined && rank < best) { best = rank; at = i; }
        }
        if (at < 0) break;
        symbols.splice(at, 2, symbols[at] + symbols[at + 1]);
      }
      for (const symbol of symbols) {
        const id = this.ids.get(symbol);
        if (id === undefined) throw new Error(`Tokenizer vocabulary lacks a BPE symbol: ${symbol}`);
        result.push(id);
      }
    }
    return result;
  }

  decode(ids) {
    const bytes = [];
    for (const id of ids) {
      const token = this.tokens[id];
      if (typeof token !== "string") throw new Error(`Unknown token ID: ${id}`);
      for (const character of token) {
        const byte = this.charToByte.get(character);
        if (byte === undefined) throw new Error(`Token ${id} is not a byte-level text token.`);
        bytes.push(byte);
      }
    }
    return new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(bytes));
  }
}

// Long unbroken strings make repeated scans and array splices quadratic.
// A min-heap preserves (rank, leftmost position) and only the two pairs
// touching a merged symbol need fresh candidates. Stale entries are lazy.
function mergeLongPiece(symbols,ranks){
  const n=symbols.length,prev=new Int32Array(n),next=new Int32Array(n),heap=[];
  function rank(i){return ranks.get(symbols[i]+" "+symbols[next[i]]);}
  function offer(i){
    if(i<0 || next[i]>=n)return;
    const r=rank(i);
    if(r===undefined)return;
    const key=r*n+i;
    let j=heap.length;
    while(j>0){
      const p=(j-1)>>1;
      if(heap[p]<=key)break;
      heap[j]=heap[p];j=p;
    }
    heap[j]=key;
  }
  for(let i=0;i<n;i++){prev[i]=i-1;next[i]=i+1;offer(i);}
  while(heap.length){
    const first=heap[0],last=heap.pop();
    if(heap.length){
      let j=0;
      while(2*j+1<heap.length){
        let k=2*j+1;
        if(k+1<heap.length && heap[k+1]<heap[k])k++;
        if(heap[k]>=last)break;
        heap[j]=heap[k];j=k;
      }
      heap[j]=last;
    }
    const i=first%n,j=next[i];
    if(j>=n || rank(i)!==Math.floor(first/n))continue;
    symbols[i]+=symbols[j];
    next[i]=next[j];next[j]=n;
    if(next[i]<n)prev[next[i]]=i;
    offer(prev[i]);offer(i);
  }
  let count=0;
  for(let i=0;i<n;i=next[i])symbols[count++]=symbols[i];
  symbols.length=count;
}
