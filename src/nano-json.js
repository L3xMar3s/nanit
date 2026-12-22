// Grammar terminals are UTF-8 bytes, not JS characters or BPE boundaries.
// A rule receives its continuation and returns a lazy set of byte transitions.
const end = () => [[null, null]];
const either = (...rules) => next => {
  let edges;
  return () => edges ??= rules.flatMap(rule => rule(next)());
};
const sequence = (...rules) => next => rules.reduceRight((tail, rule) => rule(tail), next);
const optional = rule => either(rule, next => next);
const byte = (low, high=low) => next => () => [[b => b>=low && b<=high, next]];
const chars = s => next => () => [[b => s.includes(String.fromCharCode(b)), next]];
const literal = s => sequence(...Array.from(new TextEncoder().encode(s), b => byte(b)));
const space = optional(byte(32));
const comma = sequence(literal(","), space);
const colon = sequence(literal(":"), space);
const repeat = rule => next => {
  let edges;
  const loop = () => edges ??= [...next(), ...more()];
  const more = rule(loop);
  return loop;
};

const digit = byte(48,57);
const digits = sequence(digit, repeat(digit));
const integer = sequence(optional(chars("-")), either(chars("0"), sequence(byte(49,57), repeat(digit))));
const number = sequence(integer, optional(sequence(chars("."), digits)),
  optional(sequence(chars("eE"),optional(chars("+-")),digits)));
const hex = either(digit,byte(65,70),byte(97,102));
const escape = sequence(chars("\\"), either(chars('"\\/bfnrt'),sequence(chars("u"),hex,hex,hex,hex)));
const cont = byte(128,191);
const character = either(byte(32,33),byte(35,91),byte(93,127),escape,
  sequence(byte(194,223),cont),
  sequence(either(sequence(byte(224),byte(160,191)),sequence(byte(237),byte(128,159)),
    sequence(either(byte(225,236),byte(238,239)),cont)),cont),
  sequence(either(sequence(byte(240),byte(144,191)),sequence(byte(244),byte(128,143)),
    sequence(byte(241,243),cont)),cont,cont));
const string = sequence(chars('"'), repeat(character), chars('"'));
const scalar = {string, integer, number, boolean:either(literal("true"),literal("false")), null:literal("null")};
const list = item => optional(sequence(item,repeat(sequence(comma,item))));
const array = item => sequence(chars("["),list(item),chars("]"));
const object = entries => sequence(chars("{"),entries,chars("}"));
function matches(value,type) {
  if (type==="integer") return Number.isSafeInteger(value);
  if (type==="null") return value===null;
  if (type==="array") return Array.isArray(value);
  if (type==="object") return value!==null && typeof value==="object" && !Array.isArray(value);
  return typeof value===type && (type!=="number" || Number.isFinite(value));
}

// Generate one canonical subset of the schema. Optional keys may be skipped,
// declared keys occur once in declaration order, extra keys are never needed.
function compile(schema,depth=0) {
  if (depth>32 || !matches(schema,"object")) throw Error("Invalid or too deep JSON schema");
  const {type,properties={},required=[],items}=schema;
  const keys = ["type","description","title"];
  if (type==="object") keys.push("properties","required","additionalProperties");
  else if (type==="array") keys.push("items");
  else keys.push("enum");
  for (const key of Object.keys(schema)) if (!keys.includes(key)) throw Error("Unsupported JSON schema keyword: "+key);
  if (type==="array") {
    const item=compile(items,depth+1);
    return {rule:array(item.rule),valid:v=>Array.isArray(v) && v.every(item.valid)};
  }
  if (type==="object") {
    if (!matches(properties,"object") || !Array.isArray(required) ||
        required.some(k=>typeof k!=="string" || !Object.hasOwn(properties,k)) ||
        (Object.hasOwn(schema,"additionalProperties") && typeof schema.additionalProperties!=="boolean"))
      throw Error("Invalid JSON object schema");
    const fields = Object.entries(properties).map(([k,s])=>[k,compile(s,depth+1)]);
    const suffixes=new WeakMap();
    const entries = (start,hasField) => next => {
      if(!suffixes.has(next))suffixes.set(next,[]);
      return suffixes.get(next)[start] ??= () => build(start,hasField,next);
    };
    const build = (start,hasField,next) => {
      const choices=[];
      for(let i=start;i<fields.length;i++) {
        const [key,field]=fields[i];
        choices.push(sequence(hasField?comma:sequence(), literal(JSON.stringify(key)),colon,field.rule,entries(i+1,true)));
        if(required.includes(key)) return either(...choices)(next)();
      }
      return [...next(),...either(...choices)(next)()];
    };
    return {rule:object(entries(0,false)),valid:v=>matches(v,"object") &&
      required.every(k=>Object.hasOwn(v,k)) && Object.keys(v).every(k=>Object.hasOwn(properties,k)) &&
      fields.every(([k,f])=>!Object.hasOwn(v,k)||f.valid(v[k]))};
  }
  if (type!==undefined && (typeof type!=="string" || !Object.hasOwn(scalar,type))) throw Error("Unsupported JSON schema type");
  if (Object.hasOwn(schema,"enum")) {
    const values=schema.enum;
    if (!Array.isArray(values)||!values.length||values.some(v=>!["string","boolean","number","null"].some(t=>matches(v,t))||
        (type!==undefined&&!matches(v,type)))) throw Error("Invalid scalar enum");
    return {rule:either(...values.map(v=>literal(JSON.stringify(v)))),valid:v=>values.includes(v)};
  }
  if (!type) throw Error("JSON schema needs type or enum");
  return {rule:scalar[type],valid:v=>matches(v,type)};
}

// Generic objects need a stack. One bit per nested container identifies
// which continuation (object or array) to resume on its closing byte.
const PUSH=0x10000, ARRAY=0x20000, POP=0x40000;
function recursiveObject() {
  const close=c=>()=>()=>[[b=>b===c,end,POP]];
  const value=kind=>next=>()=>[
    ...either(string,number,scalar.boolean,scalar.null)(next)(),
    [b=>b===123,fields,PUSH|kind],[b=>b===91,items,PUSH|kind]
  ];
  const field=sequence(string,colon,value(0));
  const item=value(ARRAY);
  let objects,arrays;
  const objectTail=()=>objects ??= either(close(125),sequence(comma,field))(objectTail)();
  const arrayTail=()=>arrays ??= either(close(93),sequence(comma,item))(arrayTail)();
  const fields=either(close(125),field)(objectTail);
  const items=either(close(93),item)(arrayTail);
  return {start:literal("{")(fields),objectTail,arrayTail,valid:v=>matches(v,"object")};
}

// Header: cursor, stack sentinel, EOS, object/array returns, final state.
// Row 0 is invalid. Each other row has 256 byte transitions and an
// acceptance flag (1 permits EOS, 2 means no more input is possible).
export const JSON_WORDS=8+4096*257;
function table(grammar,eos) {
  const rows=[null],keys=new Map(),ids=new Map();
  function intern(nodes) {
    const key=nodes.map(n=>{
      if(!ids.has(n))ids.set(n,ids.size);
      return ids.get(n);
    }).join(",");
    if(keys.has(key))return keys.get(key);
    if(rows.length>=4096)throw Error("JSON grammar exceeds 4095 states");
    const id=rows.push(nodes)-1;
    keys.set(key,id);
    return id;
  }
  const header=[intern([grammar.start]),1,eos,0,0,intern([end]),0,0];
  if(grammar.objectTail){
    header[3]=intern([grammar.objectTail]);
    header[4]=intern([grammar.arrayTail]);
  }
  const data=new Uint32Array(JSON_WORDS);
  data.set(header);
  for(let i=1;i<rows.length;i++){
    const edges=rows[i].flatMap(n=>n());
    const base=8+i*257;
    if(edges.some(([test])=>!test))data[base+256]=edges.every(([test])=>!test)?2:1;
    for(let b=0;b<256;b++){
      const targets=[];
      let flags=0;
      for(const [test,next,action=0] of edges) if(test && test(b)){
        flags=action;
        if(!targets.includes(next))targets.push(next);
      }
      if(targets.length)data[base+b]=intern(targets)|flags;
    }
  }
  return data.slice(0,8+257*rows.length);
}

export function vocabularyWords(tokens,size) {
  let bytes=0;
  for(let i=0;i<size;i++)bytes+=tokens[i]?.length??0;
  return size+1+Math.ceil(bytes/4);
}

// Pack raw BPE bytes once. Special and padded IDs have empty ranges.
export function packVocabulary(tokenizer,size) {
  const {tokens,charToByte}=tokenizer;
  const data=new Uint32Array(vocabularyWords(tokens,size));
  const bytes=new Uint8Array(data.buffer);
  const special=new Set(tokenizer.specials);
  let offset=4*(size+1);
  for(let i=0;i<size;i++){
    data[i]=offset;
    if(!tokens[i] || special.has(tokens[i]))continue;
    for(const c of tokens[i]){
      const b=charToByte.get(c);
      if(b===undefined){offset=data[i];break;}
      bytes[offset++]=b;
    }
  }
  data[size]=offset;
  return data;
}

// Cache immutable tables only. A request always resets its own cursor.
const tables=new WeakMap();
function cachedTable(tokenizer,key,grammar,eos) {
  if(!tables.has(tokenizer))tables.set(tokenizer,new Map());
  const cache=tables.get(tokenizer);
  if(!cache.has(key)){
    const data=table(grammar,eos);
    if(cache.size>=4)cache.delete(cache.keys().next().value);
    cache.set(key,data);
  }
  return cache.get(key);
}

export function prepareJson(tokenizer,eos) {
  if(Number.isInteger(eos))cachedTable(tokenizer,"object",recursiveObject(),eos);
}

// Greedy text backends validate the complete reply before exposing a tool call.
export function jsonVerifier(format){
  if(!format||format.type==="text")return null;
  const valid=format.type==="json_schema"?compile(format.schema).valid:
    format.type==="json_object"&&!Object.hasOwn(format,"schema")?v=>matches(v,"object"):null;
  if(!valid)throw Error("Unsupported JSON format");
  return text=>{
    const value=JSON.parse(text.trim().replace(/^```(?:json)?\s*([\s\S]*?)\s*```$/i,"$1"));
    if(!valid(value))throw Error("Model output failed JSON validation");
    return value;
  };
}

export function jsonConstraint(format,tokenizer,eos,size) {
  if(format===undefined || format?.type==="text")return null;
  if(!Number.isInteger(eos)||eos<0||eos>=size)throw Error("JSON requires a valid EOS");
  let grammar;
  if(format?.type==="json_object"){
    if(Object.hasOwn(format,"schema"))throw Error("Use json_schema to constrain properties");
    grammar=recursiveObject();
  } else if(format?.type==="json_schema"){
    grammar=compile(format.schema);
    grammar.start=grammar.rule(end);
  } else throw Error("Unsupported responseFormat");
  const key=format.type==="json_object"?"object":JSON.stringify(format.schema);
  const data=cachedTable(tokenizer,key,grammar,eos);
  let state=data[0],stack=1;
  const status=()=>data[8+257*state+256];
  return {
    data,
    // Verify only the selected IDs after readback and find the exact KV cut.
    accept(id) {
      if(id===eos){
        if(!status())throw Error("Premature JSON EOS");
        return true;
      }
      if(!tokenizer.tokens[id])throw Error("Invalid JSON token");
      for(const c of tokenizer.tokens[id]){
        const edge=data[8+257*state+tokenizer.charToByte.get(c)];
        if(!edge)throw Error("Rejected invalid JSON token");
        state=edge&65535;
        if(edge&PUSH){
          if(stack>>>31)throw Error("JSON nesting exceeds 32 containers");
          stack=((stack<<1)|Number(!!(edge&ARRAY)))>>>0;
        }else if(edge&POP){
          state=stack===1?data[5]:data[3+(stack&1)];
          stack>>>=1;
        }
      }
      return status()===2;
    },
    finish(text) {
      if(!status())throw Error("Incomplete JSON at token or context limit");
      const value=JSON.parse(text);
      if(!grammar.valid(value))throw Error("Invalid JSON schema output");
      return value;
    }
  };
}
