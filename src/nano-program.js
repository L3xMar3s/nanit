// The file describes data dependencies. Only registered operators can run.
// Shape rules are shared by the fast lowering and reference executor.
function same(n, a, b) {
  if (a !== b) throw Error("Incompatible shapes at " + n.id + ": " + a + " vs " + b);
  return a;
}
function positive(value, id) {
  if (!Number.isSafeInteger(value) || value < 1) throw Error("Invalid dimension at " + id);
  return value;
}
const pair = (n, [a,b]) => same(n,a,b);
const operators = new Map([
  ["embedding", [0, (n, _, tensor) => tensor(n).dimensions[0]]],
  ["matvec", [1, (n, [input], tensor) => {
    const [columns,rows] = tensor(n).dimensions;
    same(n, input, columns);
    return rows;
  }]],
  ["rms_norm", [1, (n, [input], tensor) => {
    const width = n.headSize ?? input;
    same(n, tensor(n).dimensions[0], width);
    if (input % width || !(n.epsilon > 0) || !Number.isFinite(n.epsilon)) throw Error("Invalid RMS parameters at " + n.id);
    return input;
  }]],
  ["add", [2, pair]], ["silu_multiply", [2, pair]], ["gelu_multiply", [2, pair]],
  ["rope", [1, (n,[input]) => {
    if (input % positive(n.headSize,n.id) || !Number.isSafeInteger(n.rotaryDimensions) ||
        n.rotaryDimensions <= 0 || n.rotaryDimensions % 2 || n.rotaryDimensions > n.headSize ||
        !["adjacent","neox"].includes(n.layout ?? "adjacent") || !Number.isFinite(n.theta) || n.theta <= 0)
      throw Error("Invalid rotary parameters at " + n.id);
    return input;
  }]],
  ["kv_append", [2, (n,[key,value]) => {
    same(n, key, value);
    same(n, key, positive(n.kvHeads,n.id)*positive(n.headSize,n.id));
    return {cache:n};
  }]],
  ["attention", [2, (n,[query,kv]) => {
    if (!kv.cache || kv.cache.headSize !== n.headSize || kv.cache.kvHeads !== n.kvHeads ||
        positive(n.queryHeads,n.id) % n.kvHeads) throw Error("Invalid attention at " + n.id);
    return same(n, query, n.queryHeads*n.headSize);
  }]]
]);

// Stable Kahn ordering also handles exports whose nodes are not serialized
// in execution order. Reject invalid files before allocating device memory.
export function orderGraph(graph) {
  if (graph?.schema !== "friday-nano-graph-v1" || !Array.isArray(graph.nodes) ||
      !Array.isArray(graph.outputs) || graph.outputs.length !== 1) throw Error("Expected one Nano logits output");
  const consumers = new Map(), pending = new Map(), ready = [];
  for (const n of graph.nodes) {
    if (!n || typeof n.id !== "string" || !n.id || consumers.has(n.id)) throw Error("Missing or duplicate Nano node: " + n?.id);
    const rule = operators.get(n.op);
    if (!rule) throw Error("Unsupported Nano operator: " + n.op);
    if (n.prefillPosition != null || n.prefillTokenId != null)
      throw Error("Reserved execution fields at " + n.id);
    if (!Array.isArray(n.inputs) || n.inputs.length !== rule[0]) throw Error("Invalid inputs at " + n.id);
    consumers.set(n.id, []);
    pending.set(n.id, n.inputs.length);
    if (!n.inputs.length) ready.push(n);
  }
  for (const n of graph.nodes) for (const id of n.inputs) {
    if (!consumers.has(id)) throw Error("Unknown Nano dependency " + id + " at " + n.id);
    consumers.get(id).push(n);
  }
  for (const n of ready) for (const next of consumers.get(n.id)) {
    const count = pending.get(next.id)-1;
    pending.set(next.id,count);
    if (!count) ready.push(next);
  }
  if (ready.length !== graph.nodes.length) throw Error("Cyclic Nano graph");
  const output = graph.outputs[0];
  if (!consumers.has(output)) throw Error("Missing Nano output");
  const live = new Set([output]);
  for (let i=ready.length-1;i>=0;i--) {
    const n=ready[i];
    if (live.has(n.id)) for (const input of n.inputs) live.add(input);
  }
  return {...graph, nodes:ready.filter(n => live.has(n.id))};
}

export function inspectGraph(model, config, graph) {
  const {nodes, outputs} = orderGraph(graph);
  const shapes = new Map(), refs = new Map(), sources = new Map(), caches = new Set();
  const tensor = n => {
    const name = n.op === "embedding" ? n.weight ?? config.roles[n.role ?? "token_embedding"] : n.weight;
    if (typeof name !== "string") throw Error("Missing weight at " + n.id);
    const t = model.findTensor(name);
    if (n.op === "embedding" && t.encoding && t.encoding !== "NANO_A4B128")
      throw Error("Unsupported embedding encoding: " + t.encoding);
    if (n.op === "matvec" && t.encoding && !["NANO_A4B128","GGML_30_PRESERVED"].includes(t.encoding))
      throw Error("Unsupported matrix encoding: " + t.encoding);
    if (n.op === "rms_norm" && t.encoding && t.encoding !== "GGML_0_PRESERVED")
      throw Error("Unsupported norm encoding: " + t.encoding);
    if (t.dimensions.slice(n.op === "rms_norm" ? 1 : 2).some(x => x !== 1))
      throw Error("Invalid tensor rank for " + name);
    sources.set(n.id,{...t,name});
    return t;
  };
  for (const n of nodes) {
    const args = n.inputs.map(id => {
      refs.set(id,(refs.get(id) ?? 0)+1);
      const shape = shapes.get(id);
      if (shape.cache && n.op !== "attention") throw Error("Invalid KV consumer " + n.id);
      return shape;
    });
    if (n.op === "kv_append") {
      if (!Number.isSafeInteger(n.layer) || n.layer < 0 || caches.has(n.layer)) throw Error("Invalid KV index at " + n.id);
      caches.add(n.layer);
    }
    const shape = operators.get(n.op)[1](n,args,tensor);
    if (n.op !== "kv_append") positive(shape,n.id);
    if (n.length != null) same(n,n.length,shape);
    shapes.set(n.id,shape);
  }
  const output = outputs[0];
  if (nodes.at(-1)?.op !== "matvec") throw Error("Nano logits must be a projection");
  const embedding = nodes.find(n => n.op === "embedding");
  if (!embedding) throw Error("Missing embedding");
  same(embedding, shapes.get(output), sources.get(embedding.id).dimensions[1]);
  return {nodes, shapes, refs, sources, output, embedding};
}

// Reuse equal-size slots only after the previous writer's final reader.
// In particular an add cannot overwrite a residual still used on another branch.
function assignSlots(commands) {
  const last = new Map(), slots = [], locations = new Map();
  commands.forEach((op,i) => { for (const id of op.inputs) last.set(id,i); });
  for (const [i,op] of commands.entries()) {
    op.inputs = op.inputs.map(id => {
      if (!locations.has(id)) throw Error("Unbound stream operand " + id);
      return locations.get(id);
    });
    if (op.kind === "head") continue;
    let slot = slots.findIndex(s => s.width === op.width && s.until < i);
    if (slot < 0) slot = slots.length;
    slots[slot] = {width:op.width, until:last.get(op.id)};
    op.dest = slot;
    locations.set(op.id,slot);
  }
  return slots.map(s => s.width);
}

// Fuse only private subgraphs. Externally observed intermediates must never
// disappear. Unmatched valid graphs remain executable by the reference path.
export function lowerStream(info, binding) {
  const {nodes, shapes, refs, sources, output, embedding} = info;
  const byId = new Map(nodes.map(n => [n.id,n]));
  const hidden = shapes.get(embedding.id);
  const vocab = shapes.get(output);
  for (const n of nodes) {
    if (n.windowSize || n.weightOffset || n.position != null) return null;
    const t = sources.get(n.id);
    if (!t) continue;
    if (n.op === "rms_norm") {
      if (t.encoding !== "GGML_0_PRESERVED") return null;
    } else {
      const [width,height] = t.dimensions;
      if (t.encoding !== "NANO_A4B128" || width%128 || width/128*68*height > binding) return null;
    }
  }
  const commands = [], taken = new Set();
  const privateNode = (id,op) => refs.get(id) === 1 && byId.get(id)?.op === op ? byId.get(id) : null;
  let attention, ffn, activation, epsilon;
  for (let i=nodes.length-1;i>=0;i--) {
    const n = nodes[i];
    if (taken.has(n.id)) continue;
    const [a,b] = n.inputs;
    const width = shapes.get(n.id);
    const emit = (kind,inputs,extra={}) => commands.push({kind,id:n.id,width,inputs,...extra});
    switch (n.op) {
      case "embedding":
        if (n !== embedding) return null;
        emit("embedding",[],{weight:sources.get(n.id).name});
        break;
      case "matvec":
        if (n.id === output) {
          if (shapes.get(a) !== hidden) return null;
          emit("head",[a],{weight:n.weight});
        } else {
          if (width%128) return null;
          emit("project",[a],{weight:n.weight});
        }
        break;
      case "rms_norm":
        if (n.headSize) return null;
        epsilon ??= n.epsilon;
        emit("norm",[a],{weight:n.weight,epsilon:n.epsilon});
        break;
      case "add": {
        if (width%128) return null;
        const projection = privateNode(b,"matvec") ?? privateNode(a,"matvec");
        if (!projection) {
          emit("add",[a,b]);
          break;
        }
        taken.add(projection.id);
        emit("project",[projection.inputs[0],projection.id === b ? a : b],{weight:projection.weight});
        break;
      }
      case "gelu_multiply":
      case "silu_multiply": {
        const gate = privateNode(a,"matvec"), up = privateNode(b,"matvec");
        if (width%128) return null;
        // A shared gate, a second FFN width or a mixed activation stays on
        // the stream as two projections followed by an elementwise kernel.
        if (!gate || !up || gate.inputs[0] !== up.inputs[0] || shapes.get(gate.inputs[0]) !== hidden ||
            (ffn && ffn !== width) || (activation && activation !== n.op)) {
          emit(n.op,[a,b]);
          break;
        }
        ffn = width;
        activation = n.op;
        taken.add(a); taken.add(b);
        emit("gate",[gate.inputs[0]],{gate:gate.weight,up:up.weight});
        break;
      }
      case "attention": {
        const cache = privateNode(b,"kv_append");
        if (!cache) return null;
        const rotary = [privateNode(a,"rope"),privateNode(cache.inputs[0],"rope")];
        if (rotary.some(r => !r || r.headSize !== n.headSize || r.rotaryDimensions !== n.headSize)) return null;
        const [qr,kr] = rotary;
        if (qr.theta !== kr.theta || (qr.layout ?? "adjacent") !== (kr.layout ?? "adjacent")) return null;
        const [qn,kn] = rotary.map(r => privateNode(r.inputs[0],"rms_norm"));
        if (!!qn !== !!kn || (qn && (qn.headSize !== n.headSize || kn.headSize !== n.headSize || qn.epsilon !== kn.epsilon))) return null;
        const q = privateNode((qn ?? qr).inputs[0],"matvec");
        const k = privateNode((kn ?? kr).inputs[0],"matvec");
        const v = privateNode(cache.inputs[1],"matvec");
        if (!q || !k || !v || q.inputs[0] !== k.inputs[0] || k.inputs[0] !== v.inputs[0] ||
            shapes.get(q.inputs[0]) !== hidden) return null;
        const layout = {heads:n.queryHeads,kv:n.kvHeads,dim:n.headSize,theta:qr.theta,
          ropeLayout:qr.layout ?? "adjacent",normalizeQK:!!qn,qkEpsilon:qn?.epsilon};
        attention ??= layout;
        if (Object.keys(layout).some(key => attention[key] !== layout[key])) return null;
        for (const node of [cache,qr,kr,qn,kn,q,k,v]) if (node) taken.add(node.id);
        emit("attention",[q.inputs[0]],{q:q.weight,k:k.weight,v:v.weight,qNorm:qn?.weight,kNorm:kn?.weight,cache:cache.layer});
        break;
      }
      default: return null;
    }
  }
  if (!attention) return null;
  commands.reverse();
  const layers = commands.filter(cmd => cmd.kind === "attention");
  layers.forEach((op,index) => { op.layer=index; });
  const slots = assignSlots(commands);
  return {...attention, hidden, vocab, layers:layers.length, ffn:ffn ?? hidden, activation,
    epsilon:epsilon ?? attention.qkEpsilon ?? 1e-6,
    embedding:sources.get(embedding.id).name, output:sources.get(output).name,
    program:{commands,slots}};
}
