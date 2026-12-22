import { orderGraph } from "./nano-program.js";
import architectures from "./architectures.json" with { type: "json" };

/** Legacy manifests without a graph use the same registry as the compiler. */
export function resolveNanoGraph(manifest) {
  const metadata = manifest.model_metadata || {};
  const architecture = metadata["general.architecture"];
  const spec = architectures[architecture];
  const chat = manifest.graph?.chat ?? {assistantPrefix:spec?.assistantPrefix ?? "",toolFormat:spec?.toolFormat ?? null};
  if (typeof (chat.assistantPrefix ?? "") !== "string" || ![null,"chatml"].includes(chat.toolFormat ?? null))
    throw Error("Unsupported chat configuration");
  if (manifest.graph) return orderGraph({...manifest.graph,chat});
  if (!Object.hasOwn(architectures, architecture)) throw new Error(`Nano graph synthesis does not support architecture: ${architecture || "unknown"}.`);
  const get = (key) => metadata[`${architecture}.${key}`];
  const count = get("block_count"), heads = get("attention.head_count"), kvHeads = get("attention.head_count_kv");
  const width = get("embedding_length"), epsilon = get("attention.layer_norm_rms_epsilon"), theta = get("rope.freq_base");
  if (![count, heads, kvHeads, width].every((x) => Number.isSafeInteger(x) && x > 0) || (!get("attention.key_length") && width % heads) || !(epsilon > 0) || !(theta > 0)) throw new Error("Invalid decoder graph metadata.");
  const tensors = new Set((manifest.tensors || []).map((tensor) => tensor.name));
  const headSize = get("attention.key_length") ?? width / heads;
  if (!Number.isSafeInteger(headSize) || headSize <= 0 || headSize % 2 || heads % kvHeads ||
      (get("attention.value_length") ?? headSize) !== headSize) throw Error("Unsupported attention dimensions");
  const nodes = [{ id: "embedding", op: "embedding", inputs: [], weight: "token_embd.weight" }];
  let previous = "embedding";
  for (let index = 0; index < count; index++) {
    const prefix = `blk.${index}.`;
    const weight = (name) => `${prefix}${name}.weight`;
    for (const name of ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]) {
      if (!tensors.has(weight(name))) throw new Error(`Missing graph tensor: ${weight(name)}`);
    }
    const add = (name, op, inputs, extra = {}) => {
      const id = `layer.${index}.${name}`;
      nodes.push({ id, op, inputs, ...extra });
      return id;
    };
    const norm = add("attn_norm", "rms_norm", [previous], { weight: weight("attn_norm"), epsilon });
    const [q0, k0, v] = ["q", "k", "v"].map((name) => add(name, "matvec", [norm], { weight: weight(`attn_${name}`) }));
    function normalize(input, name) {
      if (!spec.normalizeQK) return input;
      const tensor = weight('attn_' + name + '_norm');
      if (!tensors.has(tensor)) throw Error('Missing graph tensor: ' + tensor);
      return add(name + '_norm', 'rms_norm', [input], { weight: tensor, headSize, epsilon });
    }
    const rope = { headSize, rotaryDimensions: headSize, theta, layout: spec.rope };
    const q1 = normalize(q0, 'q'), k1 = normalize(k0, 'k');
    const q = add("q_rope", "rope", [q1], rope), k = add("k_rope", "rope", [k1], rope);
    const cache = add("cache", "kv_append", [k, v], { layer: index, kvHeads, headSize });
    const attention = add("attention", "attention", [q, cache], { queryHeads: heads, kvHeads, headSize });
    const projection = add("attn_output", "matvec", [attention], { weight: weight("attn_output") });
    const residual = add("attn_residual", "add", [previous, projection]);
    const ffn = add("ffn_norm", "rms_norm", [residual], { weight: weight("ffn_norm"), epsilon });
    const gate = add("gate", "matvec", [ffn], { weight: weight("ffn_gate") });
    const up = add("up", "matvec", [ffn], { weight: weight("ffn_up") });
    const activation = add("activation", "silu_multiply", [gate, up]);
    const down = add("down", "matvec", [activation], { weight: weight("ffn_down") });
    previous = add("ffn_residual", "add", [residual, down]);
  }
  const output = tensors.has("output.weight") ? "output.weight" : "token_embd.weight";
  if (!tensors.has("output_norm.weight") || !tensors.has(output)) throw new Error("Missing output graph tensors.");
  nodes.push({ id: "final_norm", op: "rms_norm", inputs: [previous], weight: "output_norm.weight", epsilon });
  nodes.push({ id: "logits", op: "matvec", inputs: ["final_norm"], weight: output });
  return { schema: "friday-nano-graph-v1", nodes, contextLength:get("context_length"), chat, outputs: ["logits"] };
}
