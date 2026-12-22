# Nano graph contract

A model can use the existing WebGPU kernels without an entry in the architecture registry. Its graph is data. The worker does not execute code from a model file.

## Compile

Run this from the repository root with Python, NumPy and Node.js 22.12+ installed.

```sh
python compiler/nano_format_v3.py compile weights.gguf model.nano --graph decoder.json
```

Omit the graph option for a supported compiler adapter. For a custom graph, use the actual tensor names in the GGUF. The compiler validates edges, ranks and shapes with the same JavaScript rules as the worker. Source weight conversion is still limited to GGUF encodings supported by the Nano v3 compiler.

## JSON

The root object has schema `friday-nano-graph-v1`, a positive integer `contextLength` of at least three, an array of `nodes`, and `outputs` containing the ID of one vocabulary projection. Optional `chat` fields are `assistantPrefix` and `toolFormat` (currently `chatml` or null). Vocabulary, merges and EOS come from the tokenizer metadata. The current tokenizer supports GPT-2 byte-level BPE including the Qwen pre-tokenizer.

Each node has a unique string `id`, a registered `op`, and an ordered array of input IDs. Serialization order is irrelevant. Only ancestors of the output run. Cycles, missing dependencies and incompatible shapes are rejected.

| Operator | Inputs in order | Additional fields |
| --- | --- | --- |
| embedding | none | weight |
| rms_norm | vector | weight, epsilon, optional headSize for per-head reduction |
| matvec | vector | weight with dimensions [input width, output width] |
| rope | vector | headSize, rotaryDimensions, theta, layout (adjacent or neox) |
| kv_append | key, value | layer (unique nonnegative integer), kvHeads, headSize |
| attention | query, KV handle | queryHeads, kvHeads, headSize |
| add | left, right | equal widths |
| silu_multiply, gelu_multiply | gate, up | equal widths |

## Execution

The planner combines private Q/K/V paths, gate/up pairs and projection-residual pairs when their inputs permit it. Shared intermediate results remain addressable. Slot lifetimes end after the last consumer. The final prompt block stops after the last KV write, then the final prompt token uses the full decode program. `gpuPlan.commandCount` counts logical instructions, not GPU dispatches. `slotCount` excludes KV, logits, attention scratch and uniforms.

The persistent stream requires A4B128 projections, FP32 normalization weights, compatible aligned widths, one common attention layout and a recognizable Q/K/V subgraph. Branches, reused weights, different FFN widths and mixed SiLU/GELU gates are supported. See [device and dimension limits](nano-stream.md). A null gpuPlan indicates reference execution. It does not carry the stream allocation guarantee. Unsupported operators such as expert routing require a kernel and validation rule. An architecture name alone cannot supply them.

## Dense Qwen3.5 text inference

```js
import { createLoader } from "@thefridaylabs/nanit";

const loader = createLoader();
try {
  const model = await loader.load("/models/qwen35-9b-dqn-guard.nano", {
    architecture: "qwen35", context: 4096, burst: 4, maxTokens: 128,
    lora: true,
  });
  console.log(model.diagnostics);
  console.log(await loader.chat([{role: "user", content: "Reply with only the word OK."}]));
} finally {
  loader.dispose();
}
```

Serve FRMIX01–03 or uniform Q4_0 GGUF v3 with byte ranges. Cross-origin
servers must expose Content-Range. The loader compiles a separate matvec
pipeline per codec and uses embedded adapters by default when present.
Set lora to false for an ablation. Set burst to 1, 4 or 8. The caller
supplies full history. Each request rebuilds recurrent and KV state.
This path currently supports greedy text with 128-wide recurrent heads,
FP32 activations and one prompt position at a time. Structured decoding,
multimodal input and MoE are unsupported. The context includes the prompt.

### Experimental pair vector quantization

The qwen35 loader also accepts FRVQ001 files. Each 1024-weight group
contains 512 one-byte indices and eight FP16 scales. A single 1 KiB
dictionary stores 256 pairs of FP16 values. GPU matvec loads the dictionary
into workgroup memory. The embedding lookup decodes only the requested row.

The optional calibration path stores signed per-column factors D. For each
linear layer, the compiler encodes H(Dw) and the GPU computes H(x/D), where
H is the orthonormal 32-point Hadamard transform. Their dot product equals
the original before quantization. This format does not embed LoRA adapters.

From nano-kernel-runtime with NumPy, CPU PyTorch, SciPy and threadpoolctl
installed, use separate calibration and evaluation activation statistics.

```sh
python compiler/nano_vq.py artifacts/Qwen3.5-9B-BF16.gguf artifacts/qwen35-9b-vqh32.nano --imatrix artifacts/dqn-calibration.gguf
python compiler/vq_validate.py artifacts/Qwen3.5-9B-BF16.gguf artifacts/dqn-eval-q4.gguf artifacts/uniform4.gguf artifacts/qwen35-9b-vqh32.nano
node experiments/qwen35-webgpu.mjs qwen35-9b-vqh32.nano bench
node experiments/qwen35-webgpu.mjs uniform4.gguf bench
```

Validation reports mean activation-weighted relative RMSE across matrices
for rows 768 through 895. Evaluate generated answers separately.

### Autodistilare for dense Qwen3.5

Start with BF16 GGUF weights and the calibrated H32 package from the same
checkpoint. Use a fresh cache directory. It contains tokenized text and
intermediate activations, so keep it private. Only distribute the .nano file.

```sh
python compiler/distill_teacher.py artifacts/Qwen3.5-9B-BF16.gguf artifacts/qwen35-9b-vqh32.nano compiler/dqn-calibration.txt compiler/quality-holdout.txt artifacts/teacher-v1
python compiler/nano_autodistill.py artifacts/teacher-v1 artifacts/qwen35-9b-autodistill.nano --prune 1024
node experiments/qwen35-webgpu.mjs qwen35-9b-autodistill.nano projection
node experiments/qwen35-webgpu.mjs qwen35-9b-autodistill.nano bench
```

Each line is an independent sequence. Defaults use three calibration
documents and two test documents of at most 32 tokens each. Set
--train-docs, --test-docs and --tokens for a larger study.

The teacher runs BF16 weights with FP32 arithmetic. For each block, the
student receives the teacher input and uses compressed attention. The
compiler removes matching gate/up rows and down columns. Each up matrix
can use 7-bit pair indices if calibration squared error increases by at
most 10% relative to the pruned 8-bit alternative. Other VQ projections
retain 8-bit indices. An output ridge fit uses leave-one-document-out
shrinkage and updates the existing down scales directly. FRVQ002 stores
the reduced FFN width through the removed channel count and selects
kernels at load time.

Per-block relative error divides the Frobenius norm of the student
output error by the norm of the teacher residual update. Before and after
refer to the same pruning and precision choices. These local comparisons
exclude accumulated generation drift. Use independent end-to-end checks
before adopting a checkpoint.

### Aggressive FFN compression experiment

Use the teacher cache above and the uniform Q4_0 checkpoint from the
same BF16 source. These commands create two independent checkpoints with
the same retained FFN channels. The GGUF control preserves the original
Q4_0 gate/up rows and repacks the surviving BF16 down columns in new
blocks of 32. It requires the Qwen3.5 GGUF v3 layout with 32-byte alignment.

```sh
python compiler/nano_autodistill.py artifacts/teacher-v1 artifacts/qwen35-9b-q3ff-8192.nano --prune 4096 --ffn-q3
python compiler/prune_q4_control.py artifacts/teacher-v1 artifacts/uniform4.gguf artifacts/qwen35-9b-q4-8192.gguf --cut 4096
node experiments/qwen35-webgpu.mjs qwen35-9b-q3ff-8192.nano projection
node experiments/qwen35-webgpu.mjs qwen35-9b-q3ff-8192.nano bench
node experiments/qwen35-webgpu.mjs qwen35-9b-q3ff-8192.nano stages
```

FRVQ003 stores all three FFN projections in 400 bytes per group of
1024 weights. The manifest uses six bits per pair, decoded as two
independent scalar indices. The shader multiplies each centered index
by 19/32 and its block RMS scale. Non-FFN matrices retain their base
format. The file is a hybrid model.

Run bench and stages separately for each model. The latter requires
timestamp-query and alternates single-pass greedy steps with split passes.
Report medians separately. Section durations include pass overhead and
their sum need not equal the median single-pass interval. The first
section includes embeddings, attention or recurrent work and normalization.
