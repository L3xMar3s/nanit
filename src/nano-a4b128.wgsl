struct Params {
  rows: u32,
  columns: u32,
  blocksPerRow: u32,
  firstRow: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> inputValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> partialSums: array<f32, 128>;

fn weightWord(index: u32) -> u32 {
  return weights[index / 4u][index % 4u];
}

fn packedValue(blockWordOffset: u32, index: u32) -> f32 {
  let word = weightWord(blockWordOffset + 1u + index / 8u);
  let quantized = (word >> ((index % 8u) * 4u)) & 15u;
  let zeroPoint = (weightWord(blockWordOffset) >> 16u) & 255u;
  let scale = unpack2x16float(weightWord(blockWordOffset)).x;
  return (f32(quantized) - f32(zeroPoint)) * scale;
}

@compute @workgroup_size(128)
fn nanoA4B128MatVec(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let row = group.x + group.y * 65535u + params.firstRow;
  if (row >= params.rows) { return; }
  var sum = 0.0;
  for (var column = lane; column < params.columns; column += 128u) {
    let block = column / 128u;
    let index = column % 128u;
    let wordOffset = (row * params.blocksPerRow + block) * 17u;
    sum += packedValue(wordOffset, index) * inputValues[column];
  }
  partialSums[lane] = sum;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      partialSums[lane] += partialSums[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    outputValues[row] = partialSums[0];
  }
}

// Prefill: each z workgroup evaluates a different prompt token against the
// same matrix. The reduction order matches the single-token decode kernel.
@compute @workgroup_size(128)
fn nanoA4B128BatchedMatVec(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let row = group.x + group.y * 65535u + params.firstRow;
  if (row >= params.rows) { return; }
  var sum = 0.0;
  for (var column = lane; column < params.columns; column += 128u) {
    let block = column / 128u;
    let index = column % 128u;
    let wordOffset = (row * params.blocksPerRow + block) * 17u;
    sum += packedValue(wordOffset, index) * inputValues[group.z * params.columns + column];
  }
  partialSums[lane] = sum;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { partialSums[lane] += partialSums[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) { outputValues[group.z * params.rows + row] = partialSums[0]; }
}

fn packedBF16Value(index: u32) -> f32 {
  let word = weightWord(index / 2u);
  let shift = (index % 2u) * 16u;
  let bf16 = (word >> shift) & 65535u;
  return bitcast<f32>(bf16 << 16u);
}

@compute @workgroup_size(128)
fn nanoBF16MatVec(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let row = group.x + group.y * 65535u + params.firstRow;
  if (row >= params.rows) { return; }
  var sum = 0.0;
  let rowOffset = row * params.columns;
  for (var column = lane; column < params.columns; column += 128u) {
    sum += packedBF16Value(rowOffset + column) * inputValues[column];
  }
  partialSums[lane] = sum;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      partialSums[lane] += partialSums[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    outputValues[row] = partialSums[0];
  }
}

struct VectorParams { length: u32, blocks: u32, padding0: u32, padding1: u32 };
@group(1) @binding(0) var<storage, read> vectorWeights: array<u32>;
@group(1) @binding(1) var<storage, read_write> vectorOutput: array<f32>;
@group(1) @binding(2) var<uniform> vectorParams: VectorParams;

@compute @workgroup_size(128)
fn nanoA4B128DequantizeVector(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= vectorParams.length) { return; }
  let block = index / 128u;
  let within = index % 128u;
  let wordOffset = block * 17u;
  let word = vectorWeights[wordOffset + 1u + within / 8u];
  let quantized = (word >> ((within % 8u) * 4u)) & 15u;
  let zeroPoint = (vectorWeights[wordOffset] >> 16u) & 255u;
  let scale = unpack2x16float(vectorWeights[wordOffset]).x;
  vectorOutput[index] = (f32(quantized) - f32(zeroPoint)) * scale;
}
