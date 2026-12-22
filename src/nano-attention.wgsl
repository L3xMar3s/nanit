struct AttentionParams {
  queryHeads: u32,
  kvHeads: u32,
  headSize: u32,
  contextLength: u32,
  cacheCapacity: u32,
  startPosition: u32,
  padding0: u32,
  padding1: u32,
};

@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read_write> probabilities: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<uniform> params: AttentionParams;
var<workgroup> reductions: array<f32, 128>;

@compute @workgroup_size(128)
fn nanoAttentionScores(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let queryHead = group.x;
  let position = group.y + group.z * 256u;
  if (queryHead >= params.queryHeads || position >= params.contextLength) { return; }
  let groupSize = params.queryHeads / params.kvHeads;
  let kvHead = queryHead / groupSize;
  var partial = 0.0;
  let cachePosition = (position + params.startPosition) % params.cacheCapacity;
  for (var dimension = lane; dimension < params.headSize; dimension += 128u) {
    partial += query[queryHead * params.headSize + dimension] * keys[(cachePosition * params.kvHeads + kvHead) * params.headSize + dimension];
  }
  reductions[lane] = partial;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { reductions[lane] += reductions[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    scores[queryHead * params.contextLength + position] = reductions[0] * inverseSqrt(f32(params.headSize));
  }
}

@compute @workgroup_size(128)
fn nanoAttentionSoftmax(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let queryHead = group.x;
  if (queryHead >= params.queryHeads) { return; }
  var localMax = -3.402823e+38;
  for (var position = lane; position < params.contextLength; position += 128u) {
    localMax = max(localMax, scores[queryHead * params.contextLength + position]);
  }
  reductions[lane] = localMax;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { reductions[lane] = max(reductions[lane], reductions[lane + stride]); }
    workgroupBarrier();
  }
  let maximum = reductions[0];
  var localSum = 0.0;
  for (var position = lane; position < params.contextLength; position += 128u) {
    localSum += exp(scores[queryHead * params.contextLength + position] - maximum);
  }
  reductions[lane] = localSum;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { reductions[lane] += reductions[lane + stride]; }
    workgroupBarrier();
  }
  let denominator = max(reductions[0], 1.0e-20);
  for (var position = lane; position < params.contextLength; position += 128u) {
    let index = queryHead * params.contextLength + position;
    probabilities[index] = exp(scores[index] - maximum) / denominator;
  }
}

@compute @workgroup_size(128)
fn nanoAttentionValues(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let queryHead = group.x;
  if (queryHead >= params.queryHeads) { return; }
  let groupSize = params.queryHeads / params.kvHeads;
  let kvHead = queryHead / groupSize;
  for (var dimension = lane; dimension < params.headSize; dimension += 128u) {
    var sum = 0.0;
    for (var position = 0u; position < params.contextLength; position += 1u) {
      let probability = probabilities[queryHead * params.contextLength + position];
      let cachePosition = (position + params.startPosition) % params.cacheCapacity;
      sum += probability * values[(cachePosition * params.kvHeads + kvHead) * params.headSize + dimension];
    }
    output[queryHead * params.headSize + dimension] = sum;
  }
}
